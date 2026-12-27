"""Unit and rollback tests for private document storage (storage_service.py)."""

import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pymupdf
import pytest
from fastapi import HTTPException, UploadFile

from app.config import settings
from app.services import prescription_service, storage_service


def _fake_response(status_code: int) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    return resp


def _make_pdf_bytes(text: str = "Test prescription") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _configure_supabase(monkeypatch: pytest.MonkeyPatch, *, env: str, mode: str) -> None:
    monkeypatch.setattr(settings, "ENVIRONMENT", env)
    monkeypatch.setattr(settings, "STORAGE_BACKEND", mode)
    monkeypatch.setattr(settings, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(settings, "SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setattr(settings, "SUPABASE_STORAGE_BUCKET", "prescriptions")


def test_atomic_local_write_preserves_existing_file_on_partial_failure(tmp_path: Path) -> None:
    dest = tmp_path / "existing.pdf"
    original_bytes = b"%PDF-1.4 original intact content"
    dest.write_bytes(original_bytes)

    class _FailingTempFile:
        def __init__(self, name: str) -> None:
            self.name = name

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def write(self, data: bytes) -> int:
            Path(self.name).write_bytes(data[:5])
            raise OSError("disk full during write")

        def flush(self) -> None:
            pass

        def fileno(self) -> int:
            return 0

    def _fake_named_temp(**kwargs):
        tmp = Path(kwargs["dir"]) / f"{kwargs['prefix']}partial{kwargs['suffix']}"
        tmp.touch()
        return _FailingTempFile(str(tmp))

    with patch("app.services.storage_service.tempfile.NamedTemporaryFile", side_effect=_fake_named_temp):
        with pytest.raises(OSError, match="disk full"):
            storage_service._write_local_atomic(dest, b"%PDF-1.4 new replacement bytes")

    assert dest.read_bytes() == original_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["existing.pdf"]


@pytest.mark.asyncio
async def test_supabase_upload_failure_fails_closed_in_production_auto_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    _configure_supabase(monkeypatch, env="production", mode="auto")

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_fake_response(500))
    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_client

    with patch("app.services.storage_service.httpx.AsyncClient", return_value=mock_cm):
        with pytest.raises(HTTPException) as exc_info:
            await storage_service.store_private_document(
                "user-1", "rx.pdf", b"%PDF-1.4 data", "application/pdf"
            )

    assert exc_info.value.status_code == 502
    assert not (tmp_path / "uploads" / "rx.pdf").exists()


@pytest.mark.asyncio
async def test_supabase_upload_network_error_fails_closed_when_supabase_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    _configure_supabase(monkeypatch, env="development", mode="supabase")

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=RuntimeError("connection reset"))
    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_client

    with patch("app.services.storage_service.httpx.AsyncClient", return_value=mock_cm):
        with pytest.raises(HTTPException) as exc_info:
            await storage_service.store_private_document(
                "user-1", "rx.pdf", b"%PDF-1.4 data", "application/pdf"
            )

    assert exc_info.value.status_code == 503
    assert not (tmp_path / "uploads" / "rx.pdf").exists()


@pytest.mark.asyncio
async def test_supabase_upload_missing_credentials_fails_closed_in_supabase_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "STORAGE_BACKEND", "supabase")
    monkeypatch.setattr(settings, "SUPABASE_URL", "")
    monkeypatch.setattr(settings, "SUPABASE_SERVICE_ROLE_KEY", "")

    with pytest.raises(HTTPException) as exc_info:
        await storage_service.store_private_document(
            "user-1", "rx.pdf", b"%PDF-1.4 data", "application/pdf"
        )

    assert exc_info.value.status_code == 503
    assert not (tmp_path / "uploads").exists()


@pytest.mark.asyncio
async def test_supabase_upload_falls_back_to_local_only_in_non_prod_auto_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    _configure_supabase(monkeypatch, env="development", mode="auto")

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_fake_response(500))
    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_client

    with patch("app.services.storage_service.httpx.AsyncClient", return_value=mock_cm):
        backend, ref = await storage_service.store_private_document(
            "user-1", "rx.pdf", b"%PDF-1.4 fallback", "application/pdf"
        )

    assert backend == "local"
    assert ref == "rx.pdf"
    assert (tmp_path / "uploads" / "rx.pdf").read_bytes() == b"%PDF-1.4 fallback"


@pytest.mark.asyncio
async def test_delete_private_document_inspects_supabase_status_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_supabase(monkeypatch, env="production", mode="supabase")

    # 200 / 204 / 404 succeed cleanly
    for code in (200, 204, 404):
        mock_client = AsyncMock()
        mock_client.request = AsyncMock(return_value=_fake_response(code))
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_client
        with patch("app.services.storage_service.httpx.AsyncClient", return_value=mock_cm):
            await storage_service.delete_private_document("supabase", "prescriptions/u1/rx.pdf")

    # 500 / 403 raise HTTP 502 instead of silently succeeding
    for code in (403, 500):
        mock_client = AsyncMock()
        mock_client.request = AsyncMock(return_value=_fake_response(code))
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_client
        with patch("app.services.storage_service.httpx.AsyncClient", return_value=mock_cm):
            with pytest.raises(HTTPException) as exc_info:
                await storage_service.delete_private_document("supabase", "prescriptions/u1/rx.pdf")
            assert exc_info.value.status_code == 502

    # Network failure raises HTTP 503
    mock_client = AsyncMock()
    mock_client.request = AsyncMock(side_effect=RuntimeError("timeout"))
    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_client
    with patch("app.services.storage_service.httpx.AsyncClient", return_value=mock_cm):
        with pytest.raises(HTTPException) as exc_info:
            await storage_service.delete_private_document("supabase", "prescriptions/u1/rx.pdf")
        assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_delete_private_document_unconfigured_supabase_raises_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "STORAGE_BACKEND", "local")
    monkeypatch.setattr(settings, "SUPABASE_URL", "")
    monkeypatch.setattr(settings, "SUPABASE_SERVICE_ROLE_KEY", "")

    with pytest.raises(HTTPException) as exc_info:
        await storage_service.delete_private_document("supabase", "prescriptions/u1/rx.pdf")

    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_upload_prescription_db_failure_rolls_back_supabase_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    _configure_supabase(monkeypatch, env="production", mode="supabase")

    upload = UploadFile(
        filename="rx.pdf",
        file=io.BytesIO(_make_pdf_bytes()),
        headers={"content-type": "application/pdf"},
    )
    fake_col = MagicMock()
    fake_col.insert_one = AsyncMock(side_effect=RuntimeError("mongo insert failed"))
    fake_delete = AsyncMock()

    with (
        patch("app.services.storage_service.store_private_document", new=AsyncMock(return_value=("supabase", "prescriptions/u1/rx.pdf"))),
        patch("app.services.storage_service.delete_private_document", new=fake_delete),
        patch.object(prescription_service, "get_collection", return_value=fake_col),
    ):
        with pytest.raises(RuntimeError, match="mongo insert failed"):
            await prescription_service.upload_prescription("u1", upload, async_ocr=False)

    fake_delete.assert_awaited_once_with("supabase", "prescriptions/u1/rx.pdf")
    assert list((tmp_path / "uploads").iterdir()) == []
