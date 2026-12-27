"""Regression tests for prescription upload cleanup and synchronous OCR failure handling."""

import asyncio
import io
import logging
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pymupdf
import pytest
from bson import ObjectId
from fastapi import UploadFile

from app.config import settings
from app.schemas.prescription import PrescriptionStatus, VerificationStatus
from app.services import prescription_service


def _make_pdf_bytes(text: str = "Paracetamol 500 mg OD") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _configure_supabase(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "STORAGE_BACKEND", "supabase")
    monkeypatch.setattr(settings, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(settings, "SUPABASE_SERVICE_ROLE_KEY", "test-key")
    monkeypatch.setattr(settings, "SUPABASE_STORAGE_BUCKET", "prescriptions")


@pytest.mark.asyncio
async def test_supabase_upload_local_unlink_failure_cleans_remote_and_preserves_original_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_supabase(monkeypatch, tmp_path)
    upload = UploadFile(
        filename="rx.pdf",
        file=io.BytesIO(_make_pdf_bytes()),
        headers={"content-type": "application/pdf"},
    )
    remote_ref = "prescriptions/u1/rx.pdf"
    fake_delete_remote = AsyncMock()
    fake_delete_local = MagicMock()

    with (
        patch(
            "app.services.storage_service.store_private_document",
            new=AsyncMock(return_value=("supabase", remote_ref)),
        ),
        patch("app.services.storage_service.delete_private_document", new=fake_delete_remote),
        patch.object(prescription_service, "delete_stored_file", new=fake_delete_local),
        patch.object(Path, "unlink", side_effect=OSError("file locked")),
    ):
        with pytest.raises(OSError, match="file locked"):
            await prescription_service.upload_prescription("u1", upload, async_ocr=False)

    fake_delete_remote.assert_awaited_once_with("supabase", remote_ref)
    fake_delete_local.assert_called_once()


@pytest.mark.asyncio
async def test_supabase_upload_cleanup_failure_is_logged_and_does_not_mask_original_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _configure_supabase(monkeypatch, tmp_path)
    upload = UploadFile(
        filename="rx.pdf",
        file=io.BytesIO(_make_pdf_bytes()),
        headers={"content-type": "application/pdf"},
    )
    remote_ref = "prescriptions/u1/rx.pdf"
    fake_delete_remote = AsyncMock(side_effect=RuntimeError("supabase delete down"))
    fake_delete_local = MagicMock(side_effect=PermissionError("local delete denied"))

    with (
        caplog.at_level(logging.WARNING, logger="app.services.prescription_service"),
        patch(
            "app.services.storage_service.store_private_document",
            new=AsyncMock(return_value=("supabase", remote_ref)),
        ),
        patch("app.services.storage_service.delete_private_document", new=fake_delete_remote),
        patch.object(prescription_service, "delete_stored_file", new=fake_delete_local),
        patch.object(Path, "unlink", side_effect=OSError("original unlink error")),
    ):
        with pytest.raises(OSError, match="original unlink error"):
            await prescription_service.upload_prescription("u1", upload, async_ocr=False)

    assert any("Remote upload rollback cleanup failed" in rec.message for rec in caplog.records)
    assert any("Local upload rollback cleanup failed" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_sync_ocr_failure_persists_failed_state_and_preserves_prescription(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "STORAGE_BACKEND", "local")

    now = datetime.now(UTC)
    oid = ObjectId()
    stored_doc = {
        "_id": oid,
        "owner_user_id": "u1",
        "family_profile_id": None,
        "original_filename": "rx.pdf",
        "storage_filename": "stored_rx.pdf",
        "storage_backend": "local",
        "storage_reference": "stored_rx.pdf",
        "mime_type": "application/pdf",
        "file_size_bytes": 123,
        "page_count": 0,
        "uploaded_at": now,
        "ocr_text": "",
        "ocr_pages": [],
        "original_extraction": {},
        "reviewed_extraction": None,
        "prescription_date": None,
        "processing_status": PrescriptionStatus.PROCESSING.value,
        "processing_stage": "preparing_document",
        "verification_status": VerificationStatus.UNVERIFIED.value,
        "error_message": None,
        "created_medicine_ids": [],
        "created_at": now,
        "updated_at": now,
    }

    updates: list[dict] = []

    async def _fake_find_one_and_update(_filt, update, **_kwargs):
        updates.append(update)
        stored_doc.update(update["$set"])
        return dict(stored_doc)

    fake_col = MagicMock()
    fake_col.update_one = AsyncMock(return_value=MagicMock(matched_count=1))
    fake_col.find_one_and_update = AsyncMock(side_effect=_fake_find_one_and_update)
    fake_col.delete_one = AsyncMock()
    fake_col.find_one_and_delete = AsyncMock()

    with (
        patch.object(prescription_service, "get_collection", return_value=fake_col),
        patch.object(
            prescription_service,
            "extract_text_from_document",
            side_effect=RuntimeError("trocr crashed"),
        ),
    ):
        result = await prescription_service._run_ocr_and_update(dict(stored_doc))

    assert result is not None
    assert result["processing_status"] == PrescriptionStatus.FAILED.value
    assert result["processing_stage"] == "failed"
    assert result["verification_status"] == VerificationStatus.NEEDS_REVIEW.value
    assert "retry" in (result["error_message"] or "").lower()
    assert result["original_filename"] == "rx.pdf"
    fake_col.delete_one.assert_not_called()
    fake_col.find_one_and_delete.assert_not_called()


@pytest.mark.asyncio
async def test_sync_ocr_cancelled_error_marks_interrupted_and_reraises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "STORAGE_BACKEND", "local")

    oid = ObjectId()
    doc = {
        "_id": oid,
        "storage_backend": "local",
        "storage_filename": "stored_rx.pdf",
        "mime_type": "application/pdf",
    }
    fake_col = MagicMock()
    fake_col.update_one = AsyncMock(return_value=MagicMock(matched_count=1))
    fake_col.find_one_and_update = AsyncMock()

    with (
        patch.object(prescription_service, "get_collection", return_value=fake_col),
        patch.object(
            prescription_service,
            "extract_text_from_document",
            side_effect=asyncio.CancelledError(),
        ),
    ):
        with pytest.raises(asyncio.CancelledError):
            await prescription_service._run_ocr_and_update(doc)

    # First update sets PROCESSING; second update marks FAILED/cancelled so it is not stuck.
    assert fake_col.update_one.await_count == 2
    second_update = fake_col.update_one.await_args_list[1].args[1]["$set"]
    assert second_update["processing_status"] == PrescriptionStatus.FAILED.value
    assert second_update["processing_stage"] == "cancelled"
    assert "retry" in second_update["error_message"].lower()


@pytest.mark.asyncio
async def test_cancellation_does_not_delete_temp_file_while_worker_thread_is_using_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    worker_started = threading.Event()
    allow_worker_exit = threading.Event()
    file_existed_when_worker_resumed: list[bool] = []
    captured_tmp_path: list[Path] = []

    def _blocking_ocr(file_path: Path, _mime: str, _on_stage):
        captured_tmp_path.append(file_path)
        worker_started.set()
        allow_worker_exit.wait(timeout=5.0)
        file_existed_when_worker_resumed.append(file_path.exists())
        return [], "ok", None

    doc = {
        "_id": ObjectId(),
        "storage_backend": "supabase",
        "storage_reference": "prescriptions/u1/rx.pdf",
        "storage_filename": "rx.pdf",
        "mime_type": "application/pdf",
    }
    fake_col = MagicMock()
    fake_col.update_one = AsyncMock(return_value=MagicMock(matched_count=1))

    with (
        patch.object(prescription_service, "get_collection", return_value=fake_col),
        patch(
            "app.services.storage_service.read_private_document_bytes",
            new=AsyncMock(return_value=b"%PDF-1.4 temp content"),
        ),
        patch.object(prescription_service, "extract_text_from_document", side_effect=_blocking_ocr),
    ):
        task = asyncio.create_task(prescription_service._run_ocr_and_update(doc))
        # Wait until the worker thread is actively inside extract_text_from_document
        await asyncio.to_thread(worker_started.wait, 5.0)
        assert captured_tmp_path and captured_tmp_path[0].exists()

        # Cancel coroutine while worker thread is still executing
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Temp file MUST still exist while worker thread is running
        assert captured_tmp_path[0].exists()

        # Let worker thread finish and verify it saw the intact file, then cleaned it up
        allow_worker_exit.set()
        for _ in range(50):
            if not captured_tmp_path[0].exists():
                break
            await asyncio.sleep(0.02)

    assert file_existed_when_worker_resumed == [True]
    assert not captured_tmp_path[0].exists()


@pytest.mark.asyncio
async def test_recover_stale_processing_prescriptions() -> None:
    fake_col = MagicMock()
    fake_col.update_many = AsyncMock(return_value=MagicMock(modified_count=2))

    with patch.object(prescription_service, "get_collection", return_value=fake_col):
        recovered = await prescription_service.recover_stale_processing_prescriptions(max_age_minutes=10)

    assert recovered == 2
    filt, update = fake_col.update_many.await_args.args
    assert filt["processing_status"] == PrescriptionStatus.PROCESSING.value
    assert "$lt" in filt["updated_at"]
    assert update["$set"]["processing_status"] == PrescriptionStatus.FAILED.value
    assert update["$set"]["processing_stage"] == "interrupted"


@pytest.mark.asyncio
async def test_duplicate_existing_prescription_item_id_raises_conflict() -> None:
    from fastapi import HTTPException

    now = datetime.now(UTC)
    dup_id = "rxm_duplicate"
    id1, id2 = ObjectId(), ObjectId()
    fake_cursor = MagicMock()
    fake_cursor.to_list = AsyncMock(
        return_value=[
            {"_id": id1, "name": "Med 1", "prescription_item_id": dup_id},
            {"_id": id2, "name": "Med 2", "prescription_item_id": dup_id},
        ]
    )
    fake_meds = MagicMock()
    fake_meds.find = MagicMock(return_value=fake_cursor)
    fake_rems = MagicMock()

    with patch.object(
        prescription_service,
        "get_collection",
        side_effect=lambda name: fake_meds if name == "medicines" else fake_rems,
    ):
        with pytest.raises(HTTPException) as exc_info:
            await prescription_service._sync_confirmed_medicines(
                "u1",
                str(ObjectId()),
                {"created_medicine_ids": [str(id1), str(id2)]},
                {"medicines": [{"item_id": dup_id, "name": "Med 1"}]},
                now,
            )

    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_legacy_matching_does_not_overwrite_different_strength_by_name_only() -> None:
    now = datetime.now(UTC)
    old_id = ObjectId()
    new_id = ObjectId()
    fake_cursor = MagicMock()
    fake_cursor.to_list = AsyncMock(
        return_value=[
            {
                "_id": old_id,
                "name": "Metformin",
                "dosage_strength": "500 mg",
                "prescription_item_id": None,
            }
        ]
    )
    fake_meds = MagicMock()
    fake_meds.find = MagicMock(return_value=fake_cursor)
    fake_meds.update_one = AsyncMock()
    fake_meds.insert_one = AsyncMock(return_value=MagicMock(inserted_id=new_id))
    fake_meds.delete_one = AsyncMock()
    fake_rems = MagicMock()
    fake_rems.delete_many = AsyncMock()

    with patch.object(
        prescription_service,
        "get_collection",
        side_effect=lambda name: fake_meds if name == "medicines" else fake_rems,
    ):
        result_ids = await prescription_service._sync_confirmed_medicines(
            "u1",
            str(ObjectId()),
            {"created_medicine_ids": [str(old_id)]},
            {"medicines": [{"name": "Metformin", "strength": "1000 mg"}]},
            now,
        )

    assert result_ids == [str(new_id)]
    fake_meds.update_one.assert_not_called()
    fake_meds.insert_one.assert_awaited_once()
    fake_meds.delete_one.assert_awaited_once()


@pytest.mark.asyncio
async def test_removed_medicine_with_reminders_is_detached_when_auto_reminders_disabled() -> None:
    now = datetime.now(UTC)
    keep_id, stale_id = ObjectId(), ObjectId()
    fake_cursor = MagicMock()
    fake_cursor.to_list = AsyncMock(
        return_value=[
            {"_id": keep_id, "name": "Amoxicillin", "dosage_strength": "500 mg", "prescription_item_id": "rxm_keep"},
            {"_id": stale_id, "name": "Pantoprazole", "dosage_strength": "40 mg", "prescription_item_id": "rxm_stale"},
        ]
    )
    fake_meds = MagicMock()
    fake_meds.find = MagicMock(return_value=fake_cursor)
    fake_meds.update_one = AsyncMock(return_value=MagicMock(matched_count=1))
    fake_meds.delete_one = AsyncMock()
    fake_rems = MagicMock()
    fake_rems.count_documents = AsyncMock(return_value=1)
    fake_rems.delete_many = AsyncMock()

    with patch.object(
        prescription_service,
        "get_collection",
        side_effect=lambda name: fake_meds if name == "medicines" else fake_rems,
    ):
        result_ids = await prescription_service._sync_confirmed_medicines(
            "u1",
            str(ObjectId()),
            {"created_medicine_ids": [str(keep_id), str(stale_id)]},
            {"medicines": [{"item_id": "rxm_keep", "name": "Amoxicillin", "strength": "500 mg"}]},
            now,
            preserve_reminders_for_removed_medicines=True,
        )

    assert result_ids == [str(keep_id)]
    fake_rems.count_documents.assert_awaited_once_with({"owner_user_id": "u1", "medicine_id": str(stale_id)})
    fake_meds.delete_one.assert_not_called()
    fake_rems.delete_many.assert_not_called()
    detach_call = fake_meds.update_one.await_args_list[-1]
    assert detach_call.args[0] == {"_id": stale_id, "owner_user_id": "u1"}
    assert detach_call.args[1]["$set"]["prescription_id"] is None
    assert detach_call.args[1]["$set"]["prescription_item_id"] is None


@pytest.mark.asyncio
async def test_removed_medicine_without_reminders_is_deleted_when_auto_reminders_disabled() -> None:
    now = datetime.now(UTC)
    keep_id, stale_id = ObjectId(), ObjectId()
    fake_cursor = MagicMock()
    fake_cursor.to_list = AsyncMock(
        return_value=[
            {"_id": keep_id, "name": "Amoxicillin", "dosage_strength": "500 mg", "prescription_item_id": "rxm_keep"},
            {"_id": stale_id, "name": "Pantoprazole", "dosage_strength": "40 mg", "prescription_item_id": "rxm_stale"},
        ]
    )
    fake_meds = MagicMock()
    fake_meds.find = MagicMock(return_value=fake_cursor)
    fake_meds.update_one = AsyncMock(return_value=MagicMock(matched_count=1))
    fake_meds.delete_one = AsyncMock()
    fake_rems = MagicMock()
    fake_rems.count_documents = AsyncMock(return_value=0)
    fake_rems.delete_many = AsyncMock()

    with patch.object(
        prescription_service,
        "get_collection",
        side_effect=lambda name: fake_meds if name == "medicines" else fake_rems,
    ):
        result_ids = await prescription_service._sync_confirmed_medicines(
            "u1",
            str(ObjectId()),
            {"created_medicine_ids": [str(keep_id), str(stale_id)]},
            {"medicines": [{"item_id": "rxm_keep", "name": "Amoxicillin", "strength": "500 mg"}]},
            now,
            preserve_reminders_for_removed_medicines=True,
        )

    assert result_ids == [str(keep_id)]
    fake_meds.delete_one.assert_awaited_once_with({"_id": stale_id, "owner_user_id": "u1"})
    fake_rems.delete_many.assert_awaited_once_with({"owner_user_id": "u1", "medicine_id": str(stale_id)})


@pytest.mark.asyncio
async def test_removed_medicine_with_reminders_is_deleted_when_auto_reminders_enabled() -> None:
    now = datetime.now(UTC)
    keep_id, stale_id = ObjectId(), ObjectId()
    fake_cursor = MagicMock()
    fake_cursor.to_list = AsyncMock(
        return_value=[
            {"_id": keep_id, "name": "Evion", "dosage_strength": "400 mg", "prescription_item_id": "rxm_keep"},
            {"_id": stale_id, "name": "Oflox-OZ", "dosage_strength": None, "prescription_item_id": "rxm_stale"},
        ]
    )
    fake_meds = MagicMock()
    fake_meds.find = MagicMock(return_value=fake_cursor)
    fake_meds.update_one = AsyncMock(return_value=MagicMock(matched_count=1))
    fake_meds.delete_one = AsyncMock()
    fake_rems = MagicMock()
    fake_rems.count_documents = AsyncMock()
    fake_rems.delete_many = AsyncMock()

    with patch.object(
        prescription_service,
        "get_collection",
        side_effect=lambda name: fake_meds if name == "medicines" else fake_rems,
    ):
        result_ids = await prescription_service._sync_confirmed_medicines(
            "u1",
            str(ObjectId()),
            {"created_medicine_ids": [str(keep_id), str(stale_id)]},
            {"medicines": [{"item_id": "rxm_keep", "name": "Evion", "strength": "400 mg"}]},
            now,
            preserve_reminders_for_removed_medicines=False,
        )

    assert result_ids == [str(keep_id)]
    fake_rems.count_documents.assert_not_called()
    fake_meds.delete_one.assert_awaited_once_with({"_id": stale_id, "owner_user_id": "u1"})
    fake_rems.delete_many.assert_awaited_once_with({"owner_user_id": "u1", "medicine_id": str(stale_id)})
