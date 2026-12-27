"""Regression tests for backend fixes on feature/backend.

Covers:
1. Prescription medicine stable identity on reordering and deleting earlier items.
2. Legacy prescriptions without item_id / prescription_item_id.
3. Editing confirmed prescriptions with auto_reminders_enabled=False.
4. Upload and storage rollback cleanup without deleting pre-existing files.
5. Background OCR graceful shutdown and deleted-during-OCR handling.
6. Rate-limit trusted proxy handling and bounded bucket memory.
7. Label scanner temp/stored file cleanup and configured UPLOAD_DIR usage.
8. Safe unique index creation without deleting user data.
"""

import asyncio
import io
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pymupdf
import pytest
import pytest_asyncio
from bson import ObjectId
from fastapi import UploadFile
from httpx import ASGITransport, AsyncClient
from PIL import Image
from pymongo.errors import DuplicateKeyError

from app.config import settings
from app.database import (
    _ensure_unique_index,
    _manager,
    close_mongodb_connection,
    connect_to_mongodb,
    get_collection,
)
from app.main import app
from app.middleware.security import (
    _RATE_BUCKETS,
    _prune_rate_buckets,
    _resolve_client_ip,
    reset_rate_limiter,
)
from app.services import prescription_service
from app.services.label_service import scan_medicine_label
from app.services.prescription_service import (
    _run_ocr_and_update,
    shutdown_background_ocr_tasks,
    upload_prescription,
)
from app.utils.file_validation import get_upload_root
from tests.supabase_test_helpers import (
    create_supabase_user_and_headers,
    mock_supabase_jwt_env,
)

TEST_DATABASE_NAME = "meditrack_ai_test"


def _make_pdf_bytes(text: str = "Paracetamol 500 mg OD for 5 days") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest_asyncio.fixture
async def client(tmp_path: Path) -> AsyncIterator[AsyncClient]:
    original_db = settings.DATABASE_NAME
    original_upload = settings.UPLOAD_DIR
    original_sched = settings.SCHEDULER_ENABLED
    original_storage = settings.STORAGE_BACKEND

    settings.DATABASE_NAME = TEST_DATABASE_NAME
    settings.UPLOAD_DIR = str(tmp_path / "uploads")
    settings.SCHEDULER_ENABLED = False
    settings.STORAGE_BACKEND = "local"

    await close_mongodb_connection()
    connected = await connect_to_mongodb()
    assert connected, "Local MongoDB must be running to execute DB regression tests."

    transport = ASGITransport(app=app)
    try:
        with mock_supabase_jwt_env():
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                yield ac
    finally:
        if _manager.client is not None:
            await _manager.client.drop_database(TEST_DATABASE_NAME)
        await close_mongodb_connection()
        settings.DATABASE_NAME = original_db
        settings.UPLOAD_DIR = original_upload
        settings.SCHEDULER_ENABLED = original_sched
        settings.STORAGE_BACKEND = original_storage


async def _upload_sample_rx(client: AsyncClient, headers: dict[str, str]) -> str:
    pdf = _make_pdf_bytes()
    resp = await client.post(
        "/prescriptions/upload",
        headers=headers,
        files={"file": ("rx.pdf", pdf, "application/pdf")},
    )
    assert resp.status_code == 201
    return resp.json()["id"]


@pytest.mark.asyncio
async def test_reorder_and_delete_earlier_medicine_preserves_stable_ids(client: AsyncClient) -> None:
    _, headers = await create_supabase_user_and_headers(client, "Rx Id User", "rxid@example.com")
    rx_id = await _upload_sample_rx(client, headers)

    review_resp = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers,
        json={
            "prescription_date": "2026-12-01",
            "medicines": [
                {"name": "Medicine A", "strength": "10 mg", "frequency": "once daily", "duration": "5 days"},
                {"name": "Medicine B", "strength": "20 mg", "frequency": "twice daily", "duration": "5 days"},
            ],
        },
    )
    assert review_resp.status_code == 200
    items = review_resp.json()["reviewed_extraction"]["medicines"]
    id_a, id_b = items[0]["item_id"], items[1]["item_id"]
    assert id_a and id_b and id_a != id_b

    confirm_resp = await client.post(
        f"/prescriptions/{rx_id}/confirm",
        headers=headers,
        json={"add_to_medicines": True, "acknowledged_safety_disclaimer": True, "auto_create_reminders": False},
    )
    assert confirm_resp.status_code == 200

    meds = (await client.get("/medicines", headers=headers)).json()
    by_name = {m["name"]: m["id"] for m in meds}
    med_id_a, med_id_b = by_name["Medicine A"], by_name["Medicine B"]

    # Reorder [B, A] and edit B's strength
    reorder_resp = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers,
        json={
            "prescription_date": "2026-12-01",
            "medicines": [
                {"item_id": id_b, "name": "Medicine B", "strength": "25 mg", "frequency": "twice daily", "duration": "5 days"},
                {"item_id": id_a, "name": "Medicine A", "strength": "10 mg", "frequency": "once daily", "duration": "5 days"},
            ],
        },
    )
    assert reorder_resp.status_code == 200
    meds_after_reorder = {m["id"]: m for m in (await client.get("/medicines", headers=headers)).json()}
    assert meds_after_reorder[med_id_a]["name"] == "Medicine A"
    assert meds_after_reorder[med_id_b]["name"] == "Medicine B"
    assert meds_after_reorder[med_id_b]["dosage_strength"] == "25 mg"

    # Delete earlier medicine (Medicine B in current order) -> Medicine A keeps its exact DB ID
    delete_first_resp = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers,
        json={
            "prescription_date": "2026-12-01",
            "medicines": [
                {"item_id": id_a, "name": "Medicine A", "strength": "10 mg", "frequency": "once daily", "duration": "5 days"},
            ],
        },
    )
    assert delete_first_resp.status_code == 200
    meds_final = (await client.get("/medicines", headers=headers)).json()
    assert len(meds_final) == 1
    assert meds_final[0]["id"] == med_id_a
    assert meds_final[0]["name"] == "Medicine A"


@pytest.mark.asyncio
async def test_legacy_prescription_without_item_ids_syncs_safely(client: AsyncClient) -> None:
    user, headers = await create_supabase_user_and_headers(client, "Legacy User", "legacy@example.com")
    rx_id = await _upload_sample_rx(client, headers)
    now = datetime.now(UTC)

    # Simulate legacy medicine records without prescription_item_id
    med_col = get_collection("medicines")
    med_a = await med_col.insert_one(
        {
            "owner_user_id": user["id"],
            "name": "Alpha",
            "dosage_strength": "5 mg",
            "data_source": "prescription_extracted",
            "prescription_id": rx_id,
            "status": "Active",
            "created_at": now,
            "updated_at": now,
        }
    )
    med_b = await med_col.insert_one(
        {
            "owner_user_id": user["id"],
            "name": "Beta",
            "dosage_strength": "10 mg",
            "data_source": "prescription_extracted",
            "prescription_id": rx_id,
            "status": "Active",
            "created_at": now,
            "updated_at": now,
        }
    )
    await get_collection("prescriptions").update_one(
        {"_id": ObjectId(rx_id)},
        {
            "$set": {
                "verification_status": "confirmed",
                "processing_status": "confirmed",
                "auto_reminders_enabled": False,
                "created_medicine_ids": [str(med_a.inserted_id), str(med_b.inserted_id)],
                "reviewed_extraction": {
                    "prescription_date": "2026-12-01",
                    "prescribing_doctor": None,
                    "medicines": [
                        {"name": "Alpha", "strength": "5 mg"},
                        {"name": "Beta", "strength": "10 mg"},
                    ],
                    "notes": None,
                    "reviewed_at": now,
                },
            }
        },
    )

    # Delete Alpha (earlier item) and retain Beta (same name & strength) without supplying item_id
    resp = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers,
        json={
            "prescription_date": "2026-12-01",
            "medicines": [{"name": "Beta", "strength": "10 mg", "notes": "Updated note"}],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["reviewed_extraction"]["medicines"][0]["item_id"]

    meds = (await client.get("/medicines", headers=headers)).json()
    assert len(meds) == 1
    assert meds[0]["id"] == str(med_b.inserted_id)
    assert meds[0]["name"] == "Beta"
    assert meds[0]["dosage_strength"] == "10 mg"
    assert meds[0]["notes"] == "Updated note"


@pytest.mark.asyncio
async def test_editing_confirmed_prescription_without_auto_reminders_saves_medicine_and_preserves_reminders(
    client: AsyncClient,
) -> None:
    _, headers = await create_supabase_user_and_headers(client, "Manual Rem User", "manualrem@example.com")
    rx_id = await _upload_sample_rx(client, headers)

    review_resp = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers,
        json={
            "prescription_date": "2026-12-01",
            "medicines": [{"name": "Metformin", "strength": "500 mg", "frequency": "twice daily", "duration": "7 days"}],
        },
    )
    item_id = review_resp.json()["reviewed_extraction"]["medicines"][0]["item_id"]

    confirm_resp = await client.post(
        f"/prescriptions/{rx_id}/confirm",
        headers=headers,
        json={"add_to_medicines": True, "acknowledged_safety_disclaimer": True, "auto_create_reminders": False},
    )
    assert confirm_resp.status_code == 200
    med_id = confirm_resp.json()["created_medicine_ids"][0]

    # User creates a manual reminder for that medicine
    rem_resp = await client.post(
        "/reminders",
        headers=headers,
        json={
            "medicine_id": med_id,
            "title": "Custom Metformin Reminder",
            "reminder_time": "09:15",
            "timezone": "UTC",
            "recurrence_type": "daily",
            "start_date": "2026-12-01",
        },
    )
    assert rem_resp.status_code == 201
    rem_id = rem_resp.json()["id"]

    # Edit confirmed prescription medicine with auto reminders disabled
    edit_resp = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers,
        json={
            "prescription_date": "2026-12-01",
            "medicines": [
                {
                    "item_id": item_id,
                    "name": "Metformin XR",
                    "strength": "750 mg",
                    "frequency": "once daily",
                    "duration": "10 days",
                }
            ],
        },
    )
    assert edit_resp.status_code == 200

    med_after = (await client.get(f"/medicines/{med_id}", headers=headers)).json()
    assert med_after["name"] == "Metformin XR"
    assert med_after["dosage_strength"] == "750 mg"

    rems_after = (await client.get("/reminders", headers=headers)).json()
    assert len(rems_after) == 1
    assert rems_after[0]["id"] == rem_id
    assert rems_after[0]["title"] == "Custom Metformin Reminder"
    assert rems_after[0]["reminder_time"] == "09:15"


@pytest.mark.asyncio
async def test_upload_rollback_cleans_new_file_and_preserves_existing(client: AsyncClient) -> None:
    user, _ = await create_supabase_user_and_headers(client, "Rollback User", "rollback@example.com")
    upload_root = get_upload_root()
    preexisting = upload_root / "keep_me.pdf"
    preexisting_bytes = b"%PDF-1.4 existing"
    preexisting.write_bytes(preexisting_bytes)

    pdf_bytes = _make_pdf_bytes()
    upload = UploadFile(
        filename="fail_db.pdf",
        file=io.BytesIO(pdf_bytes),
        headers={"content-type": "application/pdf"},
    )

    fake_col = MagicMock()
    fake_col.insert_one = AsyncMock(side_effect=RuntimeError("db down"))
    with patch.object(
        prescription_service,
        "get_collection",
        side_effect=lambda name: fake_col if name == "prescriptions" else get_collection(name),
    ):
        with pytest.raises(RuntimeError, match="db down"):
            await upload_prescription(user["id"], upload, async_ocr=False)

    fake_col.insert_one.assert_awaited_once()
    assert preexisting.is_file()
    assert preexisting.read_bytes() == preexisting_bytes
    remaining = sorted(p.name for p in upload_root.iterdir())
    assert remaining == ["keep_me.pdf"]

    # Cleanup failure must not mask the original DB insertion exception.
    upload2 = UploadFile(
        filename="fail_db_cleanup.pdf",
        file=io.BytesIO(pdf_bytes),
        headers={"content-type": "application/pdf"},
    )
    fake_col2 = MagicMock()
    fake_col2.insert_one = AsyncMock(side_effect=RuntimeError("db down again"))
    with (
        patch.object(
            prescription_service,
            "get_collection",
            side_effect=lambda name: fake_col2 if name == "prescriptions" else get_collection(name),
        ),
        patch.object(
            prescription_service,
            "delete_stored_file",
            side_effect=OSError("cleanup failed"),
        ),
    ):
        with pytest.raises(RuntimeError, match="db down again"):
            await upload_prescription(user["id"], upload2, async_ocr=False)

    assert preexisting.is_file()
    assert preexisting.read_bytes() == preexisting_bytes


@pytest.mark.asyncio
async def test_background_ocr_shutdown_and_deleted_prescription_handling(client: AsyncClient) -> None:
    # Part 1: Graceful shutdown awaits cancelled tasks
    started = asyncio.Event()
    cancelled = False

    async def _slow_ocr() -> None:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise

    task = asyncio.create_task(_slow_ocr())
    prescription_service._background_ocr_tasks.add(task)
    task.add_done_callback(prescription_service._background_ocr_tasks.discard)
    await started.wait()
    await shutdown_background_ocr_tasks(timeout_seconds=2.0)
    assert cancelled is True
    assert task.done()
    assert task.cancelled()
    assert task not in prescription_service._background_ocr_tasks

    # Part 2: Deleted prescription during OCR returns None instead of AssertionError
    doc = {
        "_id": ObjectId(),
        "storage_backend": "local",
        "storage_filename": "missing.pdf",
        "mime_type": "application/pdf",
    }
    result = await _run_ocr_and_update(doc)
    assert result is None


def test_rate_limit_proxy_trust_and_bucket_bounds() -> None:
    original_trusted = settings.TRUSTED_PROXY_IPS
    try:
        reset_rate_limiter()
        settings.TRUSTED_PROXY_IPS = ""
        req_untrusted = SimpleNamespace(
            client=SimpleNamespace(host="203.0.113.10"),
            headers={"x-forwarded-for": "198.51.100.1"},
        )
        assert _resolve_client_ip(req_untrusted) == "203.0.113.10"

        settings.TRUSTED_PROXY_IPS = "10.0.0.1"
        req_trusted = SimpleNamespace(
            client=SimpleNamespace(host="10.0.0.1"),
            headers={"x-forwarded-for": "spoofed, 198.51.100.42, 10.0.0.1"},
        )
        assert _resolve_client_ip(req_trusted) == "198.51.100.42"

        # Bounded bucket eviction
        for idx in range(10):
            _RATE_BUCKETS[f"ip-{idx}:general"] = __import__("collections").deque([100.0 + idx])
        _prune_rate_buckets(now=105.0, window_seconds=60.0, max_buckets=3)
        assert len(_RATE_BUCKETS) <= 3
    finally:
        settings.TRUSTED_PROXY_IPS = original_trusted
        reset_rate_limiter()


@pytest.mark.asyncio
async def test_label_scanner_cleans_up_on_ocr_failure_and_uses_upload_dir(client: AsyncClient) -> None:
    user, _ = await create_supabase_user_and_headers(client, "Label User", "label@example.com")
    upload = UploadFile(
        filename="label.png",
        file=io.BytesIO(_make_png_bytes()),
        headers={"content-type": "image/png"},
    )
    with patch("app.services.label_service.extract_text_from_document", side_effect=RuntimeError("ocr boom")):
        with pytest.raises(RuntimeError, match="ocr boom"):
            await scan_medicine_label(user["id"], upload)

    upload_root = get_upload_root()
    assert list(upload_root.iterdir()) == []


@pytest.mark.asyncio
async def test_safe_unique_index_does_not_crash_on_duplicates() -> None:
    fake_col = MagicMock()
    fake_col.name = "users"
    fake_col.create_index = AsyncMock(side_effect=DuplicateKeyError("dup key"))
    created = await _ensure_unique_index(fake_col, [("email", 1)], name="uq_users_email")
    assert created is False
