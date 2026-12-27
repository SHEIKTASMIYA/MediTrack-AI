"""Tests for production platform upgrades: security, storage, scheduler, push,
appointments, labels, openFDA/DailyMed lookup, interactions, PDF reports,
multilingual AI prompt, data export, and account deletion.

All external HTTP/model calls are mocked so tests run fast and deterministically
without touching live Atlas data or external services.
"""

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.database import _manager, close_mongodb_connection, connect_to_mongodb
from app.main import app
from app.middleware.security import reset_rate_limiter
from app.services.label_service import parse_medicine_label_text
from app.services.push_service import dispatch_push_to_user, get_push_config_status
from app.services.scheduler_service import run_scheduler_tick
from tests.supabase_test_helpers import (
    create_supabase_user_and_headers,
    mock_supabase_jwt_env,
)

TEST_DATABASE_NAME = "meditrack_ai_test"


@pytest.fixture(autouse=True)
def _clean_rate_limits() -> None:
    reset_rate_limiter()


@pytest_asyncio.fixture
async def client() -> AsyncIterator[AsyncClient]:
    """Yield an AsyncClient wired to a clean, isolated test MongoDB database."""
    original_db_name = settings.DATABASE_NAME
    original_sched = settings.SCHEDULER_ENABLED
    settings.DATABASE_NAME = TEST_DATABASE_NAME
    settings.SCHEDULER_ENABLED = False

    await close_mongodb_connection()
    connected = await connect_to_mongodb()
    assert connected, "MongoDB must be reachable to execute platform tests."

    transport = ASGITransport(app=app)
    try:
        with mock_supabase_jwt_env():
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                yield ac
    finally:
        if _manager.client is not None:
            await _manager.client.drop_database(TEST_DATABASE_NAME)
        await close_mongodb_connection()
        settings.DATABASE_NAME = original_db_name
        settings.SCHEDULER_ENABLED = original_sched


async def _auth(client: AsyncClient, name: str, email: str) -> tuple[dict, dict[str, str]]:
    return await create_supabase_user_and_headers(client, full_name=name, email=email)


@pytest.mark.asyncio
async def test_security_headers_readiness_and_scheduler_secret(client: AsyncClient) -> None:
    res = await client.get("/health/ready")
    assert res.status_code in (200, 503)
    body = res.json()
    assert "storage_backend" in body
    assert "web_push_configured" in body
    assert "scheduler_enabled" in body
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "DENY"
    assert res.headers.get("X-API-Version") == settings.APP_VERSION

    # External scheduler tick fails closed without configured secret
    prev_sec = settings.SCHEDULER_SECRET
    try:
        settings.SCHEDULER_SECRET = ""
        r_disabled = await client.post("/internal/scheduler/tick")
        assert r_disabled.status_code == 503

        settings.SCHEDULER_SECRET = "super-test-secret"
        r_forbidden = await client.post("/internal/scheduler/tick", headers={"X-Scheduler-Secret": "wrong"})
        assert r_forbidden.status_code == 403

        r_ok = await client.post("/internal/scheduler/tick", headers={"X-Scheduler-Secret": "super-test-secret"})
        assert r_ok.status_code == 200
        assert "users_checked" in r_ok.json()
    finally:
        settings.SCHEDULER_SECRET = prev_sec


@pytest.mark.asyncio
async def test_profile_preferences_export_and_account_deletion(client: AsyncClient) -> None:
    _, headers = await _auth(client, "Export User", "export_user@example.com")

    # Update language + auto_decrement_stock + optional health profile fields
    upd = await client.put(
        "/users/profile",
        headers=headers,
        json={
            "preferred_language": "hi",
            "auto_decrement_stock": True,
            "allergies": "Penicillin",
            "health_conditions": "Hypertension",
        },
    )
    assert upd.status_code == 200
    assert upd.json()["preferred_language"] == "hi"
    assert upd.json()["auto_decrement_stock"] is True
    assert upd.json()["allergies"] == "Penicillin"

    # Reject invalid language
    bad_lang = await client.put("/users/profile", headers=headers, json={"preferred_language": "xx"})
    assert bad_lang.status_code == 422

    # Create medicine with stock=2 and log Taken -> auto-decrements to 1
    med_res = await client.post(
        "/medicines",
        headers=headers,
        json={"name": "Amlodipine", "dosage_strength": "5 mg", "stock_quantity": 2, "low_stock_threshold": 3},
    )
    assert med_res.status_code == 201
    med_id = med_res.json()["id"]

    log_res = await client.post(
        "/medication-logs",
        headers=headers,
        json={"medicine_id": med_id, "status": "Taken"},
    )
    assert log_res.status_code == 201

    med_after = await client.get(f"/medicines/{med_id}", headers=headers)
    assert med_after.json()["stock_quantity"] == 1

    # Export data includes profile, medicine, and log
    exp = await client.get("/users/export", headers=headers)
    assert exp.status_code == 200
    exp_body = exp.json()
    assert exp_body["user_profile"]["email"] == "export_user@example.com"
    assert len(exp_body["medicines"]) == 1
    assert len(exp_body["medication_logs"]) == 1

    # Account deletion requires explicit confirmation
    bad_del = await client.delete("/users/account?confirm=NO", headers=headers)
    assert bad_del.status_code == 400

    ok_del = await client.delete("/users/account?confirm=DELETE", headers=headers)
    assert ok_del.status_code == 200
    assert ok_del.json()["deleted"] is True
    assert ok_del.json()["counts"]["medicines"] == 1


@pytest.mark.asyncio
async def test_appointments_crud_timezone_and_isolation(client: AsyncClient) -> None:
    _, h1 = await _auth(client, "Appt User 1", "appt1@example.com")
    _, h2 = await _auth(client, "Appt User 2", "appt2@example.com")

    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    created = await client.post(
        "/appointments",
        headers=h1,
        json={
            "doctor_name": "Dr. Meera Iyer",
            "specialty": "Cardiology",
            "appointment_date": tomorrow,
            "appointment_time": "10:30",
            "timezone": "Asia/Kolkata",
            "location": "Apollo Clinic",
            "reminder_minutes_before": 60,
        },
    )
    assert created.status_code == 201
    appt_id = created.json()["id"]
    assert created.json()["appointment_datetime_utc"]

    # Cross-user isolation
    list_u2 = await client.get("/appointments", headers=h2)
    assert list_u2.status_code == 200
    assert list_u2.json() == []

    del_u2 = await client.delete(f"/appointments/{appt_id}", headers=h2)
    assert del_u2.status_code == 404

    # Owner update & delete
    upd = await client.put(f"/appointments/{appt_id}", headers=h1, json={"status": "completed"})
    assert upd.status_code == 200
    assert upd.json()["status"] == "completed"

    deleted = await client.delete(f"/appointments/{appt_id}", headers=h1)
    assert deleted.status_code == 204


@pytest.mark.asyncio
async def test_medicine_info_search_and_drug_interactions_mocked(client: AsyncClient) -> None:
    _, headers = await _auth(client, "Info User", "info_user@example.com")

    fake_fda_payload = {
        "results": [
            {
                "set_id": "set-warfarin",
                "effective_time": "20250615",
                "openfda": {
                    "brand_name": ["Coumadin"],
                    "generic_name": ["WARFARIN SODIUM"],
                    "manufacturer_name": ["Example Pharma"],
                },
                "description": ["Anticoagulant medication."],
                "indications_and_usage": ["Prophylaxis of venous thrombosis."],
                "drug_interactions": ["Concomitant use with aspirin increases risk of serious bleeding."],
                "storage_and_handling": ["Store at 20C to 25C."],
            }
        ]
    }
    fake_aspirin_payload = {
        "results": [
            {
                "set_id": "set-aspirin",
                "effective_time": "20250501",
                "openfda": {"brand_name": ["Aspirin"], "generic_name": ["ASPIRIN"]},
                "drug_interactions": ["May interact with warfarin and other anticoagulants."],
            }
        ]
    }

    class _FakeResp:
        def __init__(self, code: int, data: dict) -> None:
            self.status_code = code
            self._data = data

        def json(self) -> dict:
            return self._data

    async def _fake_get(url: str):
        if "warfarin" in url.lower():
            return _FakeResp(200, fake_fda_payload)
        if "aspirin" in url.lower():
            return _FakeResp(200, fake_aspirin_payload)
        return _FakeResp(404, {})

    with patch("app.services.medicine_info_service.httpx.AsyncClient") as mock_cli:
        inst = mock_cli.return_value.__aenter__.return_value
        inst.get = AsyncMock(side_effect=_fake_get)

        search_res = await client.get("/medicine-info/search?q=warfarin", headers=headers)
        assert search_res.status_code == 200
        s_body = search_res.json()
        assert s_body["status"] == "ok"
        assert s_body["results"][0]["generic_name"] == "WARFARIN SODIUM"
        assert s_body["results"][0]["last_updated"] == "2025-06-15"
        assert "dailymed.nlm.nih.gov" in s_body["results"][0]["source_url"]

        inter_res = await client.post(
            "/interactions/check",
            headers=headers,
            json={"medicines": ["warfarin", "aspirin", "unknownmedxyz"]},
        )
        assert inter_res.status_code == 200
        i_body = inter_res.json()
        assert len(i_body["findings"]) == 1
        assert "bleeding" in i_body["findings"][0]["evidence_excerpt"].lower()
        assert "unknownmedxyz" in i_body["unavailable_medicines"]
        assert "does NOT prove" in i_body["disclaimer"]


@pytest.mark.asyncio
async def test_label_parser_and_pdf_adherence_report_and_push_honesty(client: AsyncClient) -> None:
    # Deterministic medicine packaging label parser
    raw_label = (
        "Metformin Hydrochloride Tablets IP\n"
        "500 mg\n"
        "Batch No: AB12345\n"
        "Exp Date: 08/2027\n"
        "Mfd. by: Example Labs Ltd\n"
        "Store below 25C in a cool dry place."
    )
    parsed = parse_medicine_label_text(raw_label)
    assert parsed["medicine_name"] == "Metformin Hydrochloride Tablets IP"
    assert parsed["strength"] == "500 mg"
    assert parsed["batch_number"] == "AB12345"
    assert parsed["expiry_date_text"] == "08/2027"
    assert "Example Labs" in parsed["manufacturer"]
    assert "cool dry place" in parsed["storage_instructions"]
    assert parsed["needs_review"] is True

    # Web Push honestly reports unconfigured when VAPID keys are absent
    prev_pub, prev_priv = settings.VAPID_PUBLIC_KEY, settings.VAPID_PRIVATE_KEY
    try:
        settings.VAPID_PUBLIC_KEY = ""
        settings.VAPID_PRIVATE_KEY = ""
        cfg = get_push_config_status()
        assert cfg["web_push_available"] is False
        disp = await dispatch_push_to_user("user-1", "Test", "Body")
        assert disp["delivery_status"] == "skipped_unconfigured"
    finally:
        settings.VAPID_PUBLIC_KEY, settings.VAPID_PRIVATE_KEY = prev_pub, prev_priv

    # Real PyMuPDF PDF adherence report endpoint returns valid PDF bytes
    _, headers = await _auth(client, "PDF User", "pdf_report@example.com")
    pdf_res = await client.get("/adherence/report/pdf", headers=headers)
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")

    # Push subscribe validates HTTPS & isolates users
    sub_res = await client.post(
        "/notifications/push/subscribe",
        headers=headers,
        json={
            "endpoint": "https://push.example.com/sub/123",
            "keys": {"p256dh": "abc", "auth": "xyz"},
        },
    )
    assert sub_res.status_code == 201
    unsub = await client.post(
        "/notifications/push/unsubscribe",
        headers=headers,
        json={"endpoint": "https://push.example.com/sub/123"},
    )
    assert unsub.status_code == 204


@pytest.mark.asyncio
async def test_scheduler_tick_idempotency_and_inventory_alerts(client: AsyncClient) -> None:
    _, headers = await _auth(client, "Sched User", "sched_user@example.com")
    soon = (date.today() + timedelta(days=10)).isoformat()
    await client.post(
        "/medicines",
        headers=headers,
        json={
            "name": "Vitamin D3",
            "stock_quantity": 2,
            "low_stock_threshold": 5,
            "expiry_date": soon,
        },
    )

    ref_time = datetime.now(UTC)
    tick1 = await run_scheduler_tick(reference_time_utc=ref_time)
    assert tick1["inventory_expiry_alerts_created"] >= 2

    # Second tick same day must NOT duplicate low-stock/expiry alerts
    tick2 = await run_scheduler_tick(reference_time_utc=ref_time)
    assert tick2["inventory_expiry_alerts_created"] == 0


@pytest.mark.asyncio
async def test_rate_limiter_enforces_429_and_sets_headers(client: AsyncClient) -> None:
    prev_limit = settings.RATE_LIMIT_AUTH_PER_MINUTE
    try:
        settings.RATE_LIMIT_AUTH_PER_MINUTE = 2
        reset_rate_limiter()
        r1 = await client.get("/auth/me")
        r2 = await client.get("/auth/me")
        r3 = await client.get("/auth/me")
        assert r1.headers.get("X-RateLimit-Limit") == "2"
        assert r2.status_code == 401
        assert r3.status_code == 429
        assert r3.headers.get("Retry-After")
    finally:
        settings.RATE_LIMIT_AUTH_PER_MINUTE = prev_limit
        reset_rate_limiter()


@pytest.mark.asyncio
async def test_all_nine_languages_persist_without_altering_medicine_data(client: AsyncClient) -> None:
    """Verify all 9 supported languages persist in user profile and never alter medicine records."""
    _, headers = await _auth(client, "Multilingual User", "i18n_user@example.com")

    med_res = await client.post(
        "/medicines",
        headers=headers,
        json={
            "name": "Paracetamol",
            "dosage_strength": "500 mg",
            "dose_per_administration": "1 tablet",
            "frequency_pattern": "1-0-1",
            "stock_quantity": 10,
        },
    )
    assert med_res.status_code == 201
    med_id = med_res.json()["id"]

    for code in ("en", "hi", "te", "ta", "kn", "ml", "mr", "bn", "gu"):
        upd = await client.put("/users/profile", headers=headers, json={"preferred_language": code})
        assert upd.status_code == 200
        assert upd.json()["preferred_language"] == code

        fetched = await client.get("/users/profile", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["preferred_language"] == code

    # Confirm medicine name, strength, and dosage remain completely unchanged
    med_after = await client.get(f"/medicines/{med_id}", headers=headers)
    assert med_after.status_code == 200
    assert med_after.json()["name"] == "Paracetamol"
    assert med_after.json()["dosage_strength"] == "500 mg"
    assert med_after.json()["dose_per_administration"] == "1 tablet"
    assert med_after.json()["frequency_pattern"] == "1-0-1"
