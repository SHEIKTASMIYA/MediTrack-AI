"""Async API tests for reminders, notifications, medication logs, and adherence."""

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.database import (
    _manager,
    close_mongodb_connection,
    connect_to_mongodb,
    get_collection,
)
from app.main import app
from tests.supabase_test_helpers import (
    create_supabase_user_and_headers,
    mock_supabase_jwt_env,
)

TEST_DATABASE_NAME = "meditrack_ai_test"


@pytest_asyncio.fixture
async def client() -> AsyncIterator[AsyncClient]:
    """Yield an AsyncClient wired to a clean, isolated test MongoDB database."""
    original_db_name = settings.DATABASE_NAME
    settings.DATABASE_NAME = TEST_DATABASE_NAME

    await close_mongodb_connection()
    connected = await connect_to_mongodb()
    assert connected, "Local MongoDB must be running to execute reminder tests."

    for col in ("users", "family_profiles", "medicines", "reminders", "notifications", "medication_logs"):
        await get_collection(col).delete_many({})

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


async def _register_login_and_med(
    client: AsyncClient,
    full_name: str,
    email: str,
    med_name: str = "SampleMed",
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    user, headers = await create_supabase_user_and_headers(client, full_name, email)

    med_resp = await client.post(
        "/medicines",
        headers=headers,
        json={"name": med_name, "stock_quantity": 30, "stock_unit": "tablets"},
    )
    assert med_resp.status_code == 201
    return user, headers, med_resp.json()


@pytest.mark.asyncio
async def test_reminder_crud_recurrences_and_status(client: AsyncClient) -> None:
    _, headers, med = await _register_login_and_med(
        client,
        "Rem User",
        "rem@example.com",
    )
    today = date.today()

    # 1. Daily reminder
    daily_resp = await client.post(
        "/reminders",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "title": "Morning Dose",
            "reminder_time": "08:00",
            "timezone": "Asia/Kolkata",
            "recurrence_type": "daily",
            "start_date": today.isoformat(),
        },
    )
    assert daily_resp.status_code == 201
    daily = daily_resp.json()
    assert daily["recurrence_type"] == "daily"
    assert daily["timezone"] == "Asia/Kolkata"

    # 2. Weekly reminder
    weekly_resp = await client.post(
        "/reminders",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "title": "Weekly Dose",
            "reminder_time": "09:30",
            "timezone": "UTC",
            "recurrence_type": "weekly",
            "weekdays": [0],
            "start_date": today.isoformat(),
        },
    )
    assert weekly_resp.status_code == 201

    # 3. Custom weekday reminder
    custom_resp = await client.post(
        "/reminders",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "title": "MWF Dose",
            "reminder_time": "20:00",
            "timezone": "UTC",
            "recurrence_type": "custom_weekdays",
            "weekdays": [0, 2, 4],
            "start_date": today.isoformat(),
        },
    )
    assert custom_resp.status_code == 201

    # Weekly without weekdays rejected
    bad_weekly = await client.post(
        "/reminders",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "title": "Bad Weekly",
            "reminder_time": "10:00",
            "timezone": "UTC",
            "recurrence_type": "weekly",
            "weekdays": [],
            "start_date": today.isoformat(),
        },
    )
    assert bad_weekly.status_code == 422

    # List & filter
    all_rems = await client.get("/reminders", headers=headers)
    assert len(all_rems.json()) == 3

    # Update
    upd = await client.put(
        f"/reminders/{daily['id']}",
        headers=headers,
        json={"title": "Morning Dose Updated", "reminder_time": "08:30"},
    )
    assert upd.status_code == 200
    assert upd.json()["title"] == "Morning Dose Updated"
    assert upd.json()["reminder_time"] == "08:30"

    # Deactivate & reactivate
    off = await client.patch(
        f"/reminders/{daily['id']}/status",
        headers=headers,
        json={"is_active": False},
    )
    assert off.status_code == 200
    assert off.json()["is_active"] is False

    active_only = await client.get("/reminders", headers=headers, params={"is_active": True})
    assert len(active_only.json()) == 2

    # Delete
    del_resp = await client.delete(f"/reminders/{daily['id']}", headers=headers)
    assert del_resp.status_code == 204
    assert (await client.get(f"/reminders/{daily['id']}", headers=headers)).status_code == 404


@pytest.mark.asyncio
async def test_cross_user_and_ownership_protection(client: AsyncClient) -> None:
    _, headers_a, med_a = await _register_login_and_med(
        client,
        "User A",
        "rem_a@example.com",
    )
    _, headers_b, med_b = await _register_login_and_med(
        client,
        "User B",
        "rem_b@example.com",
    )

    fp_a = await client.post(
        "/family-profiles",
        headers=headers_a,
        json={"full_name": "A Relative", "relationship": "Spouse"},
    )
    fp_a_id = fp_a.json()["id"]

    # User B cannot create reminder for User A's medicine
    cross_med = await client.post(
        "/reminders",
        headers=headers_b,
        json={
            "medicine_id": med_a["id"],
            "title": "Unauthorized",
            "reminder_time": "08:00",
            "timezone": "UTC",
            "recurrence_type": "daily",
            "start_date": date.today().isoformat(),
        },
    )
    assert cross_med.status_code == 404

    # User B cannot link User A's family profile
    cross_fp = await client.post(
        "/reminders",
        headers=headers_b,
        json={
            "medicine_id": med_b["id"],
            "family_profile_id": fp_a_id,
            "title": "Unauthorized FP",
            "reminder_time": "08:00",
            "timezone": "UTC",
            "recurrence_type": "daily",
            "start_date": date.today().isoformat(),
        },
    )
    assert cross_fp.status_code == 404

    # User A creates valid reminder; User B cannot read/update/delete it
    rem_a = await client.post(
        "/reminders",
        headers=headers_a,
        json={
            "medicine_id": med_a["id"],
            "title": "Private Reminder",
            "reminder_time": "09:00",
            "timezone": "UTC",
            "recurrence_type": "daily",
            "start_date": date.today().isoformat(),
        },
    )
    rem_id = rem_a.json()["id"]
    assert (await client.get(f"/reminders/{rem_id}", headers=headers_b)).status_code == 404
    assert (await client.put(f"/reminders/{rem_id}", headers=headers_b, json={"title": "Tampered"})).status_code == 404
    assert (await client.delete(f"/reminders/{rem_id}", headers=headers_b)).status_code == 404


@pytest.mark.asyncio
async def test_notifications_timezone_and_idempotency(client: AsyncClient) -> None:
    _, headers, med = await _register_login_and_med(
        client,
        "Notif User",
        "notif@example.com",
    )

    # Create daily reminder at 08:00 Asia/Kolkata (02:30 UTC)
    rem_resp = await client.post(
        "/reminders",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "title": "IST Morning Dose",
            "reminder_time": "08:00",
            "timezone": "Asia/Kolkata",
            "recurrence_type": "daily",
            "start_date": "2026-12-20",
        },
    )
    assert rem_resp.status_code == 201

    # Reference time: 2026-12-20T03:00:00Z (08:30 IST — due 30 min ago!)
    ref_time = "2026-12-20T03:00:00Z"

    # Today endpoint respects timezone boundary
    today_ist = await client.get(
        "/reminders/today",
        headers=headers,
        params={"timezone": "Asia/Kolkata", "reference_time": ref_time},
    )
    assert today_ist.status_code == 200
    assert len(today_ist.json()) == 1
    assert today_ist.json()[0]["scheduled_at_utc"].startswith("2026-12-20T02:30:00")

    # Generate due notifications twice — second run must create 0 duplicates
    gen1 = await client.post(
        "/notifications/generate-due",
        headers=headers,
        params={"reference_time": ref_time, "lookback_hours": 12},
    )
    assert gen1.status_code == 200
    assert gen1.json()["generated_count"] == 1
    notif_id = gen1.json()["notifications"][0]["id"]

    gen2 = await client.post(
        "/notifications/generate-due",
        headers=headers,
        params={"reference_time": ref_time, "lookback_hours": 12},
    )
    assert gen2.status_code == 200
    assert gen2.json()["generated_count"] == 0

    # Unread count & mark read
    unread = await client.get("/notifications/unread-count", headers=headers)
    assert unread.json()["unread_count"] == 1

    read_resp = await client.patch(f"/notifications/{notif_id}/read", headers=headers)
    assert read_resp.status_code == 200
    assert read_resp.json()["is_read"] is True

    unread_after = await client.get("/notifications/unread-count", headers=headers)
    assert unread_after.json()["unread_count"] == 0


@pytest.mark.asyncio
async def test_logs_missed_doses_corrections_and_adherence_reports(
    client: AsyncClient,
) -> None:
    _, headers, med = await _register_login_and_med(
        client,
        "Adh User",
        "adh@example.com",
        med_name="AdhMed",
    )

    today = datetime.now(UTC).date()
    start_day = today - timedelta(days=3)

    rem_resp = await client.post(
        "/reminders",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "title": "Daily Adh Reminder",
            "reminder_time": "08:00",
            "timezone": "UTC",
            "recurrence_type": "daily",
            "start_date": start_day.isoformat(),
        },
    )
    rem_id = rem_resp.json()["id"]

    occ_day0 = datetime(start_day.year, start_day.month, start_day.day, 8, 0, tzinfo=UTC)
    occ_day1 = occ_day0 + timedelta(days=1)
    occ_day2 = occ_day0 + timedelta(days=2)
    future_ref = occ_day2 + timedelta(hours=3)

    # Record Taken for day 0
    log1 = await client.post(
        "/medication-logs",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "reminder_id": rem_id,
            "scheduled_at": occ_day0.isoformat(),
            "recorded_at": occ_day0.isoformat(),
            "status": "Taken",
        },
    )
    assert log1.status_code == 201

    # Duplicate log for same reminder occurrence rejected (409)
    dup_log = await client.post(
        "/medication-logs",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "reminder_id": rem_id,
            "scheduled_at": occ_day0.isoformat(),
            "status": "Taken",
        },
    )
    assert dup_log.status_code == 409

    # Record Skipped for day 1
    log2 = await client.post(
        "/medication-logs",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "reminder_id": rem_id,
            "scheduled_at": occ_day1.isoformat(),
            "recorded_at": occ_day1.isoformat(),
            "status": "Skipped",
        },
    )
    assert log2.status_code == 201

    # Identify missed doses as of occ_day2 + 3h (grace 60m) -> day 2 is Missed, future NOT missed
    missed_resp = await client.get(
        "/medication-logs/missed",
        headers=headers,
        params={
            "reference_time": future_ref.isoformat(),
            "lookback_days": 5,
            "grace_minutes": 60,
        },
    )
    assert missed_resp.status_code == 200
    missed_items = missed_resp.json()
    assert len(missed_items) == 1
    assert missed_items[0]["auto_marked_missed"] is True
    missed_id = missed_items[0]["id"]

    # Calling /missed again does not duplicate missed records
    missed_again = await client.get(
        "/medication-logs/missed",
        headers=headers,
        params={
            "reference_time": future_ref.isoformat(),
            "lookback_days": 5,
            "grace_minutes": 60,
        },
    )
    assert len(missed_again.json()) == 1

    # Summary before correction: 1 Taken, 1 Skipped, 1 Missed -> 33.33%
    sum1 = await client.get("/adherence/summary", headers=headers)
    assert sum1.status_code == 200
    assert sum1.json()["taken_count"] == 1
    assert sum1.json()["skipped_count"] == 1
    assert sum1.json()["missed_count"] == 1
    assert sum1.json()["adherence_percentage"] == 33.33

    # User explicitly corrects missed dose -> Taken
    corr = await client.put(
        f"/medication-logs/{missed_id}",
        headers=headers,
        json={"status": "Taken", "note": "Forgot to log earlier"},
    )
    assert corr.status_code == 200
    assert corr.json()["status"] == "Taken"
    assert corr.json()["auto_marked_missed"] is False

    # Summary after correction: 2 Taken, 1 Skipped, 0 Missed -> 66.67%
    sum2 = await client.get("/adherence/summary", headers=headers)
    assert sum2.json()["taken_count"] == 2
    assert sum2.json()["missed_count"] == 0
    assert sum2.json()["adherence_percentage"] == 66.67

    # Medicine-specific report
    med_rep = await client.get(f"/adherence/medicine/{med['id']}", headers=headers)
    assert med_rep.status_code == 200
    assert med_rep.json()["medicine_name"] == "AdhMed"
    assert med_rep.json()["adherence_percentage"] == 66.67

    # Weekly trend report
    weekly = await client.get("/adherence/weekly", headers=headers, params={"weeks": 4})
    assert weekly.status_code == 200
    assert weekly.json()["weeks"] == 4
    assert len(weekly.json()["data"]) == 4


@pytest.mark.asyncio
async def test_future_reminder_never_marked_missed(client: AsyncClient) -> None:
    _, headers, med = await _register_login_and_med(
        client,
        "Future User",
        "future@example.com",
    )
    tomorrow = date.today() + timedelta(days=1)

    await client.post(
        "/reminders",
        headers=headers,
        json={
            "medicine_id": med["id"],
            "title": "Tomorrow Dose",
            "reminder_time": "10:00",
            "timezone": "UTC",
            "recurrence_type": "once",
            "start_date": tomorrow.isoformat(),
        },
    )

    missed = await client.get("/medication-logs/missed", headers=headers)
    assert missed.status_code == 200
    assert missed.json() == []


@pytest.mark.asyncio
async def test_confirmed_prescription_reminder_proposals_creation_dedup_and_guards(
    client: AsyncClient,
) -> None:
    """Verify automatic reminder proposals apply strictly to confirmed prescriptions."""
    import pymupdf

    _, headers_a, manual_med = await _register_login_and_med(
        client,
        "RxRem Owner",
        "rxrem_a@example.com",
        med_name="ManualVitaminC",
    )
    _, headers_b, _ = await _register_login_and_med(
        client,
        "Other User",
        "rxrem_b@example.com",
        med_name="OtherMed",
    )

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Date: 2026-12-24\nDr. Arvind Rao\n"
        "Tab. Amoxicillin 500 mg\n1-0-1\nAfter food\nFor 5 days\n"
        "Tab. Pantoprazole 40 mg\nOnce daily\nBefore breakfast",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    up = await client.post(
        "/prescriptions/upload",
        headers=headers_a,
        files={"file": ("rx_plan.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    rx_id = up.json()["id"]

    # Must NEVER propose or create reminders before explicit user review & confirmation
    assert (await client.get(f"/prescriptions/{rx_id}/reminder-proposals", headers=headers_a)).status_code == 400
    assert (await client.get(f"/prescriptions/{rx_id}/reminder-proposals", headers=headers_b)).status_code == 404

    review = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers_a,
        json={
            "prescription_date": "2026-12-24",
            "prescribing_doctor": "Dr. Arvind Rao",
            "medicines": [
                {
                    "name": "Amoxicillin",
                    "strength": "500 mg",
                    "frequency": "1-0-1",
                    "food_instructions": "After food",
                    "duration": "For 5 days",
                },
                {
                    "name": "Pantoprazole",
                    "strength": "40 mg",
                    "frequency": "Once daily",
                    "food_instructions": "Before meals",
                    "duration": None,
                },
            ],
        },
    )
    assert review.status_code == 200

    # Still blocked until explicitly confirmed
    assert (await client.get(f"/prescriptions/{rx_id}/reminder-proposals", headers=headers_a)).status_code == 400

    confirm = await client.post(
        f"/prescriptions/{rx_id}/confirm",
        headers=headers_a,
        json={
            "add_to_medicines": True,
            "acknowledged_safety_disclaimer": True,
            "auto_create_reminders": False,
        },
    )
    assert confirm.status_code == 200
    created_med_ids = confirm.json()["created_medicine_ids"]
    assert len(created_med_ids) == 2

    proposals_resp = await client.get(f"/prescriptions/{rx_id}/reminder-proposals", headers=headers_a)
    assert proposals_resp.status_code == 200
    proposals = proposals_resp.json()["proposals"]
    assert len(proposals) == 2

    amox_prop = proposals[0]
    assert amox_prop["proposed_slot_count"] == 2
    assert amox_prop["proposed_slots"][0]["suggested_time"] is None
    assert amox_prop["food_instructions"] == "After food"
    assert amox_prop["duration_days"] == 5
    assert amox_prop["proposed_end_date"] == "2026-12-28"
    assert amox_prop["duration_missing"] is False

    panto_prop = proposals[1]
    assert panto_prop["proposed_slot_count"] == 1
    assert panto_prop["proposed_end_date"] is None
    assert panto_prop["duration_missing"] is True

    # Manually added medicine MUST be rejected by prescription reminder creation
    bad_manual = await client.post(
        f"/prescriptions/{rx_id}/create-reminders",
        headers=headers_a,
        json={
            "timezone": "Asia/Kolkata",
            "items": [
                {
                    "medicine_id": manual_med["id"],
                    "schedule_times": ["09:00"],
                    "start_date": "2026-12-24",
                }
            ],
        },
    )
    assert bad_manual.status_code == 400

    # Create user-confirmed times -> creates 3 reminders (2 for Amoxicillin, 1 for Pantoprazole)
    create_resp = await client.post(
        f"/prescriptions/{rx_id}/create-reminders",
        headers=headers_a,
        json={
            "timezone": "Asia/Kolkata",
            "items": [
                {
                    "medicine_id": amox_prop["medicine_id"],
                    "schedule_times": ["08:30", "20:30"],
                    "start_date": "2026-12-24",
                    "end_date": "2026-12-28",
                    "food_instructions": "After food",
                },
                {
                    "medicine_id": panto_prop["medicine_id"],
                    "schedule_times": ["07:00"],
                    "start_date": "2026-12-24",
                    "end_date": None,
                    "food_instructions": "Before meals",
                },
            ],
        },
    )
    assert create_resp.status_code == 201
    created_rems = create_resp.json()["created_reminders"]
    assert len(created_rems) == 3
    assert created_rems[0]["food_instructions"] == "After food"
    assert created_rems[0]["source_type"] == "prescription_confirmed"

    # Re-submitting without replace_existing=True MUST NOT create duplicate reminders
    dup_resp = await client.post(
        f"/prescriptions/{rx_id}/create-reminders",
        headers=headers_a,
        json={
            "timezone": "Asia/Kolkata",
            "items": [
                {
                    "medicine_id": amox_prop["medicine_id"],
                    "schedule_times": ["08:30", "20:30"],
                    "start_date": "2026-12-24",
                    "end_date": "2026-12-28",
                }
            ],
        },
    )
    assert dup_resp.status_code == 201
    assert dup_resp.json()["created_reminders"] == []
    assert dup_resp.json()["skipped_duplicates"] == 2

    # Editing prescription preserves existing reminders unless replace_existing=True
    edit_rx = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers_a,
        json={
            "prescription_date": "2026-12-24",
            "medicines": [
                {"name": "Amoxicillin", "strength": "500 mg", "frequency": "1-0-1", "food_instructions": "After food", "duration": "For 5 days"},
            ],
        },
    )
    assert edit_rx.status_code == 200
    rems_preserved = await client.get("/reminders", headers=headers_a)
    assert len(rems_preserved.json()) == 3


@pytest.mark.asyncio
async def test_auto_create_reminders_from_confirmed_prescription_and_safe_edits(
    client: AsyncClient,
) -> None:
    """Task 9: configured slot times, finite end dates, unresolved skipping, no dupes, edit sync, delete cascade."""
    import pymupdf

    _, headers_a, _ = await _register_login_and_med(client, "AutoRem A", "autorem_a@example.com")
    _, headers_b, _ = await _register_login_and_med(client, "AutoRem B", "autorem_b@example.com")

    # Configure user's custom Morning / Afternoon / Evening / Bedtime slot times in Profile & Settings
    prof_upd = await client.put(
        "/users/profile",
        headers=headers_a,
        json={
            "preferred_timezone": "Asia/Kolkata",
            "reminder_times": {
                "morning": "07:30",
                "afternoon": "13:30",
                "evening": "19:45",
                "bedtime": "22:15",
            },
        },
    )
    assert prof_upd.status_code == 200
    assert prof_upd.json()["reminder_times"]["afternoon"] == "13:30"

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Date: 2026-12-24\nTab. SampleMed 400 mg\n0-1-0\nx 5 days")
    pdf_bytes = doc.tobytes()
    doc.close()

    up = await client.post(
        "/prescriptions/upload",
        headers=headers_a,
        files={"file": ("auto_rx.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    rx_id = up.json()["id"]

    # Review with resolved (0-1-0, 1-0-1) + unresolved frequency ("After food" / "2 teaspoons")
    review = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers_a,
        json={
            "prescription_date": "2026-12-24",
            "medicines": [
                {
                    "name": "Evion",
                    "medicine_form": "Capsule",
                    "strength": "400 mg",
                    "frequency_pattern": "0-1-0",
                    "frequency": "Once daily (Afternoon)",
                    "duration": "3 months",
                    "food_instructions": "After food",
                },
                {
                    "name": "Oflox-OZ",
                    "medicine_form": "Tablet",
                    "frequency_pattern": "1-0-1",
                    "frequency": "Twice daily (Morning and evening)",
                    "duration": "5 days",
                },
                {
                    "name": "Gaviscon",
                    "medicine_form": "Syrup",
                    "dose_per_administration": "2 teaspoons",
                    "food_instructions": "30 minutes after food",
                    "frequency": None,
                },
            ],
        },
    )
    assert review.status_code == 200
    # Unconfirmed prescription NEVER creates reminders
    assert len((await client.get("/reminders", headers=headers_a)).json()) == 0

    # Confirm with auto_create_reminders=True (default)
    conf1 = await client.post(
        f"/prescriptions/{rx_id}/confirm",
        headers=headers_a,
        json={"add_to_medicines": True, "acknowledged_safety_disclaimer": True},
    )
    assert conf1.status_code == 200
    c1 = conf1.json()
    assert len(c1["created_medicine_ids"]) == 3
    assert len(c1["created_reminder_ids"]) == 3  # 1 afternoon (Evion) + 2 morning/evening (Oflox-OZ); Gaviscon skipped!
    assert [item["name"] for item in c1["skipped_reminder_medicines"]] == ["Gaviscon"]

    rems1 = (await client.get("/reminders", headers=headers_a)).json()
    assert len(rems1) == 3
    evion_rem = next(r for r in rems1 if "Evion" in r["title"])
    assert evion_rem["reminder_time"] == "13:30"
    assert evion_rem["slot_period"] == "afternoon"
    assert evion_rem["start_date"] == "2026-12-24"
    assert evion_rem["end_date"] == "2027-03-23"  # 90 days inclusive from 2026-12-24
    assert evion_rem["food_instructions"] == "After food"

    oflox_rems = sorted(
        (r for r in rems1 if "Oflox-OZ" in r["title"]),
        key=lambda x: x["reminder_time"],
    )
    assert [(r["reminder_time"], r["slot_period"], r["end_date"]) for r in oflox_rems] == [
        ("07:30", "morning", "2026-12-28"),
        ("19:45", "evening", "2026-12-28"),
    ]

    # Other user cannot inspect or touch any of these medicines/reminders
    assert (await client.get("/reminders", headers=headers_b)).json() == []
    assert (await client.get(f"/prescriptions/{rx_id}", headers=headers_b)).status_code == 404

    # Re-confirming again MUST NOT create duplicate medicines or duplicate reminders
    conf2 = await client.post(
        f"/prescriptions/{rx_id}/confirm",
        headers=headers_a,
        json={"add_to_medicines": True, "acknowledged_safety_disclaimer": True},
    )
    assert conf2.status_code == 200
    assert conf2.json()["created_medicine_ids"] == c1["created_medicine_ids"]
    assert len((await client.get("/reminders", headers=headers_a)).json()) == 3

    # Editing confirmed prescription changes Oflox-OZ from 1-0-1 to 1-1-1 & updates Gaviscon frequency -> safely updates reminders
    edit_conf = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers_a,
        json={
            "prescription_date": "2026-12-24",
            "medicines": [
                {
                    "name": "Evion",
                    "medicine_form": "Capsule",
                    "strength": "400 mg",
                    "frequency_pattern": "0-1-0",
                    "frequency": "Once daily (Afternoon)",
                    "duration": "3 months",
                    "food_instructions": "After food",
                },
                {
                    "name": "Oflox-OZ",
                    "medicine_form": "Tablet",
                    "frequency_pattern": "1-1-1",
                    "frequency": "Three times daily",
                    "duration": "7 days",
                },
                {
                    "name": "Gaviscon",
                    "medicine_form": "Syrup",
                    "dose_per_administration": "2 teaspoons",
                    "food_instructions": "30 minutes after food",
                    "frequency_pattern": "0-0-1",
                    "frequency": "Once daily (Evening)",
                    "duration": "5 days",
                },
            ],
        },
    )
    assert edit_conf.status_code == 200
    ed = edit_conf.json()
    assert ed["verification_status"] == "confirmed"
    assert ed["skipped_reminder_medicines"] == []
    rems_after_edit = (await client.get("/reminders", headers=headers_a)).json()
    assert len(rems_after_edit) == 5  # 1 (Evion) + 3 (Oflox-OZ 1-1-1) + 1 (Gaviscon)
    meds_after_edit = (await client.get("/medicines", headers=headers_a)).json()
    assert len(meds_after_edit) == 4  # 1 initial helper medicine + 3 confirmed Rx medicines
    oflox_edited = [r for r in rems_after_edit if "Oflox-OZ" in r["title"]]
    assert len(oflox_edited) == 3
    assert all(r["end_date"] == "2026-12-30" for r in oflox_edited)
    gav_rem = next(r for r in rems_after_edit if "Gaviscon" in r["title"])
    assert gav_rem["dose_per_administration"] == "2 teaspoons"
    assert gav_rem["reminder_time"] == "19:45"

    # Expired finite treatment MUST NOT trigger false missed doses after end_date
    future_ref = "2027-01-10T10:00:00Z"
    miss_resp = await client.get(
        "/medication-logs/missed",
        headers=headers_a,
        params={"reference_time": future_ref, "lookback_days": 7, "grace_minutes": 60},
    )
    assert miss_resp.status_code == 200
    logs_after_sweep = (await client.get("/medication-logs", headers=headers_a)).json()
    assert not any(
        str(lg.get("scheduled_at", "")).startswith("2027-01-")
        and lg.get("medicine_id") == c1["created_medicine_ids"][1]
        for lg in logs_after_sweep
    )

    # Deleting a medicine cleans up its linked reminders safely (zero orphan reminders!)
    evion_med_id = c1["created_medicine_ids"][0]
    assert (await client.delete(f"/medicines/{evion_med_id}", headers=headers_a)).status_code == 204
    rems_after_delete = (await client.get("/reminders", headers=headers_a)).json()
    assert all(r["medicine_id"] != evion_med_id for r in rems_after_delete)
    assert len(rems_after_delete) == 4
