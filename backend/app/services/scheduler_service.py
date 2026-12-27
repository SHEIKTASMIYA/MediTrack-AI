"""Persistent server-side background scheduler for MediTrack AI.

Runs periodically inside FastAPI lifespan (and can also be triggered by an
external cron job via POST /internal/scheduler/tick) so due reminder
notifications, missed-dose tracking, doctor appointment reminders, low-stock
alerts, and expiry alerts work even when no browser tab is open.

Never auto-marks any dose as Taken.
"""

import asyncio
import logging
from datetime import UTC, date, datetime, timedelta
from typing import Any

from pymongo.errors import DuplicateKeyError

from app.config import settings
from app.database import get_collection
from app.schemas.notification import NotificationChannel
from app.services.adherence_service import identify_and_record_missed_doses
from app.services.notification_service import generate_due_notifications
from app.services.push_service import dispatch_push_to_user

logger = logging.getLogger(__name__)
_last_tick_summary: dict[str, Any] | None = None


def get_last_scheduler_tick() -> dict[str, Any] | None:
    return _last_tick_summary


async def _generate_inventory_and_expiry_alerts(
    owner_user_id: str,
    today: date,
) -> int:
    """Create daily idempotent low-stock and expiring-soon in-app notifications."""
    meds_col = get_collection("medicines")
    notif_col = get_collection("notifications")
    day_anchor = datetime(today.year, today.month, today.day, tzinfo=UTC)
    created = 0

    low_meds = await meds_col.find(
        {
            "owner_user_id": owner_user_id,
            "status": "Active",
            "$expr": {"$lte": ["$stock_quantity", "$low_stock_threshold"]},
        }
    ).to_list(length=50)

    for med in low_meds:
        mid = str(med["_id"])
        rem_key = f"low_stock:{mid}"
        doc = {
            "owner_user_id": owner_user_id,
            "reminder_id": rem_key,
            "medicine_id": mid,
            "family_profile_id": med.get("family_profile_id"),
            "title": f"Low stock: {med['name']}",
            "message": f"Only {med.get('stock_quantity', 0)} {med.get('stock_unit', 'units')} remaining (threshold {med.get('low_stock_threshold', 0)}).",
            "channel": NotificationChannel.IN_APP.value,
            "category": "low_stock",
            "scheduled_at": day_anchor,
            "is_read": False,
            "read_at": None,
            "created_at": datetime.now(UTC),
        }
        try:
            await notif_col.insert_one(doc)
            created += 1
        except DuplicateKeyError:
            pass

    cutoff = (today + timedelta(days=30)).isoformat()
    exp_meds = await meds_col.find(
        {
            "owner_user_id": owner_user_id,
            "status": "Active",
            "expiry_date": {"$gte": today.isoformat(), "$lte": cutoff},
        }
    ).to_list(length=50)

    for med in exp_meds:
        mid = str(med["_id"])
        rem_key = f"expiry:{mid}"
        doc = {
            "owner_user_id": owner_user_id,
            "reminder_id": rem_key,
            "medicine_id": mid,
            "family_profile_id": med.get("family_profile_id"),
            "title": f"Expiring soon: {med['name']}",
            "message": f"Expires on {med.get('expiry_date')}. Please plan a replacement.",
            "channel": NotificationChannel.IN_APP.value,
            "category": "expiry",
            "scheduled_at": day_anchor,
            "is_read": False,
            "read_at": None,
            "created_at": datetime.now(UTC),
        }
        try:
            await notif_col.insert_one(doc)
            created += 1
        except DuplicateKeyError:
            pass

    return created


async def _generate_appointment_alerts(
    owner_user_id: str,
    now_utc: datetime,
) -> int:
    """Create idempotent upcoming doctor appointment notifications."""
    appts_col = get_collection("appointments")
    notif_col = get_collection("notifications")
    upcoming = await appts_col.find(
        {
            "owner_user_id": owner_user_id,
            "status": "scheduled",
            "appointment_datetime_utc": {"$gte": now_utc},
        }
    ).to_list(length=50)

    created = 0
    for appt in upcoming:
        appt_dt: datetime = appt["appointment_datetime_utc"]
        if appt_dt.tzinfo is None:
            appt_dt = appt_dt.replace(tzinfo=UTC)
        minutes_before = int(appt.get("reminder_minutes_before", 60))
        trigger_at = appt_dt - timedelta(minutes=minutes_before)
        if trigger_at <= now_utc:
            aid = str(appt["_id"])
            title = f"Doctor appointment: {appt['doctor_name']}"
            msg = (
                f"Scheduled for {appt['appointment_date']} at {appt['appointment_time']} "
                f"({appt.get('timezone', 'UTC')})."
            )
            if appt.get("location"):
                msg += f" Location: {appt['location']}"
            doc = {
                "owner_user_id": owner_user_id,
                "reminder_id": f"appointment:{aid}",
                "medicine_id": f"appointment:{aid}",
                "family_profile_id": appt.get("family_profile_id"),
                "title": title,
                "message": msg,
                "channel": NotificationChannel.IN_APP.value,
                "category": "appointment",
                "scheduled_at": trigger_at,
                "is_read": False,
                "read_at": None,
                "created_at": now_utc,
            }
            try:
                await notif_col.insert_one(doc)
                created += 1
                await dispatch_push_to_user(owner_user_id, title, msg, tag=f"appt-{aid}", url="/appointments")
            except DuplicateKeyError:
                pass
    return created


async def run_scheduler_tick(reference_time_utc: datetime | None = None) -> dict[str, Any]:
    """Execute one idempotent scheduling pass across all users."""
    global _last_tick_summary
    now_utc = reference_time_utc or datetime.now(UTC)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=UTC)
    today = now_utc.date()

    owner_ids: set[str] = set()
    for col_name in ("reminders", "appointments", "medicines"):
        try:
            ids = await get_collection(col_name).distinct("owner_user_id")
            owner_ids.update(str(i) for i in ids if i)
        except Exception:
            continue

    due_created = 0
    missed_checked = 0
    alert_created = 0
    appt_created = 0
    push_attempted = 0
    push_sent = 0

    for owner_id in owner_ids:
        try:
            res = await generate_due_notifications(owner_id, reference_time_utc=now_utc, lookback_hours=6)
            due_created += res.generated_count
            for notif in res.notifications:
                push_attempted += 1
                push_res = await dispatch_push_to_user(
                    owner_id,
                    notif.title,
                    notif.message,
                    tag=f"rem-{notif.reminder_id}",
                    url="/reminders",
                )
                push_sent += int(push_res.get("sent", 0))

            await identify_and_record_missed_doses(owner_id, reference_time_utc=now_utc, lookback_days=2)
            missed_checked += 1

            alert_created += await _generate_inventory_and_expiry_alerts(owner_id, today)
            appt_created += await _generate_appointment_alerts(owner_id, now_utc)
        except Exception as exc:
            logger.warning("Scheduler tick error for one user (%s).", type(exc).__name__)

    summary = {
        "ran_at_utc": now_utc.isoformat(),
        "users_checked": len(owner_ids),
        "due_notifications_created": due_created,
        "missed_dose_checks": missed_checked,
        "inventory_expiry_alerts_created": alert_created,
        "appointment_alerts_created": appt_created,
        "push_attempted": push_attempted,
        "push_sent": push_sent,
    }
    _last_tick_summary = summary
    return summary


async def scheduler_loop(stop_event: asyncio.Event) -> None:
    """Long-running background loop inside FastAPI lifespan."""
    interval = max(15, int(settings.SCHEDULER_INTERVAL_SECONDS))
    logger.info("Background scheduler started (interval=%ss).", interval)
    while not stop_event.is_set():
        try:
            await run_scheduler_tick()
        except Exception as exc:
            logger.warning("Scheduler loop error (%s).", type(exc).__name__)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except TimeoutError:
            pass
    logger.info("Background scheduler stopped.")
