"""Doctor appointment reminders CRUD service (timezone-aware, owner-scoped)."""

from datetime import UTC, date, datetime, time
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException, status
from pymongo import ASCENDING, ReturnDocument

from app.database import get_collection


def _parse_oid(value: str, label: str = "appointment_id") -> ObjectId:
    try:
        return ObjectId(value)
    except InvalidId as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label} format.",
        ) from exc


def _compute_appointment_utc(appt_date: date, appt_time: str, tz_name: str) -> datetime:
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid timezone: '{tz_name}'.",
        ) from exc
    parts = appt_time.strip().split(":")
    if len(parts) != 2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Appointment time must use HH:MM 24-hour format.",
        )
    hour, minute = int(parts[0]), int(parts[1])
    local_dt = datetime.combine(appt_date, time(hour, minute), tzinfo=tz)
    return local_dt.astimezone(UTC)


def _serialize_appointment(doc: dict[str, Any]) -> dict[str, Any]:
    dt_utc = doc.get("appointment_datetime_utc")
    if isinstance(dt_utc, datetime) and dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=UTC)
    return {
        "id": str(doc["_id"]),
        "owner_user_id": doc["owner_user_id"],
        "family_profile_id": doc.get("family_profile_id"),
        "doctor_name": doc["doctor_name"],
        "specialty": doc.get("specialty"),
        "appointment_date": doc["appointment_date"],
        "appointment_time": doc["appointment_time"],
        "timezone": doc.get("timezone", "Asia/Kolkata"),
        "appointment_datetime_utc": dt_utc,
        "location": doc.get("location"),
        "notes": doc.get("notes"),
        "reminder_minutes_before": int(doc.get("reminder_minutes_before", 60)),
        "status": doc.get("status", "scheduled"),
        "created_at": doc["created_at"],
        "updated_at": doc["updated_at"],
    }


async def _verify_family_profile(owner_user_id: str, family_profile_id: str | None) -> None:
    if not family_profile_id or not family_profile_id.strip():
        return
    oid = _parse_oid(family_profile_id.strip(), label="family_profile_id")
    exists = await get_collection("family_profiles").find_one(
        {"_id": oid, "owner_user_id": owner_user_id},
        {"_id": 1},
    )
    if exists is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Family profile not found.")


async def create_appointment(owner_user_id: str, data: dict[str, Any]) -> dict[str, Any]:
    family_id = (data.get("family_profile_id") or "").strip() or None
    await _verify_family_profile(owner_user_id, family_id)
    appt_date: date = data["appointment_date"]
    appt_time: str = data["appointment_time"].strip()
    tz_name: str = (data.get("timezone") or "Asia/Kolkata").strip()
    dt_utc = _compute_appointment_utc(appt_date, appt_time, tz_name)

    now = datetime.now(UTC)
    doc: dict[str, Any] = {
        "owner_user_id": owner_user_id,
        "family_profile_id": family_id,
        "doctor_name": data["doctor_name"].strip(),
        "specialty": (data.get("specialty") or "").strip() or None,
        "appointment_date": appt_date.isoformat(),
        "appointment_time": appt_time,
        "timezone": tz_name,
        "appointment_datetime_utc": dt_utc,
        "location": (data.get("location") or "").strip() or None,
        "notes": (data.get("notes") or "").strip() or None,
        "reminder_minutes_before": int(data.get("reminder_minutes_before", 60)),
        "status": data.get("status", "scheduled"),
        "created_at": now,
        "updated_at": now,
    }
    res = await get_collection("appointments").insert_one(doc)
    doc["_id"] = res.inserted_id
    return _serialize_appointment(doc)


async def list_appointments(
    owner_user_id: str,
    family_profile_id: str | None = None,
    status_filter: str | None = None,
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"owner_user_id": owner_user_id}
    if family_profile_id and family_profile_id.strip():
        await _verify_family_profile(owner_user_id, family_profile_id)
        query["family_profile_id"] = family_profile_id.strip()
    if status_filter and status_filter.strip():
        query["status"] = status_filter.strip()
    docs = await get_collection("appointments").find(query).sort(
        "appointment_datetime_utc",
        ASCENDING,
    ).to_list(length=None)
    return [_serialize_appointment(d) for d in docs]


async def update_appointment(
    owner_user_id: str,
    appointment_id: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    oid = _parse_oid(appointment_id)
    col = get_collection("appointments")
    existing = await col.find_one({"_id": oid, "owner_user_id": owner_user_id})
    if existing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Appointment not found.")

    clean: dict[str, Any] = {}
    if "family_profile_id" in updates:
        fid = (updates["family_profile_id"] or "").strip() or None
        await _verify_family_profile(owner_user_id, fid)
        clean["family_profile_id"] = fid
    for str_field in ("doctor_name", "specialty", "location", "notes", "status"):
        if str_field in updates and updates[str_field] is not None:
            val = updates[str_field].strip()
            clean[str_field] = val if val or str_field in ("doctor_name", "status") else None
    if "reminder_minutes_before" in updates and updates["reminder_minutes_before"] is not None:
        clean["reminder_minutes_before"] = int(updates["reminder_minutes_before"])

    eff_date = updates.get("appointment_date") or date.fromisoformat(existing["appointment_date"])
    eff_time = updates.get("appointment_time") or existing["appointment_time"]
    eff_tz = updates.get("timezone") or existing.get("timezone", "Asia/Kolkata")
    if any(k in updates for k in ("appointment_date", "appointment_time", "timezone")):
        clean["appointment_date"] = eff_date.isoformat()
        clean["appointment_time"] = eff_time.strip()
        clean["timezone"] = eff_tz.strip()
        clean["appointment_datetime_utc"] = _compute_appointment_utc(eff_date, eff_time, eff_tz)

    clean["updated_at"] = datetime.now(UTC)
    updated = await col.find_one_and_update(
        {"_id": oid, "owner_user_id": owner_user_id},
        {"$set": clean},
        return_document=ReturnDocument.AFTER,
    )
    assert updated is not None
    return _serialize_appointment(updated)


async def delete_appointment(owner_user_id: str, appointment_id: str) -> None:
    oid = _parse_oid(appointment_id)
    res = await get_collection("appointments").delete_one(
        {"_id": oid, "owner_user_id": owner_user_id},
    )
    if res.deleted_count == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Appointment not found.")
    await get_collection("notifications").delete_many(
        {"owner_user_id": owner_user_id, "reminder_id": f"appointment:{appointment_id}"},
    )
