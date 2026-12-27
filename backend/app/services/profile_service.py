"""Business logic for personal user profile and family profile management."""

from datetime import UTC, date, datetime
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException, status
from pymongo import ASCENDING, ReturnDocument

from app.database import get_collection
from app.schemas.profile import (
    DEFAULT_REMINDER_TIMES,
    FamilyProfileCreateRequest,
    FamilyProfileResponse,
    FamilyProfileUpdateRequest,
    ReminderSlotTimes,
    UserProfileResponse,
    UserProfileUpdateRequest,
)


def _parse_object_id(value: str, label: str = "profile_id") -> ObjectId:
    """Parse a MongoDB ObjectId string or raise HTTP 400."""
    try:
        return ObjectId(value)
    except InvalidId as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label} format.",
        ) from exc


def _serialize_user_profile(doc: dict[str, Any]) -> UserProfileResponse:
    user_id = doc.get("supabase_user_id") or str(doc["_id"])
    raw_times = doc.get("reminder_times")
    merged_times = dict(DEFAULT_REMINDER_TIMES)
    if isinstance(raw_times, dict):
        for k in DEFAULT_REMINDER_TIMES:
            if isinstance(raw_times.get(k), str) and raw_times[k].strip():
                merged_times[k] = raw_times[k].strip()
    return UserProfileResponse(
        id=str(user_id),
        full_name=doc["full_name"],
        email=doc["email"],
        phone_number=doc.get("phone_number"),
        preferred_timezone=doc.get("preferred_timezone") or "Asia/Kolkata",
        preferred_language=doc.get("preferred_language") or "en",
        auto_decrement_stock=bool(doc.get("auto_decrement_stock", False)),
        allergies=doc.get("allergies"),
        health_conditions=doc.get("health_conditions"),
        reminder_times=ReminderSlotTimes(**merged_times),
        created_at=doc["created_at"],
    )


def _serialize_family_profile(doc: dict[str, Any]) -> FamilyProfileResponse:
    dob_raw = doc.get("date_of_birth")
    dob = date.fromisoformat(dob_raw) if isinstance(dob_raw, str) else dob_raw
    return FamilyProfileResponse(
        id=str(doc["_id"]),
        owner_user_id=doc["owner_user_id"],
        full_name=doc["full_name"],
        relationship=doc["relationship"],
        date_of_birth=dob,
        gender=doc.get("gender"),
        phone_number=doc.get("phone_number"),
        created_at=doc["created_at"],
        updated_at=doc["updated_at"],
    )


async def get_user_profile(user_id: str) -> UserProfileResponse:
    """Return the authenticated Supabase user's MongoDB profile without sensitive fields."""
    users = get_collection("users")
    doc = await users.find_one(
        {"supabase_user_id": user_id},
        {"hashed_password": 0},
    )
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User profile not found.",
        )
    return _serialize_user_profile(doc)


async def update_user_profile(
    user_id: str,
    payload: UserProfileUpdateRequest,
) -> UserProfileResponse:
    """Update allowed personal profile fields and configurable reminder slot times."""
    updates = payload.model_dump(exclude_unset=True)

    if "preferred_timezone" in updates and updates["preferred_timezone"] is not None:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
        tz_clean = updates["preferred_timezone"].strip()
        try:
            ZoneInfo(tz_clean)
        except ZoneInfoNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid timezone: '{tz_clean}'.",
            ) from exc
        updates["preferred_timezone"] = tz_clean

    users = get_collection("users")
    if not updates:
        return await get_user_profile(user_id)

    updates["updated_at"] = datetime.now(UTC)

    updated_doc = await users.find_one_and_update(
        {"supabase_user_id": user_id},
        {"$set": updates},
        projection={"hashed_password": 0},
        return_document=ReturnDocument.AFTER,
    )
    if updated_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User profile not found.",
        )
    return _serialize_user_profile(updated_doc)


async def create_family_profile(
    owner_user_id: str,
    payload: FamilyProfileCreateRequest,
) -> FamilyProfileResponse:
    """Create a family member profile owned by the authenticated user."""
    now = datetime.now(UTC)
    document: dict[str, Any] = {
        "owner_user_id": owner_user_id,
        "full_name": payload.full_name,
        "relationship": payload.relationship,
        "date_of_birth": (
            payload.date_of_birth.isoformat()
            if payload.date_of_birth is not None
            else None
        ),
        "gender": payload.gender,
        "phone_number": payload.phone_number,
        "created_at": now,
        "updated_at": now,
    }

    collection = get_collection("family_profiles")
    result = await collection.insert_one(document)
    document["_id"] = result.inserted_id
    return _serialize_family_profile(document)


async def list_family_profiles(owner_user_id: str) -> list[FamilyProfileResponse]:
    """List all family profiles owned by the authenticated user."""
    collection = get_collection("family_profiles")
    cursor = collection.find({"owner_user_id": owner_user_id}).sort(
        "created_at",
        ASCENDING,
    )
    docs = await cursor.to_list(length=None)
    return [_serialize_family_profile(doc) for doc in docs]


async def get_family_profile(
    owner_user_id: str,
    profile_id: str,
) -> FamilyProfileResponse:
    """Retrieve a single family profile owned by the authenticated user."""
    object_id = _parse_object_id(profile_id, label="profile_id")
    collection = get_collection("family_profiles")
    doc = await collection.find_one(
        {"_id": object_id, "owner_user_id": owner_user_id},
    )
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Family profile not found.",
        )
    return _serialize_family_profile(doc)


async def update_family_profile(
    owner_user_id: str,
    profile_id: str,
    payload: FamilyProfileUpdateRequest,
) -> FamilyProfileResponse:
    """Update a family profile only if owned by the authenticated user."""
    object_id = _parse_object_id(profile_id, label="profile_id")
    updates = payload.model_dump(exclude_unset=True)

    if "date_of_birth" in updates and updates["date_of_birth"] is not None:
        updates["date_of_birth"] = updates["date_of_birth"].isoformat()

    updates["updated_at"] = datetime.now(UTC)

    collection = get_collection("family_profiles")
    updated_doc = await collection.find_one_and_update(
        {"_id": object_id, "owner_user_id": owner_user_id},
        {"$set": updates},
        return_document=ReturnDocument.AFTER,
    )
    if updated_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Family profile not found.",
        )
    return _serialize_family_profile(updated_doc)


async def delete_family_profile(
    owner_user_id: str,
    profile_id: str,
) -> None:
    """Delete a family profile only if owned by the authenticated user."""
    object_id = _parse_object_id(profile_id, label="profile_id")
    collection = get_collection("family_profiles")
    result = await collection.delete_one(
        {"_id": object_id, "owner_user_id": owner_user_id},
    )
    if result.deleted_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Family profile not found.",
        )


def _json_safe(doc: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in doc.items():
        if k in {"hashed_password", "storage_filename", "storage_reference", "keys"}:
            continue
        if isinstance(v, ObjectId):
            out[k] = str(v)
        elif isinstance(v, (datetime, date)):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out


async def export_user_data(user_id: str) -> dict[str, Any]:
    """Export all MongoDB records owned by the authenticated user (excludes secrets/hashes)."""
    profile_doc = await get_collection("users").find_one(
        {"supabase_user_id": user_id},
        {"hashed_password": 0},
    )
    export: dict[str, Any] = {
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "user_profile": _json_safe(profile_doc) if profile_doc else None,
    }
    for col_name in (
        "family_profiles",
        "medicines",
        "prescriptions",
        "reminders",
        "notifications",
        "medication_logs",
        "appointments",
        "chat_history",
        "assistant_feedback",
        "medicine_labels",
    ):
        docs = await get_collection(col_name).find({"owner_user_id": user_id}).to_list(length=None)
        export[col_name] = [_json_safe(d) for d in docs]
    return export


async def delete_user_account(user_id: str) -> dict[str, Any]:
    """Delete all MongoDB records and stored files owned by the authenticated user.

    Note: The Supabase Auth login identity must also be deleted via Supabase Admin
    or user dashboard if the user wishes to remove login credentials permanently.
    """
    from app.services.storage_service import delete_private_document

    # Delete stored prescription & label files first
    rx_docs = await get_collection("prescriptions").find(
        {"owner_user_id": user_id},
        {"storage_backend": 1, "storage_reference": 1, "storage_filename": 1},
    ).to_list(length=None)
    for rx in rx_docs:
        ref = rx.get("storage_reference") or rx.get("storage_filename")
        if ref:
            await delete_private_document(rx.get("storage_backend"), ref)

    label_docs = await get_collection("medicine_labels").find(
        {"owner_user_id": user_id},
        {"storage_backend": 1, "storage_reference": 1},
    ).to_list(length=None)
    for lbl in label_docs:
        ref = lbl.get("storage_reference")
        if ref:
            await delete_private_document(lbl.get("storage_backend"), ref)

    deleted_counts: dict[str, int] = {}
    for col_name in (
        "family_profiles",
        "medicines",
        "prescriptions",
        "reminders",
        "notifications",
        "medication_logs",
        "appointments",
        "chat_history",
        "assistant_feedback",
        "push_subscriptions",
        "medicine_labels",
        "audit_logs",
    ):
        res = await get_collection(col_name).delete_many({"owner_user_id": user_id})
        deleted_counts[col_name] = res.deleted_count

    user_res = await get_collection("users").delete_one({"supabase_user_id": user_id})
    deleted_counts["users"] = user_res.deleted_count
    return {"deleted": True, "counts": deleted_counts}
