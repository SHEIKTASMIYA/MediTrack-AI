"""User identity synchronization for Supabase Auth using async PyMongo.

MongoDB Atlas remains the primary application database. Users are uniquely
identified by their verified Supabase Auth UUID (`supabase_user_id` = JWT `sub`).
No passwords are stored or verified by this backend.
"""

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException, status
from pymongo.errors import DuplicateKeyError

from app.database import get_collection
from app.schemas.profile import DEFAULT_REMINDER_TIMES
from app.schemas.user import UserResponse

logger = logging.getLogger(__name__)


def _serialize_user(document: dict[str, Any]) -> UserResponse:
    """Convert a MongoDB user document into a safe public response schema."""
    user_id = document.get("supabase_user_id") or str(document["_id"])
    return UserResponse(
        id=str(user_id),
        full_name=document.get("full_name") or "User",
        email=document["email"],
        created_at=document["created_at"],
    )


def _extract_display_name(claims: dict[str, Any], email: str) -> str:
    """Derive a clean initial display name from verified Supabase JWT claims."""
    user_meta = claims.get("user_metadata")
    if isinstance(user_meta, dict):
        full_name = user_meta.get("full_name")
        if isinstance(full_name, str) and len(full_name.strip()) >= 2:
            return full_name.strip()[:100]
    local_part = email.split("@", 1)[0].strip()
    if len(local_part) >= 2:
        return local_part[:100]
    return "MediTrack User"


async def upsert_supabase_user(claims: dict[str, Any]) -> UserResponse:
    """Return the MongoDB user profile for a verified Supabase JWT, creating it if absent.

    - Always identifies users by the verified JWT `sub` claim (Supabase UUID).
    - Never trusts user IDs from request bodies or query parameters.
    - Preserves existing MongoDB records by linking legacy email-only user docs
      that do not yet carry a `supabase_user_id`.
    """
    supabase_user_id = claims["sub"]
    raw_email = claims.get("email")
    normalized_email = (
        str(raw_email).strip().lower()
        if isinstance(raw_email, str) and raw_email.strip()
        else None
    )

    users = get_collection("users")

    # Fast path: existing Supabase-linked MongoDB user record
    existing = await users.find_one(
        {"supabase_user_id": supabase_user_id},
        {"hashed_password": 0},
    )
    if existing is not None:
        return _serialize_user(existing)

    if not normalized_email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated token does not include an email claim.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    now = datetime.now(UTC)

    # Preserve existing legacy user profile if email matches an unlinked record
    legacy_doc = await users.find_one(
        {
            "email": normalized_email,
            "supabase_user_id": {"$exists": False},
        },
        {"hashed_password": 0},
    )
    if legacy_doc is not None:
        linked = await users.find_one_and_update(
            {
                "_id": legacy_doc["_id"],
                "supabase_user_id": {"$exists": False},
            },
            {
                "$set": {
                    "supabase_user_id": supabase_user_id,
                    "updated_at": now,
                }
            },
            projection={"hashed_password": 0},
        )
        if linked is not None:
            linked["supabase_user_id"] = supabase_user_id
            logger.info("Linked existing MongoDB user record to Supabase Auth UUID.")
            return _serialize_user(linked)

    user_doc: dict[str, Any] = {
        "supabase_user_id": supabase_user_id,
        "full_name": _extract_display_name(claims, normalized_email),
        "email": normalized_email,
        "phone_number": None,
        "preferred_timezone": "Asia/Kolkata",
        "reminder_times": dict(DEFAULT_REMINDER_TIMES),
        "created_at": now,
        "updated_at": now,
    }

    try:
        result = await users.insert_one(user_doc)
        user_doc["_id"] = result.inserted_id
        return _serialize_user(user_doc)
    except DuplicateKeyError:
        # Handle concurrent first-request creation cleanly or email conflict
        doc = await users.find_one(
            {"supabase_user_id": supabase_user_id},
            {"hashed_password": 0},
        )
        if doc is not None:
            return _serialize_user(doc)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email is already linked to a different identity.",
        )


async def get_user_by_supabase_id(supabase_user_id: str) -> UserResponse:
    """Fetch a public user profile by its Supabase Auth UUID."""
    users = get_collection("users")
    user_doc = await users.find_one(
        {"supabase_user_id": supabase_user_id},
        {"hashed_password": 0},
    )
    if user_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User profile not found.",
        )
    return _serialize_user(user_doc)
