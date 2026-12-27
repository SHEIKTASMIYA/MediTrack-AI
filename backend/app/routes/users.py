"""Personal user profile, export, and account deletion API routes (Supabase JWT protected)."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.routes.auth import get_current_user
from app.schemas.profile import UserProfileResponse, UserProfileUpdateRequest
from app.schemas.user import UserResponse
from app.services.audit_service import record_audit_event
from app.services.profile_service import (
    delete_user_account,
    export_user_data,
    get_user_profile,
    update_user_profile,
)

router = APIRouter(prefix="/users", tags=["User Profile"])


@router.get(
    "/profile",
    response_model=UserProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve the authenticated user's profile",
)
async def read_user_profile(
    current_user: UserResponse = Depends(get_current_user),
) -> UserProfileResponse:
    """Return the authenticated user's profile details."""
    return await get_user_profile(current_user.id)


@router.put(
    "/profile",
    response_model=UserProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Update the authenticated user's profile",
)
async def modify_user_profile(
    payload: UserProfileUpdateRequest,
    current_user: UserResponse = Depends(get_current_user),
) -> UserProfileResponse:
    """Update profile, preferences, language, timezone, and reminder slot times."""
    result = await update_user_profile(current_user.id, payload)
    await record_audit_event(current_user.id, "profile_updated", "user_profile", current_user.id)
    return result


@router.get(
    "/export",
    status_code=status.HTTP_200_OK,
    summary="Export all personal data stored in MediTrack AI",
)
async def export_account_data(
    current_user: UserResponse = Depends(get_current_user),
) -> dict[str, Any]:
    """Download a JSON export of all records owned by the authenticated user."""
    await record_audit_event(current_user.id, "data_exported", "user_account", current_user.id)
    return await export_user_data(current_user.id)


@router.delete(
    "/account",
    status_code=status.HTTP_200_OK,
    summary="Delete all application data and stored documents for the authenticated user",
)
async def delete_account(
    confirm: str = Query(..., description="Must equal DELETE to confirm permanent account data removal"),
    current_user: UserResponse = Depends(get_current_user),
) -> dict[str, Any]:
    """Cascade-delete all MongoDB records and private files owned by this user."""
    if confirm.strip() != "DELETE":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Confirmation parameter must equal DELETE.",
        )
    return await delete_user_account(current_user.id)
