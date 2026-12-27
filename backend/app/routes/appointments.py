"""Doctor appointment reminder API routes (Supabase JWT protected)."""

from datetime import date, datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.routes.auth import get_current_user
from app.schemas.reminder import _validate_time_str, _validate_timezone
from app.schemas.user import UserResponse
from app.services.appointment_service import (
    create_appointment,
    delete_appointment,
    list_appointments,
    update_appointment,
)

router = APIRouter(prefix="/appointments", tags=["Appointments"])

AppointmentStatus = Literal["scheduled", "completed", "cancelled"]


class AppointmentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doctor_name: str = Field(..., min_length=2, max_length=120)
    specialty: str | None = Field(default=None, max_length=100)
    family_profile_id: str | None = None
    appointment_date: date
    appointment_time: str
    timezone: str = "Asia/Kolkata"
    location: str | None = Field(default=None, max_length=200)
    notes: str | None = Field(default=None, max_length=800)
    reminder_minutes_before: int = Field(default=60, ge=5, le=10080)

    @field_validator("appointment_time")
    @classmethod
    def check_time(cls, v: str) -> str:
        return _validate_time_str(v)

    @field_validator("timezone")
    @classmethod
    def check_tz(cls, v: str) -> str:
        return _validate_timezone(v)


class AppointmentUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doctor_name: str | None = Field(default=None, min_length=2, max_length=120)
    specialty: str | None = Field(default=None, max_length=100)
    family_profile_id: str | None = None
    appointment_date: date | None = None
    appointment_time: str | None = None
    timezone: str | None = None
    location: str | None = Field(default=None, max_length=200)
    notes: str | None = Field(default=None, max_length=800)
    reminder_minutes_before: int | None = Field(default=None, ge=5, le=10080)
    status: AppointmentStatus | None = None

    @field_validator("appointment_time")
    @classmethod
    def check_opt_time(cls, v: str | None) -> str | None:
        return _validate_time_str(v) if v is not None else None

    @field_validator("timezone")
    @classmethod
    def check_opt_tz(cls, v: str | None) -> str | None:
        return _validate_timezone(v) if v is not None else None


class AppointmentResponse(BaseModel):
    id: str
    owner_user_id: str
    family_profile_id: str | None = None
    doctor_name: str
    specialty: str | None = None
    appointment_date: str
    appointment_time: str
    timezone: str
    appointment_datetime_utc: datetime
    location: str | None = None
    notes: str | None = None
    reminder_minutes_before: int
    status: str
    created_at: datetime
    updated_at: datetime


@router.post("", response_model=AppointmentResponse, status_code=status.HTTP_201_CREATED)
async def add_appointment(
    payload: AppointmentCreateRequest,
    current_user: UserResponse = Depends(get_current_user),
) -> AppointmentResponse:
    return AppointmentResponse(**(await create_appointment(current_user.id, payload.model_dump())))


@router.get("", response_model=list[AppointmentResponse], status_code=status.HTTP_200_OK)
async def get_appointments(
    family_profile_id: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    current_user: UserResponse = Depends(get_current_user),
) -> list[AppointmentResponse]:
    rows = await list_appointments(current_user.id, family_profile_id=family_profile_id, status_filter=status_filter)
    return [AppointmentResponse(**r) for r in rows]


@router.put("/{appointment_id}", response_model=AppointmentResponse, status_code=status.HTTP_200_OK)
async def modify_appointment(
    appointment_id: str,
    payload: AppointmentUpdateRequest,
    current_user: UserResponse = Depends(get_current_user),
) -> AppointmentResponse:
    updated = await update_appointment(
        current_user.id,
        appointment_id,
        payload.model_dump(exclude_unset=True),
    )
    return AppointmentResponse(**updated)


@router.delete("/{appointment_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_appointment(
    appointment_id: str,
    current_user: UserResponse = Depends(get_current_user),
) -> Response:
    await delete_appointment(current_user.id, appointment_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
