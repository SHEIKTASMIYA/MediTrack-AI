"""Pydantic schemas for personal user profile and family profile APIs."""

import re
from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

_PHONE_PATTERN = re.compile(r"^\+?[0-9\s\-()]{7,20}$")
_HHMM_PATTERN = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")

DEFAULT_REMINDER_TIMES: dict[str, str] = {
    "morning": "08:00",
    "afternoon": "13:00",
    "evening": "20:00",
    "bedtime": "22:00",
}


class ReminderSlotTimes(BaseModel):
    """User-configurable clock times for time-of-day medication slots."""

    model_config = ConfigDict(extra="forbid")

    morning: str = "08:00"
    afternoon: str = "13:00"
    evening: str = "20:00"
    bedtime: str = "22:00"

    @field_validator("morning", "afternoon", "evening", "bedtime")
    @classmethod
    def validate_hhmm(cls, value: str) -> str:
        cleaned = value.strip()
        if not _HHMM_PATTERN.match(cleaned):
            raise ValueError("Reminder slot time must use 24-hour HH:MM format.")
        return cleaned


def _validate_optional_phone(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if not _PHONE_PATTERN.match(cleaned):
        raise ValueError("Invalid phone number format.")
    digits_count = sum(char.isdigit() for char in cleaned)
    if digits_count < 7 or digits_count > 15:
        raise ValueError("Phone number must contain between 7 and 15 digits.")
    return cleaned


def _validate_optional_name(value: str | None, field_label: str) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if len(cleaned) < 2:
        raise ValueError(f"{field_label} must contain at least 2 characters.")
    return cleaned


SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
}


class UserProfileResponse(BaseModel):
    """Public personal profile for the authenticated user."""

    id: str
    full_name: str
    email: EmailStr
    phone_number: str | None = None
    preferred_timezone: str = "Asia/Kolkata"
    preferred_language: str = "en"
    auto_decrement_stock: bool = False
    allergies: str | None = None
    health_conditions: str | None = None
    reminder_times: ReminderSlotTimes = Field(default_factory=ReminderSlotTimes)
    created_at: datetime


class UserProfileUpdateRequest(BaseModel):
    """Fields the authenticated user is allowed to update on their profile."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = Field(default=None, min_length=2, max_length=100)
    phone_number: str | None = Field(default=None, max_length=25)
    preferred_timezone: str | None = Field(default=None, max_length=80)
    preferred_language: str | None = Field(default=None, max_length=10)
    auto_decrement_stock: bool | None = None
    allergies: str | None = Field(default=None, max_length=500)
    health_conditions: str | None = Field(default=None, max_length=500)
    reminder_times: ReminderSlotTimes | None = None

    @field_validator("preferred_language")
    @classmethod
    def validate_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        code = value.strip().lower()
        if code not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language code '{code}'.")
        return code

    @field_validator("full_name")
    @classmethod
    def normalize_full_name(cls, value: str | None) -> str | None:
        return _validate_optional_name(value, "Full name")

    @field_validator("phone_number")
    @classmethod
    def normalize_phone_number(cls, value: str | None) -> str | None:
        return _validate_optional_phone(value)


class FamilyProfileCreateRequest(BaseModel):
    """Input payload for creating a family member profile."""

    model_config = ConfigDict(extra="forbid")

    full_name: str = Field(..., min_length=2, max_length=100)
    relationship: str = Field(..., min_length=2, max_length=50)
    date_of_birth: date | None = None
    gender: str | None = Field(default=None, max_length=30)
    phone_number: str | None = Field(default=None, max_length=25)

    @field_validator("full_name")
    @classmethod
    def normalize_full_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Full name must contain at least 2 characters.")
        return cleaned

    @field_validator("relationship")
    @classmethod
    def normalize_relationship(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Relationship must contain at least 2 characters.")
        return cleaned

    @field_validator("date_of_birth")
    @classmethod
    def validate_date_of_birth(cls, value: date | None) -> date | None:
        if value is not None and value > date.today():
            raise ValueError("Date of birth cannot be in the future.")
        return value

    @field_validator("gender")
    @classmethod
    def normalize_gender(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("phone_number")
    @classmethod
    def normalize_phone_number(cls, value: str | None) -> str | None:
        return _validate_optional_phone(value)


class FamilyProfileUpdateRequest(BaseModel):
    """Input payload for updating an existing family member profile."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = Field(default=None, min_length=2, max_length=100)
    relationship: str | None = Field(default=None, min_length=2, max_length=50)
    date_of_birth: date | None = None
    gender: str | None = Field(default=None, max_length=30)
    phone_number: str | None = Field(default=None, max_length=25)

    @field_validator("full_name")
    @classmethod
    def normalize_full_name(cls, value: str | None) -> str | None:
        return _validate_optional_name(value, "Full name")

    @field_validator("relationship")
    @classmethod
    def normalize_relationship(cls, value: str | None) -> str | None:
        return _validate_optional_name(value, "Relationship")

    @field_validator("date_of_birth")
    @classmethod
    def validate_date_of_birth(cls, value: date | None) -> date | None:
        if value is not None and value > date.today():
            raise ValueError("Date of birth cannot be in the future.")
        return value

    @field_validator("gender")
    @classmethod
    def normalize_gender(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("phone_number")
    @classmethod
    def normalize_phone_number(cls, value: str | None) -> str | None:
        return _validate_optional_phone(value)


class FamilyProfileResponse(BaseModel):
    """Public representation of a family member profile."""

    id: str
    owner_user_id: str
    full_name: str
    relationship: str
    date_of_birth: date | None = None
    gender: str | None = None
    phone_number: str | None = None
    created_at: datetime
    updated_at: datetime
