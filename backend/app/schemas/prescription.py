"""Pydantic schemas for Prescription Intelligence (OCR, review, and confirmation).

Medical safety note:
OCR extraction is not medically authoritative. All extracted information is
unverified until reviewed and confirmed by the user. Users must verify
prescription details with a qualified doctor or pharmacist.
"""

from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.reminder import RecurrenceType, ReminderResponse, _validate_time_str, _validate_timezone


class PrescriptionStatus(StrEnum):
    """Lifecycle status of a prescription document and its extraction."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    PROCESSED = "processed"
    NEEDS_REVIEW = "needs_review"
    CONFIRMED = "confirmed"
    FAILED = "failed"


class VerificationStatus(StrEnum):
    """User verification status distinguishing OCR output from reviewed data."""

    UNVERIFIED = "unverified"
    NEEDS_REVIEW = "needs_review"
    REVIEWED = "reviewed"
    CONFIRMED = "confirmed"


class FieldReviewStatus(StrEnum):
    """Per-field review status."""

    EXTRACTED = "extracted"
    NEEDS_REVIEW = "needs_review"
    USER_CONFIRMED = "user_confirmed"


class ExtractedField(BaseModel):
    """Single extracted field preserving value, supporting OCR text, and confidence."""

    value: str | None = None
    source_text: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    review_status: FieldReviewStatus = FieldReviewStatus.NEEDS_REVIEW


class ExtractedMedicineItem(BaseModel):
    """Structured extraction for a single medicine entry on a prescription."""

    medicine_name: ExtractedField = Field(default_factory=ExtractedField)
    generic_name: ExtractedField = Field(default_factory=ExtractedField)
    medicine_form: ExtractedField = Field(default_factory=ExtractedField)
    strength: ExtractedField = Field(default_factory=ExtractedField)
    dose_per_administration: ExtractedField = Field(default_factory=ExtractedField)
    dosage_instructions: ExtractedField = Field(default_factory=ExtractedField)
    food_instructions: ExtractedField = Field(default_factory=ExtractedField)
    additional_instructions: ExtractedField = Field(default_factory=ExtractedField)
    frequency_pattern: ExtractedField = Field(default_factory=ExtractedField)
    frequency: ExtractedField = Field(default_factory=ExtractedField)
    morning_dose: ExtractedField = Field(default_factory=ExtractedField)
    afternoon_dose: ExtractedField = Field(default_factory=ExtractedField)
    evening_dose: ExtractedField = Field(default_factory=ExtractedField)
    bedtime_dose: ExtractedField = Field(default_factory=ExtractedField)
    duration: ExtractedField = Field(default_factory=ExtractedField)
    duration_value: ExtractedField = Field(default_factory=ExtractedField)
    duration_unit: ExtractedField = Field(default_factory=ExtractedField)
    start_date: ExtractedField = Field(default_factory=ExtractedField)
    end_date: ExtractedField = Field(default_factory=ExtractedField)
    route_of_administration: ExtractedField = Field(default_factory=ExtractedField)
    raw_prescription_text: str | None = None
    needs_review: bool = True
    conflict_fields: list[str] = Field(default_factory=list)


class OCRPageResult(BaseModel):
    """OCR/text extraction result for a single document page."""

    page_number: int = Field(..., ge=1)
    text: str = ""
    method: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    note: str | None = None
    diagnostics: list[dict[str, Any]] = Field(default_factory=list)


class PrescriptionExtraction(BaseModel):
    """Structured extraction payload derived from OCR text."""

    prescription_date: ExtractedField = Field(default_factory=ExtractedField)
    prescribing_doctor: ExtractedField = Field(default_factory=ExtractedField)
    general_instructions: ExtractedField = Field(default_factory=ExtractedField)
    follow_up_instructions: ExtractedField = Field(default_factory=ExtractedField)
    medicines: list[ExtractedMedicineItem] = Field(default_factory=list)
    requires_manual_review: bool = True
    warnings: list[str] = Field(default_factory=list)
    structuring_method: str | None = None
    structuring_model: str | None = None
    structuring_status: str | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)


class ReviewedMedicineInput(BaseModel):
    """User-reviewed medicine details saved during prescription review."""

    model_config = ConfigDict(extra="forbid")

    item_id: str | None = Field(default=None, max_length=64)
    name: str = Field(..., min_length=1, max_length=150)
    generic_name: str | None = Field(default=None, max_length=150)
    medicine_form: str | None = Field(default=None, max_length=80)
    strength: str | None = Field(default=None, max_length=100)
    dose_per_administration: str | None = Field(default=None, max_length=120)
    dosage_instructions: str | None = Field(default=None, max_length=500)
    food_instructions: str | None = Field(default=None, max_length=200)
    additional_instructions: str | None = Field(default=None, max_length=300)
    frequency_pattern: str | None = Field(default=None, max_length=40)
    frequency: str | None = Field(default=None, max_length=200)
    morning_dose: str | None = Field(default=None, max_length=40)
    afternoon_dose: str | None = Field(default=None, max_length=40)
    evening_dose: str | None = Field(default=None, max_length=40)
    bedtime_dose: str | None = Field(default=None, max_length=40)
    duration: str | None = Field(default=None, max_length=200)
    start_date: date | None = None
    end_date: date | None = None
    route_of_administration: str | None = Field(default=None, max_length=100)
    notes: str | None = Field(default=None, max_length=1000)


class PrescriptionReviewRequest(BaseModel):
    """User corrections and confirmations for extracted prescription information."""

    model_config = ConfigDict(extra="forbid")

    prescription_date: date | None = None
    prescribing_doctor: str | None = Field(default=None, max_length=150)
    medicines: list[ReviewedMedicineInput] = Field(..., min_length=1)
    notes: str | None = Field(default=None, max_length=1000)


class ReviewedPrescriptionData(BaseModel):
    """Stored user-confirmed values kept separate from original OCR extraction."""

    prescription_date: date | None = None
    prescribing_doctor: str | None = None
    medicines: list[ReviewedMedicineInput] = Field(default_factory=list)
    notes: str | None = None
    reviewed_at: datetime


class PrescriptionConfirmRequest(BaseModel):
    """Explicit user confirmation request."""

    model_config = ConfigDict(extra="forbid")

    add_to_medicines: bool = False
    acknowledged_safety_disclaimer: bool = False
    auto_create_reminders: bool = True
    timezone: str | None = None
    start_date: date | None = None

    @field_validator("timezone")
    @classmethod
    def check_opt_tz(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return _validate_timezone(value)


class PrescriptionResponse(BaseModel):
    """Public representation of a prescription record (never exposes server paths)."""

    id: str
    owner_user_id: str
    family_profile_id: str | None = None
    original_filename: str
    mime_type: str
    file_size_bytes: int
    page_count: int = 0
    uploaded_at: datetime
    ocr_text: str = ""
    ocr_pages: list[OCRPageResult] = Field(default_factory=list)
    original_extraction: PrescriptionExtraction = Field(
        default_factory=PrescriptionExtraction
    )
    local_ocr_extraction: PrescriptionExtraction | None = None
    reviewed_extraction: ReviewedPrescriptionData | None = None
    prescription_date: date | None = None
    processing_status: PrescriptionStatus
    processing_stage: str | None = None
    verification_status: VerificationStatus
    error_message: str | None = None
    created_medicine_ids: list[str] = Field(default_factory=list)
    created_reminder_ids: list[str] = Field(default_factory=list)
    skipped_reminder_medicines: list[dict[str, Any]] = Field(default_factory=list)
    safety_note: str = (
        "OCR output is unverified and not medically authoritative. "
        "Please confirm all prescription details with your doctor or pharmacist."
    )
    created_at: datetime
    updated_at: datetime


class ProposedReminderSlot(BaseModel):
    """Suggested daily dose slot derived from confirmed prescription frequency."""

    slot_index: int
    slot_label: str
    suggested_time: str | None = None


class MedicineReminderProposal(BaseModel):
    """Proposed schedule structure for a confirmed prescription medicine."""

    medicine_id: str
    medicine_name: str
    strength: str | None = None
    frequency: str | None = None
    duration: str | None = None
    food_instructions: str | None = None
    dosage_instructions: str | None = None
    frequency_understood: bool
    proposed_slot_count: int = 0
    proposed_slots: list[ProposedReminderSlot] = Field(default_factory=list)
    start_date: date | None = None
    start_date_source: str = "needs_user_selection"
    proposed_end_date: date | None = None
    duration_days: int | None = None
    duration_missing: bool = True
    already_has_reminders: bool = False
    existing_reminder_ids: list[str] = Field(default_factory=list)
    existing_times: list[str] = Field(default_factory=list)
    notes: str | None = None


class PrescriptionReminderProposalsResponse(BaseModel):
    """Proposed reminder schedules strictly for confirmed prescription medicines."""

    prescription_id: str
    original_filename: str
    prescription_date: date | None = None
    verification_status: VerificationStatus
    proposals: list[MedicineReminderProposal] = Field(default_factory=list)
    safety_note: str = (
        "Proposed slots translate confirmed prescription frequency only. "
        "You must select or confirm every exact reminder clock time before creation."
    )


class ConfirmedMedicineReminderItem(BaseModel):
    """User-confirmed reminder times and dates for one confirmed prescription medicine."""

    model_config = ConfigDict(extra="forbid")

    medicine_id: str
    title: str | None = Field(default=None, max_length=150)
    schedule_times: list[str] = Field(..., min_length=1, max_length=6)
    start_date: date
    end_date: date | None = None
    food_instructions: str | None = Field(default=None, max_length=200)
    recurrence_type: RecurrenceType = RecurrenceType.DAILY
    replace_existing: bool = False

    @field_validator("schedule_times")
    @classmethod
    def validate_times(cls, values: list[str]) -> list[str]:
        cleaned = [_validate_time_str(v) for v in values]
        # Preserve order while deduplicating identical user times
        return list(dict.fromkeys(cleaned))


class PrescriptionCreateRemindersRequest(BaseModel):
    """Explicit user approval payload to create reminders from a confirmed prescription."""

    model_config = ConfigDict(extra="forbid")

    timezone: str = "UTC"
    items: list[ConfirmedMedicineReminderItem] = Field(..., min_length=1)

    @field_validator("timezone")
    @classmethod
    def check_tz(cls, value: str) -> str:
        return _validate_timezone(value)


class PrescriptionCreateRemindersResponse(BaseModel):
    """Outcome of user-confirmed prescription reminder creation."""

    prescription_id: str
    created_reminders: list[ReminderResponse] = Field(default_factory=list)
    skipped_duplicates: int = 0
    replaced_count: int = 0
