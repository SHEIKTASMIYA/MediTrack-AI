"""Separate Medicine Label / Packaging Recognition service.

Distinct from Prescription OCR: extracts visible packaging fields
(medicine name, strength, manufacturer, expiry date, batch number, storage)
using local CPU TrOCR (printed model prioritized) and deterministic field
parsers. Every extracted field is flagged `needs_review=True` for user
verification — never silently guessed or auto-saved as a verified medicine.
"""

import asyncio
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException, UploadFile, status
from pymongo import DESCENDING

from app.database import get_collection
from app.services.ocr_service import _STRENGTH_RE, extract_text_from_document
from app.services.storage_service import delete_private_document, store_private_document
from app.utils.file_validation import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    _detect_magic_mime,
    _validate_actual_content,
    resolve_stored_file,
    sanitize_display_filename,
)

logger = logging.getLogger(__name__)

_BATCH_RE = re.compile(
    r"\b(?:batch(?:\s*no\.?|\s*number)?|b\.?\s*no\.?|lot(?:\s*no\.?)?)\s*[:\-]?\s*([A-Za-z0-9][A-Za-z0-9\-/]{2,20})",
    re.IGNORECASE,
)
_EXPIRY_RE = re.compile(
    r"\b(?:exp(?:iry|\.?)(?:\s*date)?|use\s*before|best\s*before)\s*[:\-]?\s*([A-Za-z0-9./\- ]{4,18})",
    re.IGNORECASE,
)
_MFG_BY_RE = re.compile(
    r"\b(?:mfd\.?\s*by|manufactured\s*by|marketed\s*by|mfg\.?\s*by)\s*[:\-]?\s*([A-Za-z0-9&.,' \-]{3,60})",
    re.IGNORECASE,
)
_STORAGE_RE = re.compile(
    r"((?:store|keep)\b[^.\n]{4,100})",
    re.IGNORECASE,
)


def parse_medicine_label_text(raw_text: str) -> dict[str, Any]:
    """Deterministically extract packaging label fields without guessing missing values."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    strength_match = _STRENGTH_RE.search(raw_text)
    batch_match = _BATCH_RE.search(raw_text)
    exp_match = _EXPIRY_RE.search(raw_text)
    mfg_match = _MFG_BY_RE.search(raw_text)
    storage_match = _STORAGE_RE.search(raw_text)

    candidate_name: str | None = None
    for ln in lines:
        low = ln.lower()
        if re.match(r"^[-=*\s]*page\s+\d+[-=*\s]*$", low):
            continue
        if any(tok in low for tok in ("batch", "lot", "exp", "mfd", "mfg", "store", "keep out", "warning", "mrp", "rs.")):
            continue
        if sum(1 for c in ln if c.isalpha()) >= 3:
            candidate_name = ln[:100]
            break

    return {
        "medicine_name": candidate_name,
        "strength": strength_match.group(1).strip() if strength_match else None,
        "manufacturer": mfg_match.group(1).strip(" .,") if mfg_match else None,
        "expiry_date_text": exp_match.group(1).strip(" .,") if exp_match else None,
        "batch_number": batch_match.group(1).strip(" .,") if batch_match else None,
        "storage_instructions": storage_match.group(1).strip(" .,") if storage_match else None,
        "needs_review": True,
        "extraction_note": (
            "Extracted from packaging image using local TrOCR. Verify every field "
            "against the physical medicine pack before saving."
        ),
    }


async def scan_medicine_label(owner_user_id: str, upload: UploadFile) -> dict[str, Any]:
    """Validate, store, run local OCR on a medicine packaging image, and persist scan draft."""
    display_name = sanitize_display_filename(upload.filename)
    ext = Path(display_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS or ext == ".pdf":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Medicine label recognition accepts JPG, JPEG, or PNG images.",
        )

    declared_mime = (upload.content_type or "").split(";")[0].strip().lower()
    if declared_mime and declared_mime not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported image MIME type. Use JPG, JPEG, or PNG.",
        )

    content = await upload.read(10 * 1024 * 1024 + 1)
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image is empty.")
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="Image exceeds 10 MB limit.")

    detected_mime = _detect_magic_mime(content)
    if detected_mime != ALLOWED_EXTENSIONS[ext]:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="File content does not match declared image type.",
        )
    _validate_actual_content(content, detected_mime)

    storage_name = f"label_{uuid4().hex}{ext}"
    backend_kind, storage_ref = await store_private_document(
        owner_user_id,
        storage_name,
        content,
        detected_mime,
        folder="labels",
    )

    tmp_path = resolve_stored_file(f"_tmp_{storage_name}")
    try:
        tmp_path.write_bytes(content)
        pages, combined_text, error_msg = await asyncio.to_thread(
            extract_text_from_document,
            tmp_path,
            detected_mime,
            None,
        )

        extracted = parse_medicine_label_text(combined_text or "")
        now = datetime.now(UTC)
        doc = {
            "owner_user_id": owner_user_id,
            "original_filename": display_name,
            "mime_type": detected_mime,
            "storage_backend": backend_kind,
            "storage_reference": storage_ref,
            "ocr_text": combined_text or "",
            "ocr_methods": [p.method for p in pages],
            "extracted_fields": extracted,
            "error_message": error_msg,
            "verified": False,
            "created_at": now,
        }
        res = await get_collection("medicine_labels").insert_one(doc)
    except Exception:
        try:
            await delete_private_document(backend_kind, storage_ref)
        except Exception as cleanup_exc:
            logger.warning("Label scan rollback cleanup failed (%s).", type(cleanup_exc).__name__)
        raise
    finally:
        tmp_path.unlink(missing_ok=True)
    return {
        "id": str(res.inserted_id),
        "original_filename": display_name,
        "ocr_text": doc["ocr_text"],
        "ocr_methods": doc["ocr_methods"],
        "extracted_fields": extracted,
        "error_message": error_msg,
        "verified": False,
        "created_at": now,
    }


async def list_label_scans(owner_user_id: str) -> list[dict[str, Any]]:
    docs = await get_collection("medicine_labels").find(
        {"owner_user_id": owner_user_id}
    ).sort("created_at", DESCENDING).to_list(length=50)
    return [
        {
            "id": str(d["_id"]),
            "original_filename": d["original_filename"],
            "ocr_text": d.get("ocr_text", ""),
            "ocr_methods": d.get("ocr_methods", []),
            "extracted_fields": d.get("extracted_fields", {}),
            "error_message": d.get("error_message"),
            "verified": bool(d.get("verified", False)),
            "created_at": d["created_at"],
        }
        for d in docs
    ]


async def delete_label_scan(owner_user_id: str, label_id: str) -> None:
    try:
        oid = ObjectId(label_id)
    except InvalidId as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid label_id format.") from exc
    doc = await get_collection("medicine_labels").find_one_and_delete(
        {"_id": oid, "owner_user_id": owner_user_id}
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Label scan not found.")
    await delete_private_document(doc.get("storage_backend"), doc.get("storage_reference", ""))
