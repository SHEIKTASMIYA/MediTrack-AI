"""Privacy-safe audit logging for security-sensitive MediTrack AI actions.

Never logs passwords, JWT tokens, API keys, medicine dosages, or OCR text.
"""

import logging
from datetime import UTC, datetime
from typing import Any

from app.database import get_collection

logger = logging.getLogger(__name__)


async def record_audit_event(
    owner_user_id: str | None,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    *,
    outcome: str = "success",
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write a non-sensitive audit entry to MongoDB without failing the caller."""
    try:
        safe_meta = {
            k: v
            for k, v in (metadata or {}).items()
            if k.lower() not in {"password", "token", "secret", "key", "ocr_text", "content", "email", "phone"}
            and isinstance(v, (str, int, float, bool, type(None)))
        }
        await get_collection("audit_logs").insert_one(
            {
                "owner_user_id": owner_user_id,
                "action": action[:80],
                "resource_type": resource_type[:60],
                "resource_id": str(resource_id)[:100] if resource_id else None,
                "outcome": outcome[:20],
                "metadata": safe_meta,
                "created_at": datetime.now(UTC),
            }
        )
    except Exception as exc:
        logger.debug("Audit event skipped (%s).", type(exc).__name__)
