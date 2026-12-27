"""Web Push notification subscription management and optional VAPID delivery.

Clearly distinguishes persisted in-app notifications from browser/mobile Web Push:
- Subscriptions are persisted per user in MongoDB (`push_subscriptions`).
- Delivery uses `pywebpush` ONLY when VAPID_PUBLIC_KEY and VAPID_PRIVATE_KEY are
  configured in backend environment variables.
- When VAPID keys or `pywebpush` are absent, dispatch returns
  `delivery_status='skipped_unconfigured'` and never claims push succeeded.
"""

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException, status
from pymongo import ReturnDocument

from app.config import settings
from app.database import get_collection

logger = logging.getLogger(__name__)


def get_push_config_status() -> dict[str, Any]:
    """Return non-sensitive Web Push configuration state for clients."""
    try:
        import pywebpush  # noqa: F401
        library_installed = True
    except ImportError:
        library_installed = False

    configured = settings.is_web_push_configured and library_installed
    return {
        "web_push_available": configured,
        "vapid_public_key": settings.VAPID_PUBLIC_KEY.strip() if settings.VAPID_PUBLIC_KEY.strip() else None,
        "library_installed": library_installed,
        "reason": (
            None
            if configured
            else (
                "pywebpush package is not installed on the server."
                if not library_installed
                else "VAPID_PUBLIC_KEY / VAPID_PRIVATE_KEY are not configured on the server."
            )
        ),
    }


async def upsert_push_subscription(
    owner_user_id: str,
    endpoint: str,
    keys: dict[str, str],
    user_agent: str | None = None,
) -> dict[str, Any]:
    """Persist or refresh a browser Web Push subscription for the authenticated user."""
    if not endpoint.startswith(("https://", "http://localhost", "http://127.0.0.1")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Push subscription endpoint must use HTTPS.",
        )
    if not keys.get("p256dh") or not keys.get("auth"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Push subscription keys (p256dh and auth) are required.",
        )

    now = datetime.now(UTC)
    col = get_collection("push_subscriptions")
    doc = await col.find_one_and_update(
        {"endpoint": endpoint},
        {
            "$set": {
                "owner_user_id": owner_user_id,
                "endpoint": endpoint,
                "keys": {"p256dh": keys["p256dh"], "auth": keys["auth"]},
                "user_agent": (user_agent or "")[:200] or None,
                "active": True,
                "updated_at": now,
            },
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    assert doc is not None
    return {
        "id": str(doc["_id"]),
        "endpoint": doc["endpoint"],
        "active": bool(doc.get("active", True)),
        "updated_at": doc["updated_at"],
    }


async def delete_push_subscription(owner_user_id: str, endpoint: str) -> None:
    """Unsubscribe a push endpoint owned by the authenticated user."""
    res = await get_collection("push_subscriptions").delete_one(
        {"owner_user_id": owner_user_id, "endpoint": endpoint},
    )
    if res.deleted_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Push subscription not found.",
        )


async def list_push_subscriptions(owner_user_id: str) -> list[dict[str, Any]]:
    """Return non-sensitive metadata for the user's push subscriptions."""
    docs = await get_collection("push_subscriptions").find(
        {"owner_user_id": owner_user_id, "active": True},
        {"keys": 0},
    ).to_list(length=None)
    return [
        {
            "id": str(d["_id"]),
            "endpoint": d["endpoint"],
            "user_agent": d.get("user_agent"),
            "active": bool(d.get("active", True)),
            "created_at": d["created_at"],
        }
        for d in docs
    ]


def _send_single_web_push(
    subscription_info: dict[str, Any],
    payload_str: str,
) -> tuple[bool, int | None, str]:
    """Blocking pywebpush call executed off the event loop."""
    from pywebpush import WebPushException, webpush

    try:
        resp = webpush(
            subscription_info=subscription_info,
            data=payload_str,
            vapid_private_key=settings.VAPID_PRIVATE_KEY.strip(),
            vapid_claims={"sub": settings.VAPID_SUBJECT.strip() or "mailto:admin@meditrack.example"},
            timeout=10,
        )
        return True, getattr(resp, "status_code", 201), "delivered"
    except WebPushException as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        return False, code, f"webpush_http_{code or 'error'}"
    except Exception as exc:
        return False, None, type(exc).__name__


async def dispatch_push_to_user(
    owner_user_id: str,
    title: str,
    body: str,
    *,
    tag: str | None = None,
    url: str = "/reminders",
) -> dict[str, Any]:
    """Send a Web Push notification to all active subscriptions of a user.

    Never claims delivery when VAPID or pywebpush is unconfigured. Automatically
    deactivates expired 404/410 subscriptions.
    """
    status_info = get_push_config_status()
    if not status_info["web_push_available"]:
        return {
            "delivery_status": "skipped_unconfigured",
            "sent": 0,
            "failed": 0,
            "reason": status_info["reason"],
        }

    col = get_collection("push_subscriptions")
    subs = await col.find({"owner_user_id": owner_user_id, "active": True}).to_list(length=None)
    if not subs:
        return {"delivery_status": "no_subscriptions", "sent": 0, "failed": 0}

    payload_str = json.dumps(
        {
            "title": title[:120],
            "body": body[:240],
            "tag": tag or "meditrack-reminder",
            "url": url,
        }
    )

    sent = 0
    failed = 0
    for sub in subs:
        sub_info = {"endpoint": sub["endpoint"], "keys": sub["keys"]}
        ok, code, err_label = await asyncio.to_thread(_send_single_web_push, sub_info, payload_str)
        if not ok and code not in (404, 410):
            # One lightweight retry for transient push gateway errors
            await asyncio.sleep(0.2)
            ok, code, err_label = await asyncio.to_thread(_send_single_web_push, sub_info, payload_str)

        if ok:
            sent += 1
            await col.update_one(
                {"_id": sub["_id"]},
                {"$set": {"last_delivered_at": datetime.now(UTC), "last_error": None}},
            )
        else:
            failed += 1
            updates: dict[str, Any] = {"last_error": err_label, "updated_at": datetime.now(UTC)}
            if code in (404, 410):
                updates["active"] = False
            await col.update_one({"_id": sub["_id"]}, {"$set": updates})
            logger.debug("Web Push delivery failed for subscription (%s).", err_label)

    return {
        "delivery_status": "delivered" if sent > 0 else "failed",
        "sent": sent,
        "failed": failed,
    }
