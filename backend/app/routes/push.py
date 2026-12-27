"""Web Push notification subscription and scheduler-tick API routes."""

from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from pydantic import BaseModel, Field

from app.config import settings
from app.routes.auth import get_current_user
from app.schemas.user import UserResponse
from app.services.push_service import (
    delete_push_subscription,
    get_push_config_status,
    list_push_subscriptions,
    upsert_push_subscription,
)
from app.services.scheduler_service import get_last_scheduler_tick, run_scheduler_tick

router = APIRouter(tags=["Push & Scheduler"])


class PushSubscribeRequest(BaseModel):
    endpoint: str = Field(..., min_length=10, max_length=2000)
    keys: dict[str, str]
    user_agent: str | None = Field(default=None, max_length=200)


class PushUnsubscribeRequest(BaseModel):
    endpoint: str = Field(..., min_length=10, max_length=2000)


@router.get("/notifications/push/config", status_code=status.HTTP_200_OK)
async def push_config(_current_user: UserResponse = Depends(get_current_user)) -> dict[str, Any]:
    """Return VAPID Web Push availability and public key (never exposes private key)."""
    return get_push_config_status()


@router.get("/notifications/push/subscriptions", status_code=status.HTTP_200_OK)
async def push_subscriptions(current_user: UserResponse = Depends(get_current_user)) -> list[dict[str, Any]]:
    return await list_push_subscriptions(current_user.id)


@router.post("/notifications/push/subscribe", status_code=status.HTTP_201_CREATED)
async def subscribe_push(
    payload: PushSubscribeRequest,
    current_user: UserResponse = Depends(get_current_user),
) -> dict[str, Any]:
    return await upsert_push_subscription(
        current_user.id,
        payload.endpoint,
        payload.keys,
        user_agent=payload.user_agent,
    )


@router.post("/notifications/push/unsubscribe", status_code=status.HTTP_204_NO_CONTENT)
async def unsubscribe_push(
    payload: PushUnsubscribeRequest,
    current_user: UserResponse = Depends(get_current_user),
) -> Response:
    await delete_push_subscription(current_user.id, payload.endpoint)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/internal/scheduler/tick", status_code=status.HTTP_200_OK)
async def trigger_scheduler_tick(
    x_scheduler_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """Cron-callable idempotent scheduler tick (requires SCHEDULER_SECRET header)."""
    expected = settings.SCHEDULER_SECRET.strip()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="External scheduler tick is disabled (SCHEDULER_SECRET is not configured).",
        )
    if x_scheduler_secret != expected:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid scheduler secret.",
        )
    return await run_scheduler_tick()


@router.get("/internal/scheduler/status", status_code=status.HTTP_200_OK)
async def scheduler_status(_current_user: UserResponse = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "enabled": settings.SCHEDULER_ENABLED,
        "interval_seconds": settings.SCHEDULER_INTERVAL_SECONDS,
        "last_tick": get_last_scheduler_tick(),
    }
