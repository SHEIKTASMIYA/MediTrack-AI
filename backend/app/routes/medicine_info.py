"""Live authoritative medicine information search and drug-interaction routes."""

from typing import Any

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, Field

from app.routes.auth import get_current_user
from app.schemas.user import UserResponse
from app.services.medicine_info_service import (
    check_drug_interactions,
    search_openfda_medicines,
)

router = APIRouter(tags=["Medicine Information & Interactions"])


class InteractionCheckRequest(BaseModel):
    medicines: list[str] = Field(..., min_length=2, max_length=10)


@router.get(
    "/medicine-info/search",
    status_code=status.HTTP_200_OK,
    summary="Search authoritative FDA/DailyMed drug label information",
)
async def search_medicine_info(
    q: str = Query(..., min_length=2, max_length=100, description="Brand or generic medicine name"),
    limit: int = Query(default=6, ge=1, le=10),
    _current_user: UserResponse = Depends(get_current_user),
) -> dict[str, Any]:
    """Query live openFDA and NLM DailyMed labeling APIs without LLM fabrication."""
    return await search_openfda_medicines(q, limit=limit)


@router.post(
    "/interactions/check",
    status_code=status.HTTP_200_OK,
    summary="Cross-reference official drug label interaction sections",
)
async def check_interactions(
    payload: InteractionCheckRequest,
    _current_user: UserResponse = Depends(get_current_user),
) -> dict[str, Any]:
    """Check multiple medicines against official FDA/DailyMed interaction text."""
    return await check_drug_interactions(payload.medicines)
