"""Medicine packaging / label recognition routes (separate from Prescription OCR)."""

from typing import Any

from fastapi import APIRouter, Depends, File, Response, UploadFile, status

from app.routes.auth import get_current_user
from app.schemas.user import UserResponse
from app.services.label_service import delete_label_scan, list_label_scans, scan_medicine_label

router = APIRouter(prefix="/labels", tags=["Medicine Labels"])


@router.post(
    "/scan",
    status_code=status.HTTP_201_CREATED,
    summary="Upload a medicine pack/label photo for OCR field extraction",
)
async def scan_label(
    file: UploadFile = File(...),
    current_user: UserResponse = Depends(get_current_user),
) -> dict[str, Any]:
    return await scan_medicine_label(current_user.id, file)


@router.get("", status_code=status.HTTP_200_OK, summary="List scanned medicine labels")
async def get_labels(
    current_user: UserResponse = Depends(get_current_user),
) -> list[dict[str, Any]]:
    return await list_label_scans(current_user.id)


@router.delete("/{label_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a label scan")
async def remove_label(
    label_id: str,
    current_user: UserResponse = Depends(get_current_user),
) -> Response:
    await delete_label_scan(current_user.id, label_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
