"""Durable private document storage abstraction (Supabase Storage + local fallback).

Production deployments should configure STORAGE_BACKEND=supabase with a private
bucket and backend-only SUPABASE_SERVICE_ROLE_KEY so prescription and medicine-label
documents survive container restarts and never rely on ephemeral local filesystems.
When Supabase Storage is not configured (e.g., local development or pytest),
files are stored under settings.UPLOAD_DIR with strict path-traversal guards.
"""

import logging
import os
import tempfile
from pathlib import Path

import httpx
from fastapi import HTTPException, status

from app.config import settings
from app.utils.file_validation import delete_stored_file, resolve_stored_file

logger = logging.getLogger(__name__)


def _supabase_storage_base() -> str:
    return f"{settings.SUPABASE_URL.strip().rstrip('/')}/storage/v1"


def _supabase_headers(content_type: str | None = None) -> dict[str, str]:
    key = settings.SUPABASE_SERVICE_ROLE_KEY.strip()
    headers = {
        "Authorization": f"Bearer {key}",
        "apikey": key,
    }
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def _should_fail_closed_on_supabase_error() -> bool:
    """Never silently fall back to ephemeral local disk in production or explicit Supabase mode."""
    mode = settings.STORAGE_BACKEND.strip().lower()
    env = settings.ENVIRONMENT.strip().lower()
    return mode == "supabase" or env == "production"


def _write_local_atomic(dest: Path, content: bytes) -> None:
    """Write bytes to a sibling temp file and atomically replace dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def active_storage_backend() -> str:
    """Return the active storage backend identifier ('supabase' or 'local')."""
    if settings.is_supabase_storage_configured:
        return "supabase"
    return "local"


def _object_path(owner_user_id: str, storage_filename: str, folder: str = "prescriptions") -> str:
    safe_owner = owner_user_id.replace("/", "_").replace("..", "_")
    safe_name = Path(storage_filename).name
    return f"{folder}/{safe_owner}/{safe_name}"


async def store_private_document(
    owner_user_id: str,
    storage_filename: str,
    content: bytes,
    mime_type: str,
    *,
    folder: str = "prescriptions",
) -> tuple[str, str]:
    """Persist bytes to Supabase Storage private bucket or local fallback.

    Returns (storage_backend, storage_reference).
    """
    mode = settings.STORAGE_BACKEND.strip().lower()
    if mode == "supabase" and not settings.is_supabase_storage_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase Storage is selected but not configured.",
        )

    if settings.is_supabase_storage_configured:
        obj_path = _object_path(owner_user_id, storage_filename, folder=folder)
        bucket = settings.SUPABASE_STORAGE_BUCKET.strip()
        url = f"{_supabase_storage_base()}/object/{bucket}/{obj_path}"
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    url,
                    headers={**_supabase_headers(mime_type), "x-upsert": "true"},
                    content=content,
                )
            if resp.status_code in (200, 201):
                return "supabase", obj_path
            logger.warning(
                "Supabase Storage upload returned HTTP %s.",
                resp.status_code,
            )
            if _should_fail_closed_on_supabase_error():
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Durable document storage upload failed. Verify Supabase Storage bucket configuration.",
                )
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("Supabase Storage upload error (%s).", type(exc).__name__)
            if _should_fail_closed_on_supabase_error():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Durable document storage is temporarily unreachable.",
                ) from exc

    # Local private filesystem fallback (development & tests)
    dest = resolve_stored_file(storage_filename)
    _write_local_atomic(dest, content)
    return "local", storage_filename


async def read_private_document_bytes(
    storage_backend: str | None,
    storage_reference: str,
) -> bytes:
    """Download private document bytes from the configured storage backend."""
    backend = (storage_backend or "local").strip().lower()
    if backend == "supabase":
        if not settings.is_supabase_storage_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Supabase Storage is not configured to retrieve this document.",
            )
        bucket = settings.SUPABASE_STORAGE_BUCKET.strip()
        url = f"{_supabase_storage_base()}/object/authenticated/{bucket}/{storage_reference}"
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(url, headers=_supabase_headers())
            if resp.status_code == 404:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Stored document was not found.",
                )
            if resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Unable to retrieve document from storage.",
                )
            return resp.content
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Storage service is temporarily unreachable.",
            ) from exc

    file_path = resolve_stored_file(storage_reference)
    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prescription document file is missing.",
        )
    return file_path.read_bytes()


async def create_signed_document_url(
    storage_backend: str | None,
    storage_reference: str,
    expires_in: int | None = None,
) -> str | None:
    """Generate a short-lived signed URL for Supabase Storage objects (returns None for local)."""
    if (storage_backend or "local").strip().lower() != "supabase":
        return None
    if not settings.is_supabase_storage_configured:
        return None
    ttl = expires_in or settings.STORAGE_SIGNED_URL_TTL_SECONDS
    bucket = settings.SUPABASE_STORAGE_BUCKET.strip()
    url = f"{_supabase_storage_base()}/object/sign/{bucket}/{storage_reference}"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                url,
                headers=_supabase_headers("application/json"),
                json={"expiresIn": ttl},
            )
        if resp.status_code != 200:
            return None
        data = resp.json()
        signed_rel = data.get("signedURL") or data.get("signedUrl")
        if not signed_rel:
            return None
        if signed_rel.startswith("http"):
            return signed_rel
        return f"{_supabase_storage_base()}{signed_rel}"
    except Exception:
        return None


async def delete_private_document(
    storage_backend: str | None,
    storage_reference: str,
) -> None:
    """Delete a stored document from Supabase Storage or local disk safely."""
    backend = (storage_backend or "local").strip().lower()
    if backend == "supabase":
        if not settings.is_supabase_storage_configured:
            logger.warning(
                "Cannot delete Supabase Storage object '%s': storage is not configured.",
                storage_reference,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Supabase Storage is not configured to delete this document.",
            )
        bucket = settings.SUPABASE_STORAGE_BUCKET.strip()
        url = f"{_supabase_storage_base()}/object/{bucket}"
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.request(
                    "DELETE",
                    url,
                    headers=_supabase_headers("application/json"),
                    json={"prefixes": [storage_reference]},
                )
            if resp.status_code in (200, 204, 404):
                return
            logger.warning(
                "Supabase Storage delete returned HTTP %s for '%s'.",
                resp.status_code,
                storage_reference,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to delete document from durable storage.",
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning(
                "Failed to delete remote storage object '%s' (%s).",
                storage_reference,
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Durable document storage is temporarily unreachable.",
            ) from exc

    delete_stored_file(storage_reference)
