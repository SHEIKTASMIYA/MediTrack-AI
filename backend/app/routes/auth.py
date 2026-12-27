"""Supabase Auth JWT verification dependency and authenticated user route.

Custom `/auth/register` and `/auth/login` routes have been removed so Supabase
Auth is the sole authentication provider. All domain routers depend on
`get_current_user`, which verifies the Supabase Bearer JWT via JWKS and resolves
`current_user.id` strictly from the verified `sub` claim (UUID).
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.schemas.user import UserResponse
from app.services.auth_service import upsert_supabase_user
from app.utils.security import verify_supabase_access_token

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])
bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> UserResponse:
    """Validate the Supabase Bearer JWT and return the authenticated user."""
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauthorized

    try:
        claims = verify_supabase_access_token(credentials.credentials)
    except RuntimeError as exc:
        logger.error("Supabase JWT verification misconfigured: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is not configured on the backend.",
        ) from exc
    except ValueError as exc:
        raise unauthorized from exc

    return await upsert_supabase_user(claims)


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get the currently authenticated Supabase user",
)
async def read_current_user(
    current_user: UserResponse = Depends(get_current_user),
) -> UserResponse:
    """Return the authenticated user's public MongoDB profile record."""
    return current_user
