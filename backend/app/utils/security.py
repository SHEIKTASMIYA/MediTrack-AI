"""Supabase Auth JWT verification using JWKS asymmetric public keys.

Replaces the legacy HS256 custom token system. Supabase Auth is the sole
identity provider; FastAPI only verifies Supabase-issued Bearer access tokens
and derives the authenticated user UUID from the verified `sub` claim.
"""

from threading import Lock
from typing import Any
from uuid import UUID

import jwt
from jwt import InvalidTokenError, PyJWKClient, PyJWKClientError

from app.config import settings

# Only asymmetric algorithms published via Supabase JWKS are accepted.
# Symmetric algorithms (e.g. HS256) and "none" are explicitly rejected.
SUPABASE_ALLOWED_ALGORITHMS: tuple[str, ...] = (
    "RS256",
    "RS384",
    "RS512",
    "ES256",
    "ES384",
    "ES512",
    "EdDSA",
)

_jwk_client_lock = Lock()
_cached_jwk_url: str | None = None
_cached_jwk_client: PyJWKClient | None = None


def _get_supabase_config() -> tuple[str, str, str]:
    """Return (jwks_url, issuer, audience) or fail closed with RuntimeError."""
    jwks_url = settings.resolved_supabase_jwks_url
    issuer = settings.resolved_supabase_issuer
    audience = settings.SUPABASE_JWT_AUDIENCE.strip() or "authenticated"

    if not jwks_url or not issuer:
        raise RuntimeError(
            "Supabase JWT verification is not configured. "
            "Set SUPABASE_URL (or SUPABASE_JWKS_URL and SUPABASE_JWT_ISSUER) in backend/.env."
        )
    return jwks_url, issuer, audience


def get_jwk_client(jwks_url: str) -> PyJWKClient:
    """Return a cached PyJWKClient for the configured Supabase JWKS URL."""
    global _cached_jwk_url, _cached_jwk_client
    with _jwk_client_lock:
        if _cached_jwk_client is None or _cached_jwk_url != jwks_url:
            _cached_jwk_client = PyJWKClient(
                jwks_url,
                cache_keys=True,
                lifespan=max(60, int(settings.SUPABASE_JWKS_CACHE_SECONDS)),
                timeout=10,
            )
            _cached_jwk_url = jwks_url
        return _cached_jwk_client


def reset_jwk_client_cache() -> None:
    """Clear the cached JWKS client (useful when configuration changes or in tests)."""
    global _cached_jwk_url, _cached_jwk_client
    with _jwk_client_lock:
        _cached_jwk_url = None
        _cached_jwk_client = None


def _is_valid_uuid(value: str) -> bool:
    try:
        UUID(value)
        return True
    except (ValueError, TypeError):
        return False


def verify_supabase_access_token(token: str) -> dict[str, Any]:
    """Verify a Supabase Auth Bearer JWT against the project's JWKS endpoint.

    Validates:
    - Signing algorithm is asymmetric (rejects HS256 / none algorithm confusion)
    - Cryptographic signature against the matching JWK key
    - Expiration (`exp`)
    - Issuer (`iss`) matches the configured Supabase Auth URL
    - Audience (`aud`) matches `SUPABASE_JWT_AUDIENCE` (`authenticated`)
    - Subject (`sub`) is a valid UUID string

    Raises:
    - RuntimeError: Supabase JWT configuration is missing (fail closed -> 503).
    - ValueError: Token is malformed, expired, unsigned, or invalid (-> 401).
    """
    jwks_url, issuer, audience = _get_supabase_config()

    if not token or not isinstance(token, str):
        raise ValueError("Missing authentication token.")

    try:
        header = jwt.get_unverified_header(token)
    except InvalidTokenError as exc:
        raise ValueError("Malformed authentication token.") from exc

    alg = header.get("alg")
    if not isinstance(alg, str) or alg not in SUPABASE_ALLOWED_ALGORITHMS:
        raise ValueError("Unsupported authentication token algorithm.")

    try:
        jwk_client = get_jwk_client(jwks_url)
        signing_key = jwk_client.get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=list(SUPABASE_ALLOWED_ALGORITHMS),
            issuer=issuer,
            audience=audience,
            options={
                "require": ["sub", "exp", "iss", "aud"],
                "verify_signature": True,
                "verify_exp": True,
                "verify_iss": True,
                "verify_aud": True,
            },
        )
    except PyJWKClientError as exc:
        raise ValueError("Unable to validate token signing key.") from exc
    except InvalidTokenError as exc:
        raise ValueError("Invalid or expired authentication token.") from exc

    subject = payload.get("sub")
    if not isinstance(subject, str) or not _is_valid_uuid(subject):
        raise ValueError("Invalid authentication token subject.")

    return payload
