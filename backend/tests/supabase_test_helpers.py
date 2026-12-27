"""Shared ephemeral RSA + mocked JWKS helpers for backend API tests.

Keeps all backend pytest suites independent of real Supabase credentials and
external network calls while exercising the real JWT verification dependency.
"""

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import patch
from uuid import uuid4

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from httpx import AsyncClient

from app.config import settings
from app.utils.security import reset_jwk_client_cache

TEST_SUPABASE_URL = "https://test-project.supabase.co"
TEST_ISSUER = f"{TEST_SUPABASE_URL}/auth/v1"
TEST_JWKS_URL = f"{TEST_ISSUER}/.well-known/jwks.json"
TEST_AUDIENCE = "authenticated"

_PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PUBLIC_KEY = _PRIVATE_KEY.public_key()


class MockJWKClient:
    """Returns the ephemeral test RSA public key without network calls."""

    def get_signing_key_from_jwt(self, _token: str) -> Any:
        return SimpleNamespace(key=_PUBLIC_KEY)


def sign_test_supabase_jwt(
    *,
    sub: str | None = None,
    email: str = "patient@example.com",
    full_name: str = "Test Patient",
    expires_delta: timedelta = timedelta(hours=1),
) -> tuple[str, str]:
    """Return (supabase_user_uuid, signed_rs256_jwt)."""
    user_id = sub or str(uuid4())
    now = datetime.now(UTC)
    payload = {
        "sub": user_id,
        "email": email.strip().lower(),
        "user_metadata": {"full_name": full_name},
        "role": "authenticated",
        "aud": TEST_AUDIENCE,
        "iss": TEST_ISSUER,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    token = jwt.encode(payload, _PRIVATE_KEY, algorithm="RS256", headers={"kid": "test-kid-1"})
    return user_id, token


@contextmanager
def mock_supabase_jwt_env() -> Iterator[None]:
    """Configure Supabase JWT verification settings and mock JWKS key lookup."""
    orig_url = settings.SUPABASE_URL
    orig_jwks = settings.SUPABASE_JWKS_URL
    orig_iss = settings.SUPABASE_JWT_ISSUER
    orig_aud = settings.SUPABASE_JWT_AUDIENCE

    settings.SUPABASE_URL = TEST_SUPABASE_URL
    settings.SUPABASE_JWKS_URL = TEST_JWKS_URL
    settings.SUPABASE_JWT_ISSUER = TEST_ISSUER
    settings.SUPABASE_JWT_AUDIENCE = TEST_AUDIENCE
    reset_jwk_client_cache()

    from app.middleware.security import reset_rate_limiter

    reset_rate_limiter()
    try:
        with patch("app.utils.security.get_jwk_client", return_value=MockJWKClient()):
            yield
    finally:
        reset_rate_limiter()
        settings.SUPABASE_URL = orig_url
        settings.SUPABASE_JWKS_URL = orig_jwks
        settings.SUPABASE_JWT_ISSUER = orig_iss
        settings.SUPABASE_JWT_AUDIENCE = orig_aud
        reset_jwk_client_cache()


async def create_supabase_user_and_headers(
    client: AsyncClient,
    full_name: str,
    email: str,
) -> tuple[dict[str, str], dict[str, str]]:
    """Sign a test Supabase JWT, trigger auto-provisioning via GET /auth/me, and return (user, headers)."""
    _, token = sign_test_supabase_jwt(email=email, full_name=full_name)
    headers = {"Authorization": f"Bearer {token}"}
    me_resp = await client.get("/auth/me", headers=headers)
    assert me_resp.status_code == 200, me_resp.text
    return me_resp.json(), headers
