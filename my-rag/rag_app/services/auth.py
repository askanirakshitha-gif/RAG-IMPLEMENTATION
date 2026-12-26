import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from rag_app.config import Settings, get_settings

_EPHEMERAL_SECRET = secrets.token_urlsafe(32)


class AuthError(ValueError):
    """Raised when a JWT token is missing, invalid, or expired."""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _get_signing_secret(settings: Settings | None = None) -> str:
    active = settings or get_settings()
    return active.jwt_secret.strip() or _EPHEMERAL_SECRET


def create_access_token(
    user_id: str,
    *,
    settings: Settings | None = None,
    expires_minutes: int | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Create a signed HS256 JWT token for ``user_id`` (stored in ``sub``)."""
    cleaned_user = (user_id or "").strip()
    if not cleaned_user:
        raise AuthError("user_id cannot be empty.")

    active = settings or get_settings()
    ttl_min = (
        active.jwt_expire_minutes if expires_minutes is None else expires_minutes
    )
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload: dict[str, Any] = {
        "sub": cleaned_user,
        "iat": now,
        "exp": now + int(ttl_min * 60),
    }
    if extra_claims:
        for k, v in extra_claims.items():
            if k not in {"sub", "iat", "exp"}:
                payload[k] = v

    signing_input = (
        f"{_b64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
        f"{_b64url_encode(json.dumps(payload, separators=(',', ':')).encode('utf-8'))}"
    )
    secret = _get_signing_secret(active).encode("utf-8")
    sig = hmac.new(secret, signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url_encode(sig)}"


def decode_access_token(
    token: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Verify an HS256 JWT and return its decoded payload."""
    if not token or not isinstance(token, str):
        raise AuthError("Missing authentication token.")

    parts = token.strip().split(".")
    if len(parts) != 3:
        raise AuthError("Malformed authentication token.")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise AuthError("Invalid authentication token encoding.") from exc

    if header.get("alg") != "HS256":
        raise AuthError("Unsupported token algorithm.")

    active = settings or get_settings()
    secret = _get_signing_secret(active).encode("utf-8")
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise AuthError("Invalid token signature encoding.") from exc

    if not hmac.compare_digest(expected_sig, actual_sig):
        raise AuthError("Invalid authentication token signature.")

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or time.time() >= float(exp):
        raise AuthError("Authentication token has expired.")

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise AuthError("Authentication token is missing subject (sub).")

    return payload


def extract_bearer_token(authorization_header: str | None) -> str | None:
    if not authorization_header:
        return None
    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise AuthError("Authorization header must use Bearer scheme.")
    return parts[1].strip() or None
