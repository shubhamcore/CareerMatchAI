"""Small stdlib HMAC bearer-token auth for the MVP; replace with OIDC in production."""

import base64
import hashlib
import hmac
import json
import secrets
import time
from fastapi import Header, HTTPException
from .config import AUTH_SECRET, ENVIRONMENT


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return base64.urlsafe_b64encode(salt + digest).decode()


def verify_password(password: str, encoded: str) -> bool:
    try:
        raw = base64.urlsafe_b64decode(encoded.encode())
        salt, digest = raw[:16], raw[16:]
        actual = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=len(digest))
        return hmac.compare_digest(actual, digest)
    except Exception:
        return False


def issue_token(candidate_id: str, ttl_seconds=43200) -> str:
    payload = (
        base64.urlsafe_b64encode(
            json.dumps(
                {"sub": candidate_id, "exp": int(time.time()) + ttl_seconds}, separators=(",", ":")
            ).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    sig = (
        base64.urlsafe_b64encode(
            hmac.new(AUTH_SECRET.encode(), payload.encode(), hashlib.sha256).digest()
        )
        .rstrip(b"=")
        .decode()
    )
    return f"{payload}.{sig}"


def candidate_from_token(token: str) -> str:
    try:
        payload, sig = token.split(".", 1)
        expected = (
            base64.urlsafe_b64encode(
                hmac.new(AUTH_SECRET.encode(), payload.encode(), hashlib.sha256).digest()
            )
            .rstrip(b"=")
            .decode()
        )
        if not hmac.compare_digest(sig, expected):
            raise ValueError("signature")
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if data.get("exp", 0) < time.time():
            raise ValueError("expired")
        return str(data["sub"])
    except Exception as exc:
        raise HTTPException(
            status_code=401,
            detail="Authentication required or token expired",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


async def authenticated_candidate(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
    candidate_id = candidate_from_token(authorization[7:].strip())
    from .database import get_profile

    if get_profile(candidate_id) is None:
        raise HTTPException(
            401, "Candidate account no longer exists", headers={"WWW-Authenticate": "Bearer"}
        )
    return candidate_id


def check_production_secret():
    if ENVIRONMENT == "production" and (
        AUTH_SECRET == "local-development-only-change-me" or len(AUTH_SECRET) < 32
    ):
        raise RuntimeError(
            "AUTH_SECRET must be a unique random value of at least 32 characters in production"
        )
