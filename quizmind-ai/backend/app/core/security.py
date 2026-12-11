from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import time
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db_session
from app.models.user import User


_bearer_scheme = HTTPBearer(auto_error=False)


class TokenValidationError(ValueError):
    """Raised when a bearer token does not meet the configured JWT contract."""


def _is_finite_number(value: int | float) -> bool:
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _decode_base64url(segment: str) -> bytes:
    padded = segment + ("=" * (-len(segment) % 4))
    try:
        return base64.b64decode(
            padded.encode("ascii"),
            altchars=b"-_",
            validate=True,
        )
    except (UnicodeEncodeError, ValueError) as exc:
        raise TokenValidationError("Malformed JWT encoding.") from exc


def decode_hs256_token(
    token: str,
    secret: str,
    now: float | None = None,
) -> dict[str, Any]:
    if len(token) > 8192:
        raise TokenValidationError("JWT is too large.")
    if len(secret.encode("utf-8")) < 32:
        raise TokenValidationError("AUTH_JWT_SECRET must contain at least 32 bytes.")

    segments = token.split(".")
    if len(segments) != 3 or any(not segment for segment in segments):
        raise TokenValidationError("Malformed JWT.")

    try:
        header = json.loads(_decode_base64url(segments[0]))
        claims = json.loads(_decode_base64url(segments[1]))
        signature = _decode_base64url(segments[2])
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise TokenValidationError("Malformed JWT JSON.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise TokenValidationError("Only HS256 bearer tokens are accepted.")
    if not isinstance(claims, dict):
        raise TokenValidationError("JWT claims must be an object.")

    signing_input = f"{segments[0]}.{segments[1]}".encode("ascii")
    expected_signature = hmac.new(
        secret.encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(signature, expected_signature):
        raise TokenValidationError("Invalid JWT signature.")

    expiration = claims.get("exp")
    if (
        isinstance(expiration, bool)
        or not isinstance(expiration, (int, float))
        or not _is_finite_number(expiration)
    ):
        raise TokenValidationError("JWT must contain a numeric exp claim.")
    current_time = time.time() if now is None else now
    if expiration <= current_time:
        raise TokenValidationError("JWT has expired.")

    not_before = claims.get("nbf")
    if not_before is not None:
        if (
            isinstance(not_before, bool)
            or not isinstance(not_before, (int, float))
            or not _is_finite_number(not_before)
            or not_before > current_time
        ):
            raise TokenValidationError("JWT is not yet valid.")

    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject.strip() or subject != subject.strip():
        raise TokenValidationError("JWT sub must be the user's email address.")

    expected_issuer = os.getenv("AUTH_JWT_ISSUER")
    if expected_issuer and claims.get("iss") != expected_issuer:
        raise TokenValidationError("JWT issuer is invalid.")

    expected_audience = os.getenv("AUTH_JWT_AUDIENCE")
    if expected_audience:
        audience = claims.get("aud")
        allowed_audiences = (
            audience if isinstance(audience, list) else [audience]
        )
        if expected_audience not in allowed_audiences:
            raise TokenValidationError("JWT audience is invalid.")

    return claims


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db_session),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    secret = os.getenv("AUTH_JWT_SECRET", "")
    if not secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Bearer authentication is not configured.",
        )

    try:
        claims = decode_hs256_token(credentials.credentials, secret)
    except TokenValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = db.scalar(select(User).where(User.email == claims["sub"]))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token subject does not identify an existing user.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user