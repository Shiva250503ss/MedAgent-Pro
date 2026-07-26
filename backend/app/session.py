"""Anonymous session identity.

Each visitor gets a signed JWT in an httpOnly cookie carrying a random session
id. That id becomes the LangGraph ``thread_id``, so conversation state is
per-visitor and two concurrent users can never see each other's history.

No login and no personal data: the token holds an opaque UUID and nothing else.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import Request, Response

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

COOKIE_NAME = "medagent_session"
_ISSUER = "medagent-pro"


@dataclass(frozen=True, slots=True)
class SessionContext:
    """The caller's session."""

    id: str
    is_new: bool


def create_token(session_id: str) -> str:
    """Sign a session token."""
    now = datetime.now(UTC)
    payload = {
        "sid": session_id,
        "iss": _ISSUER,
        "iat": now,
        "exp": now + timedelta(seconds=settings.session_ttl_s),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_token(token: str) -> str | None:
    """Return the session id from a token, or ``None`` if it is unusable."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            issuer=_ISSUER,
            options={"require": ["exp", "iat", "iss", "sid"]},
        )
    except jwt.ExpiredSignatureError:
        logger.info("session_token_expired")
        return None
    except jwt.InvalidTokenError as exc:
        # Tampered, wrong-secret, or malformed. Never trust it.
        logger.warning("session_token_invalid", error=str(exc))
        return None

    sid = payload.get("sid")
    return str(sid) if sid else None


def resolve_session(request: Request) -> SessionContext:
    """Read the session cookie, minting a new session when absent or invalid."""
    raw = request.cookies.get(COOKIE_NAME)
    if raw:
        sid = decode_token(raw)
        if sid:
            return SessionContext(id=sid, is_new=False)

    new_id = str(uuid.uuid4())
    logger.info("session_created", session_id=new_id)
    return SessionContext(id=new_id, is_new=True)


def attach_session_cookie(response: Response, session: SessionContext) -> None:
    """Set the session cookie when a new session was minted."""
    if not session.is_new:
        return

    response.set_cookie(
        key=COOKIE_NAME,
        value=create_token(session.id),
        max_age=settings.session_ttl_s,
        httponly=True,  # not readable from JS
        samesite="lax",
        secure=settings.is_prod,  # HTTPS-only outside local dev
        path="/",
    )
