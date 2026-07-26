"""Tests for anonymous session identity.

Session isolation is a correctness requirement: two users must never share a
conversation thread.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import jwt
from app.config import settings
from app.session import (
    COOKIE_NAME,
    SessionContext,
    attach_session_cookie,
    create_token,
    decode_token,
    resolve_session,
)


def _request(cookies: dict[str, str] | None = None) -> Mock:
    req = Mock()
    req.cookies = cookies or {}
    return req


class TestTokenRoundTrip:
    def test_encodes_and_decodes(self) -> None:
        assert decode_token(create_token("abc-123")) == "abc-123"

    def test_rejects_garbage(self) -> None:
        assert decode_token("not-a-token") is None

    def test_rejects_wrong_secret(self) -> None:
        forged = jwt.encode(
            {
                "sid": "attacker",
                "iss": "medagent-pro",
                "iat": datetime.now(UTC),
                "exp": datetime.now(UTC) + timedelta(hours=1),
            },
            "a-different-secret",
            algorithm=settings.jwt_algorithm,
        )
        assert decode_token(forged) is None

    def test_rejects_expired(self) -> None:
        past = datetime.now(UTC) - timedelta(hours=2)
        expired = jwt.encode(
            {
                "sid": "old",
                "iss": "medagent-pro",
                "iat": past,
                "exp": past + timedelta(seconds=1),
            },
            settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
        )
        assert decode_token(expired) is None

    def test_rejects_wrong_issuer(self) -> None:
        bad = jwt.encode(
            {
                "sid": "x",
                "iss": "somebody-else",
                "iat": datetime.now(UTC),
                "exp": datetime.now(UTC) + timedelta(hours=1),
            },
            settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
        )
        assert decode_token(bad) is None

    def test_rejects_token_without_sid(self) -> None:
        no_sid = jwt.encode(
            {
                "iss": "medagent-pro",
                "iat": datetime.now(UTC),
                "exp": datetime.now(UTC) + timedelta(hours=1),
            },
            settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
        )
        assert decode_token(no_sid) is None

    def test_token_carries_no_personal_data(self) -> None:
        payload = jwt.decode(
            create_token("sid-1"),
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            issuer="medagent-pro",
        )
        assert set(payload) == {"sid", "iss", "iat", "exp"}


class TestResolveSession:
    def test_mints_session_when_no_cookie(self) -> None:
        session = resolve_session(_request())
        assert session.is_new
        assert session.id

    def test_reuses_valid_cookie(self) -> None:
        session = resolve_session(_request({COOKIE_NAME: create_token("known-id")}))
        assert not session.is_new
        assert session.id == "known-id"

    def test_mints_new_session_for_tampered_cookie(self) -> None:
        session = resolve_session(_request({COOKIE_NAME: "tampered"}))
        assert session.is_new
        assert session.id != "tampered"

    def test_distinct_visitors_get_distinct_ids(self) -> None:
        a = resolve_session(_request())
        b = resolve_session(_request())
        assert a.id != b.id


class TestCookieAttachment:
    def test_sets_cookie_for_new_session(self) -> None:
        response = Mock()
        attach_session_cookie(response, SessionContext(id="new", is_new=True))
        response.set_cookie.assert_called_once()
        kwargs = response.set_cookie.call_args.kwargs
        assert kwargs["httponly"] is True
        assert kwargs["samesite"] == "lax"

    def test_does_not_reset_existing_session(self) -> None:
        response = Mock()
        attach_session_cookie(response, SessionContext(id="old", is_new=False))
        response.set_cookie.assert_not_called()

    def test_cookie_value_decodes_to_session_id(self) -> None:
        response = Mock()
        attach_session_cookie(response, SessionContext(id="round-trip", is_new=True))
        value = response.set_cookie.call_args.kwargs["value"]
        assert decode_token(value) == "round-trip"


class TestExpiryBoundary:
    def test_token_valid_just_after_issue(self) -> None:
        token = create_token("fresh")
        time.sleep(0.01)
        assert decode_token(token) == "fresh"
