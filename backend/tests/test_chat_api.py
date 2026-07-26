"""Tests for the chat endpoints, with the agent faked.

The graph itself is covered by test_agent_nodes; here the concern is the HTTP
contract: session handling, serialisation, SSE framing and error propagation.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from app.agent.state import Citation, FaithfulnessVerdict, Route, TraceEvent
from app.main import app
from app.session import COOKIE_NAME, create_token
from fastapi.testclient import TestClient


class FakeAgent:
    """Stand-in for a compiled LangGraph agent."""

    def __init__(self, final: dict[str, Any] | None = None, fail: bool = False) -> None:
        self.final = final or {
            "answer": "Tuberculosis is a bacterial infection [1].",
            "route": Route.IN_SCOPE,
            "faithfulness": FaithfulnessVerdict.SUPPORTED,
            "low_confidence": False,
            "citations": [
                Citation(
                    marker=1,
                    chunk_id="c1",
                    filename="tuberculosis.pdf",
                    citation="tuberculosis.pdf, p. 1",
                    text="TB is caused by M. tuberculosis.",
                    score=0.95,
                )
            ],
            "trace": [TraceEvent(node="router", detail="in_scope", duration_ms=12.0)],
        }
        self.fail = fail
        self.seen_thread_ids: list[str] = []

    async def ainvoke(self, state: Any, config: Any = None) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("ollama unreachable")
        self.seen_thread_ids.append(config["configurable"]["thread_id"])
        return self.final

    async def astream(self, state: Any, config: Any = None, stream_mode: Any = None):
        if self.fail:
            raise RuntimeError("ollama unreachable")
        self.seen_thread_ids.append(config["configurable"]["thread_id"])
        yield "updates", {"router": {"trace": self.final["trace"]}}
        yield (
            "messages",
            (type("C", (), {"content": "Tuberculosis "})(), {"langgraph_node": "generate"}),
        )
        yield (
            "messages",
            (type("C", (), {"content": "is bacterial."})(), {"langgraph_node": "generate"}),
        )
        # Must be filtered out -- not the answer generator.
        yield (
            "messages",
            (type("C", (), {"content": "SHOULD-NOT-APPEAR"})(), {"langgraph_node": "grade"}),
        )
        yield "updates", {"add_citations": self.final}

    async def aget_state(self, config: Any) -> Any:
        return type("Snapshot", (), {"values": self.final})()


@pytest.fixture(autouse=True)
def _reset_sse_app_status():
    """Clear sse-starlette's process-global shutdown flag between tests.

    ``AppStatus.should_exit_event`` is module-level state that gets set when a
    TestClient's lifespan shuts down. Left set, every later EventSourceResponse
    terminates immediately and streaming tests fail for reasons unrelated to
    the code under test.
    """
    from sse_starlette.sse import AppStatus

    AppStatus.should_exit = False
    AppStatus.should_exit_event = None
    yield
    AppStatus.should_exit = False
    AppStatus.should_exit_event = None


@pytest.fixture
def agent() -> FakeAgent:
    return FakeAgent()


@contextmanager
def client_with(agent_obj: FakeAgent | None) -> Iterator[TestClient]:
    """TestClient with a faked agent.

    The agent must be injected *after* entering the client: lifespan runs on
    entry and resets ``app.state.agent`` while trying to build the real one.
    """
    with TestClient(app) as c:
        app.state.agent = agent_obj
        app.state.limiter.enabled = False
        try:
            yield c
        finally:
            app.state.agent = None
            app.state.limiter.enabled = True


@pytest.fixture
def client(agent: FakeAgent, fake_store):
    with client_with(agent) as c:
        yield c


class TestChat:
    def test_returns_answer(self, client: TestClient) -> None:
        r = client.post("/api/v1/chat", json={"message": "What is tuberculosis?"})
        assert r.status_code == 200
        body = r.json()
        assert "Tuberculosis" in body["answer"]
        assert body["route"] == "in_scope"
        assert body["faithfulness"] == "supported"

    def test_returns_citations(self, client: TestClient) -> None:
        r = client.post("/api/v1/chat", json={"message": "q"})
        cites = r.json()["citations"]
        assert cites[0]["marker"] == 1
        assert cites[0]["filename"] == "tuberculosis.pdf"

    def test_returns_trace(self, client: TestClient) -> None:
        r = client.post("/api/v1/chat", json={"message": "q"})
        assert r.json()["trace"][0]["node"] == "router"

    def test_issues_session_cookie(self, client: TestClient) -> None:
        r = client.post("/api/v1/chat", json={"message": "q"})
        assert COOKIE_NAME in r.cookies

    def test_reuses_supplied_session(self, client: TestClient, agent: FakeAgent) -> None:
        client.cookies.set(COOKIE_NAME, create_token("fixed-session"))
        client.post("/api/v1/chat", json={"message": "q"})
        assert agent.seen_thread_ids[-1] == "fixed-session"

    def test_distinct_visitors_get_distinct_threads(
        self, client: TestClient, agent: FakeAgent
    ) -> None:
        """Two visitors must not share a conversation thread."""
        client.post("/api/v1/chat", json={"message": "q"})
        # Dropping the cookie is what a second, unrelated visitor looks like.
        client.cookies.clear()
        client.post("/api/v1/chat", json={"message": "q"})

        assert len(set(agent.seen_thread_ids)) == 2

    def test_same_visitor_keeps_one_thread(self, client: TestClient, agent: FakeAgent) -> None:
        """Follow-up turns must land on the same thread."""
        client.post("/api/v1/chat", json={"message": "first"})
        client.post("/api/v1/chat", json={"message": "second"})

        assert len(set(agent.seen_thread_ids)) == 1

    def test_empty_message_rejected(self, client: TestClient) -> None:
        assert client.post("/api/v1/chat", json={"message": ""}).status_code == 422

    def test_oversized_message_rejected(self, client: TestClient) -> None:
        r = client.post("/api/v1/chat", json={"message": "x" * 5000})
        assert r.status_code == 422

    def test_agent_failure_returns_503(self, fake_store) -> None:
        with client_with(FakeAgent(fail=True)) as c:
            assert c.post("/api/v1/chat", json={"message": "q"}).status_code == 503

    def test_missing_agent_returns_503(self, fake_store) -> None:
        with client_with(None) as c:
            assert c.post("/api/v1/chat", json={"message": "q"}).status_code == 503


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE body into (event, data) pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    name: str | None = None
    for line in text.splitlines():
        if line.startswith("event:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and name:
            events.append((name, json.loads(line.split(":", 1)[1].strip())))
            name = None
    return events


class TestChatStream:
    def test_streams_trace_tokens_and_final(self, client: TestClient) -> None:
        r = client.post("/api/v1/chat/stream", json={"message": "q"})
        assert r.status_code == 200

        events = _parse_sse(r.text)
        kinds = [k for k, _ in events]
        assert "start" in kinds
        assert "trace" in kinds
        assert "token" in kinds
        assert "final" in kinds

    def test_tokens_reassemble_into_text(self, client: TestClient) -> None:
        events = _parse_sse(client.post("/api/v1/chat/stream", json={"message": "q"}).text)
        text = "".join(d["text"] for k, d in events if k == "token")
        assert text == "Tuberculosis is bacterial."

    def test_non_generate_tokens_filtered_out(self, client: TestClient) -> None:
        """Grading/routing chatter must never leak into the visible answer."""
        events = _parse_sse(client.post("/api/v1/chat/stream", json={"message": "q"}).text)
        text = "".join(d["text"] for k, d in events if k == "token")
        assert "SHOULD-NOT-APPEAR" not in text

    def test_final_event_carries_citations(self, client: TestClient) -> None:
        events = _parse_sse(client.post("/api/v1/chat/stream", json={"message": "q"}).text)
        final = next(d for k, d in events if k == "final")
        assert final["citations"][0]["filename"] == "tuberculosis.pdf"

    def test_stream_error_is_an_event_not_a_500(self, fake_store) -> None:
        """A mid-stream failure must be reported on the stream."""
        with client_with(FakeAgent(fail=True)) as c:
            r = c.post("/api/v1/chat/stream", json={"message": "q"})
            assert r.status_code == 200
            events = _parse_sse(r.text)
        assert any(k == "error" for k, _ in events)


class TestHistory:
    def test_returns_previous_state(self, client: TestClient) -> None:
        r = client.get("/api/v1/chat/history")
        assert r.status_code == 200
        body = r.json()
        assert body["has_history"] is True
        assert "Tuberculosis" in body["state"]["answer"]


class TestGraphIntrospection:
    def test_exposes_mermaid(self, client: TestClient) -> None:
        r = client.get("/api/v1/agent/graph")
        assert r.status_code == 200
        mermaid = r.json()["mermaid"]
        assert "safety_guardrail" in mermaid
        assert "verify_faithfulness" in mermaid
