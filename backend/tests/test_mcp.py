"""Tests for the MCP client and the MCP-backed web fallback node.

The servers themselves are exercised over real stdio by the integration test at
the bottom, which is marked and excluded from the default run.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from app.agent import nodes
from app.agent.state import FaithfulnessVerdict, initial_state
from app.mcp_client import MCPClient, ToolInfo, _text_of


class FakeSession:
    """Minimal stand-in for an MCP ClientSession."""

    def __init__(self, reply: Any = None, raise_on_call: bool = False) -> None:
        self.reply = reply
        self.raise_on_call = raise_on_call
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if self.raise_on_call:
            raise RuntimeError("transport died")
        self.calls.append((name, arguments))
        return self.reply


def _result(text: str, is_error: bool = False) -> Any:
    block = type("Block", (), {"text": text})()
    return type("Result", (), {"content": [block], "isError": is_error})()


def _client_with(tool: str, session: FakeSession, server: str = "s") -> MCPClient:
    client = MCPClient(servers=())
    client._tools[tool] = ToolInfo(name=tool, description="", server=server)
    client._sessions[server] = session  # type: ignore[assignment]
    return client


class TestTextExtraction:
    def test_joins_text_blocks(self) -> None:
        result = type(
            "R",
            (),
            {"content": [type("B", (), {"text": "a"})(), type("B", (), {"text": "b"})()]},
        )()
        assert _text_of(result) == "a\nb"

    def test_handles_no_content(self) -> None:
        assert _text_of(type("R", (), {"content": []})()) == ""


class TestMCPClientCall:
    @pytest.mark.asyncio
    async def test_parses_json_reply(self) -> None:
        session = FakeSession(_result(json.dumps({"count": 2, "results": ["a", "b"]})))
        client = _client_with("web_search", session)

        out = await client.call("web_search", query="x")

        assert out["count"] == 2
        assert session.calls == [("web_search", {"query": "x"})]

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self) -> None:
        client = MCPClient(servers=())
        out = await client.call("nope")
        assert "error" in out
        assert "unknown tool" in out["error"]

    @pytest.mark.asyncio
    async def test_transport_failure_returns_error_not_raise(self) -> None:
        """A dead tool is a condition to route on, not an exception."""
        client = _client_with("web_search", FakeSession(raise_on_call=True))
        out = await client.call("web_search", query="x")
        assert "error" in out

    @pytest.mark.asyncio
    async def test_tool_reported_error(self) -> None:
        client = _client_with("web_search", FakeSession(_result("boom", is_error=True)))
        out = await client.call("web_search", query="x")
        assert "error" in out

    @pytest.mark.asyncio
    async def test_non_json_reply_returned_as_text(self) -> None:
        client = _client_with("web_search", FakeSession(_result("just prose")))
        out = await client.call("web_search", query="x")
        assert out == {"text": "just prose"}

    @pytest.mark.asyncio
    async def test_json_array_reply_wrapped(self) -> None:
        client = _client_with("web_search", FakeSession(_result("[1, 2, 3]")))
        out = await client.call("web_search", query="x")
        assert out == {"result": [1, 2, 3]}

    @pytest.mark.asyncio
    async def test_empty_reply(self) -> None:
        client = _client_with("web_search", FakeSession(_result("")))
        out = await client.call("web_search", query="x")
        assert "error" in out

    def test_has_tool_and_listing(self) -> None:
        client = _client_with("web_search", FakeSession())
        assert client.has_tool("web_search")
        assert not client.has_tool("other")
        assert [t.name for t in client.list_tools()] == ["web_search"]


class TestWebFallbackNode:
    @pytest.mark.asyncio
    async def test_answers_from_search_results(self, patch_text) -> None:
        calls, reply = patch_text
        reply["value"] = "Andy Jassy is the CEO of Amazon [1]."

        payload = {
            "provider": "wikipedia",
            "count": 2,
            "results": [
                {
                    "title": "Andy Jassy",
                    "url": "https://en.wikipedia.org/wiki/Andy_Jassy",
                    "snippet": "CEO of Amazon",
                    "score": None,
                },
                {
                    "title": "Amazon",
                    "url": "https://en.wikipedia.org/wiki/Amazon",
                    "snippet": "company",
                    "score": None,
                },
            ],
        }
        client = _client_with("web_search", FakeSession(_result(json.dumps(payload))))
        node = nodes.make_web_fallback(client)

        result = await node(initial_state("Who is the CEO of Amazon?", "s1"))

        assert "Andy Jassy" in result["answer"]
        assert len(result["citations"]) == 2
        assert result["citations"][0].filename.startswith("https://")
        assert result["faithfulness"] is FaithfulnessVerdict.SKIPPED

    @pytest.mark.asyncio
    async def test_search_results_are_numbered_for_citation(self, patch_text) -> None:
        calls, _ = patch_text
        payload = {
            "provider": "wikipedia",
            "count": 1,
            "results": [{"title": "T", "url": "u", "snippet": "s"}],
        }
        client = _client_with("web_search", FakeSession(_result(json.dumps(payload))))

        await nodes.make_web_fallback(client)(initial_state("q", "s1"))

        _system, human = calls[-1]
        assert "[1]" in human

    @pytest.mark.asyncio
    async def test_no_tool_available_degrades_gracefully(self, patch_text) -> None:
        client = MCPClient(servers=())
        result = await nodes.make_web_fallback(client)(initial_state("q", "s1"))

        assert "outside this assistant's medical knowledge base" in result["answer"]
        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_search_error_degrades_gracefully(self, patch_text) -> None:
        client = _client_with("web_search", FakeSession(raise_on_call=True))
        result = await nodes.make_web_fallback(client)(initial_state("q", "s1"))

        assert "outside this assistant's medical knowledge base" in result["answer"]
        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_empty_results_degrade_gracefully(self, patch_text) -> None:
        payload = {"provider": "wikipedia", "count": 0, "results": []}
        client = _client_with("web_search", FakeSession(_result(json.dumps(payload))))
        result = await nodes.make_web_fallback(client)(initial_state("q", "s1"))

        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_uses_original_question_not_a_rewrite(self, patch_text) -> None:
        calls, _ = patch_text
        payload = {
            "provider": "wikipedia",
            "count": 1,
            "results": [{"title": "T", "url": "u", "snippet": "s"}],
        }
        session = FakeSession(_result(json.dumps(payload)))
        client = _client_with("web_search", session)

        state = initial_state("original wording", "s1")
        state["question"] = "rewritten wording"
        await nodes.make_web_fallback(client)(state)

        assert session.calls[0][1]["query"] == "original wording"


@pytest.mark.integration
class TestLiveServers:
    """Requires spawning the real servers; excluded from the default run."""

    @pytest.mark.asyncio
    async def test_servers_start_and_expose_tools(self) -> None:
        from app.mcp_client import ServerSpec

        client = MCPClient(
            servers=(
                ServerSpec("web-search", "mcp_servers.web_search"),
                ServerSpec("drug-info", "mcp_servers.drug_info"),
            )
        )
        try:
            await client.connect()
            names = {t.name for t in client.list_tools()}
            assert {"web_search", "lookup_drug", "get_drug_interactions"} <= names
        finally:
            await client.aclose()
