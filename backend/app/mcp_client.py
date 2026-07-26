"""MCP client.

Spawns the tool servers as subprocesses and talks to them over stdio using the
MCP protocol. The agent calls tools through this layer rather than importing the
server modules, so the servers stay genuinely independent -- they can be pointed
at a different transport, replaced, or driven by another MCP client without the
application changing.

Sessions are opened once at start-up and kept for the process lifetime: each
connection is a subprocess plus a handshake, far too expensive per request.
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ServerSpec:
    """How to launch one MCP server."""

    name: str
    module: str
    # Servers that need heavyweight models are opt-in; see MCPClient.connect.
    heavy: bool = False


# `-u` keeps stdio unbuffered; buffering deadlocks the handshake.
DEFAULT_SERVERS: tuple[ServerSpec, ...] = (
    ServerSpec(name="web-search", module="mcp_servers.web_search"),
    ServerSpec(name="drug-info", module="mcp_servers.drug_info"),
    ServerSpec(name="medical-kb", module="mcp_servers.medical_kb", heavy=True),
)


@dataclass
class ToolInfo:
    name: str
    description: str
    server: str
    schema: dict[str, Any] = field(default_factory=dict)


class MCPClient:
    """Manages connections to the MCP tool servers."""

    def __init__(self, servers: tuple[ServerSpec, ...] = DEFAULT_SERVERS) -> None:
        self.servers = servers
        self._sessions: dict[str, ClientSession] = {}
        self._tools: dict[str, ToolInfo] = {}
        self._stack: AsyncExitStack | None = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------ lifecycle
    async def connect(self, include_heavy: bool = False) -> None:
        """Start the servers and perform the MCP handshake.

        ``include_heavy`` gates servers that load embedding/reranking models.
        On a small GPU those must not run alongside an application process that
        also loads them -- both would try to claim the same VRAM.
        """
        async with self._lock:
            if self._stack is not None:
                return

            self._stack = AsyncExitStack()
            await self._stack.__aenter__()

            for spec in self.servers:
                if spec.heavy and not include_heavy:
                    logger.info("mcp_server_skipped", server=spec.name, reason="heavy")
                    continue
                try:
                    await self._connect_one(spec)
                except Exception as exc:
                    logger.error(
                        "mcp_server_connect_failed",
                        server=spec.name,
                        error=str(exc),
                        exc_info=True,
                    )

            logger.info(
                "mcp_connected",
                servers=sorted(self._sessions),
                tools=sorted(self._tools),
            )

    async def _connect_one(self, spec: ServerSpec) -> None:
        assert self._stack is not None

        params = StdioServerParameters(
            command=sys.executable,
            args=["-u", "-m", spec.module],
        )
        read, write = await self._stack.enter_async_context(stdio_client(params))
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()

        listing = await session.list_tools()
        for tool in listing.tools:
            if tool.name in self._tools:
                logger.warning("mcp_duplicate_tool", tool=tool.name, server=spec.name)
                continue
            self._tools[tool.name] = ToolInfo(
                name=tool.name,
                description=tool.description or "",
                server=spec.name,
                schema=tool.inputSchema or {},
            )

        self._sessions[spec.name] = session
        logger.info(
            "mcp_server_ready",
            server=spec.name,
            tools=[t.name for t in listing.tools],
        )

    async def aclose(self) -> None:
        """Shut the servers down."""
        async with self._lock:
            if self._stack is None:
                return
            try:
                await self._stack.aclose()
            except Exception as exc:
                logger.warning("mcp_shutdown_error", error=str(exc))
            finally:
                self._stack = None
                self._sessions.clear()
                self._tools.clear()
                logger.info("mcp_disconnected")

    # ---------------------------------------------------------------- state
    @property
    def connected(self) -> bool:
        return bool(self._sessions)

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def list_tools(self) -> list[ToolInfo]:
        return sorted(self._tools.values(), key=lambda t: t.name)

    # ----------------------------------------------------------- invocation
    async def call(self, tool: str, **arguments: Any) -> dict[str, Any]:
        """Call a tool and parse its JSON reply.

        Returns ``{"error": ...}`` rather than raising: a tool failure is a
        graph-level condition to route on, not an exception that should abort
        the turn.
        """
        info = self._tools.get(tool)
        if info is None:
            return {"error": f"unknown tool: {tool}", "available": sorted(self._tools)}

        session = self._sessions.get(info.server)
        if session is None:
            return {"error": f"server not connected: {info.server}"}

        try:
            result = await session.call_tool(tool, arguments)
        except Exception as exc:
            logger.error("mcp_call_failed", tool=tool, error=str(exc), exc_info=True)
            return {"error": f"tool call failed: {exc}"}

        if getattr(result, "isError", False):
            return {"error": f"tool reported an error: {_text_of(result)}"}

        text = _text_of(result)
        if not text:
            return {"error": "tool returned no content"}

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Tools are expected to return JSON, but a plain-text reply is
            # still usable rather than a failure.
            return {"text": text}

        return parsed if isinstance(parsed, dict) else {"result": parsed}


def _text_of(result: Any) -> str:
    """Concatenate the text blocks of a tool result."""
    parts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            parts.append(str(text))
    return "\n".join(parts)


_client: MCPClient | None = None


def get_mcp_client() -> MCPClient:
    """Return the process-wide MCP client singleton."""
    global _client
    if _client is None:
        _client = MCPClient()
    return _client


def reset_mcp_client() -> None:
    """Drop the singleton (tests)."""
    global _client
    _client = None
