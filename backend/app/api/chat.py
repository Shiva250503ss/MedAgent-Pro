"""Chat endpoints.

The streaming endpoint emits three kinds of SSE event so the UI can render the
agent's reasoning as it happens rather than after the fact:

* ``trace``     -- one per completed graph node (feeds the trace panel)
* ``token``     -- generated text as it is produced
* ``final``     -- answer, citations, verdict
* ``error``     -- something failed mid-stream

Streaming a trace alongside the answer is the point of the product: the user
can see which route was taken, what was retrieved, and whether the answer
passed verification.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.state import initial_state
from app.logging_config import get_logger
from app.session import attach_session_cookie, resolve_session

logger = get_logger(__name__)

router = APIRouter()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    route: str | None = None
    faithfulness: str | None = None
    low_confidence: bool = False
    citations: list[dict[str, Any]] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)


def _get_agent(request: Request) -> Any:
    """Fetch the compiled agent from app state."""
    agent = getattr(request.app.state, "agent", None)
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="agent unavailable; check Postgres and Ollama connectivity",
        )
    return agent


def _serialise_final(state: dict[str, Any], session_id: str) -> dict[str, Any]:
    """Flatten terminal graph state into the wire format."""
    return {
        "answer": state.get("answer", ""),
        "session_id": session_id,
        "route": getattr(state.get("route"), "value", state.get("route")),
        "faithfulness": getattr(state.get("faithfulness"), "value", state.get("faithfulness")),
        "low_confidence": bool(state.get("low_confidence", False)),
        "citations": [c.model_dump(mode="json") for c in state.get("citations", [])],
        "trace": [t.model_dump(mode="json") for t in state.get("trace", [])],
    }


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(payload: ChatRequest, request: Request, response: Response) -> ChatResponse:
    """Non-streaming chat. Simpler to script against and to test."""
    session = resolve_session(request)
    attach_session_cookie(response, session)
    agent = _get_agent(request)

    config = {"configurable": {"thread_id": session.id}}
    try:
        final = await agent.ainvoke(initial_state(payload.message, session.id), config=config)
    except Exception as exc:
        logger.error("chat_failed", error=str(exc), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"agent execution failed: {exc}",
        ) from exc

    return ChatResponse(**_serialise_final(final, session.id))


async def _event_stream(agent: Any, message: str, session_id: str) -> AsyncIterator[dict[str, str]]:
    """Drive the graph, translating LangGraph stream chunks into SSE events."""
    config = {"configurable": {"thread_id": session_id}}
    final_state: dict[str, Any] = {}
    seen_trace = 0

    try:
        yield {"event": "start", "data": json.dumps({"session_id": session_id})}

        async for mode, payload in agent.astream(
            initial_state(message, session_id),
            config=config,
            stream_mode=["updates", "messages"],
        ):
            if mode == "updates":
                # {node_name: state_after_node}
                for node_name, node_state in (payload or {}).items():
                    if not isinstance(node_state, dict):
                        continue
                    final_state.update(node_state)

                    # Emit only trace entries we have not sent yet.
                    trace = node_state.get("trace", [])
                    for event in trace[seen_trace:]:
                        yield {
                            "event": "trace",
                            "data": json.dumps(event.model_dump(mode="json")),
                        }
                    seen_trace = max(seen_trace, len(trace))
                    logger.info("node_complete", node=node_name)

            elif mode == "messages":
                # (message_chunk, metadata)
                chunk, meta = payload if isinstance(payload, tuple) else (payload, {})
                # Only surface tokens from the answer generator; routing and
                # grading calls would otherwise leak into the visible answer.
                if (meta or {}).get("langgraph_node") != "generate":
                    continue
                text = getattr(chunk, "content", "")
                if text:
                    yield {"event": "token", "data": json.dumps({"text": text})}

        yield {
            "event": "final",
            "data": json.dumps(_serialise_final(final_state, session_id)),
        }

    except Exception as exc:
        logger.error("stream_failed", error=str(exc), exc_info=True)
        yield {"event": "error", "data": json.dumps({"message": str(exc)})}


@router.post("/chat/stream", tags=["chat"])
async def chat_stream(payload: ChatRequest, request: Request) -> EventSourceResponse:
    """Streaming chat over SSE."""
    session = resolve_session(request)
    agent = _get_agent(request)

    response = EventSourceResponse(
        _event_stream(agent, payload.message, session.id),
        # Proxies that buffer would defeat the point of streaming.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
    attach_session_cookie(response, session)
    return response


@router.get("/chat/history", tags=["chat"])
async def history(request: Request, response: Response) -> dict[str, Any]:
    """Return the last known state for this session from the checkpointer."""
    session = resolve_session(request)
    attach_session_cookie(response, session)
    agent = _get_agent(request)

    config = {"configurable": {"thread_id": session.id}}
    try:
        snapshot = await agent.aget_state(config)
    except Exception as exc:
        logger.warning("history_unavailable", error=str(exc))
        return {"session_id": session.id, "has_history": False, "state": None}

    values = getattr(snapshot, "values", None) or {}
    if not values:
        return {"session_id": session.id, "has_history": False, "state": None}

    return {
        "session_id": session.id,
        "has_history": True,
        "state": _serialise_final(values, session.id),
    }


@router.get("/agent/graph", tags=["chat"])
async def agent_graph() -> dict[str, str]:
    """Mermaid source for the agent graph, for the UI's trace panel."""
    from app.agent.graph import graph_mermaid

    return {"mermaid": graph_mermaid()}


@router.get("/agent/tools", tags=["chat"])
async def agent_tools(request: Request) -> dict[str, Any]:
    """List the MCP tools currently available to the agent."""
    mcp = getattr(request.app.state, "mcp", None)
    if mcp is None or not mcp.connected:
        return {"connected": False, "tools": []}

    return {
        "connected": True,
        "tools": [
            {"name": t.name, "server": t.server, "description": t.description}
            for t in mcp.list_tools()
        ],
    }
