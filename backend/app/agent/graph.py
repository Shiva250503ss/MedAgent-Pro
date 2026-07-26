"""Agent graph construction.

router ─┬─ high_risk ────► safety_guardrail ──────────────────► END
        ├─ out_of_scope ─► web_fallback ────────────────────► END
        └─ in_scope ─────► query_planner ─► retrieve ─► rerank ─► grade
                               ▲                                   │
                               └── rewrite_query ◄── (none relevant, <2 tries)
                                                    │
                                   (retries spent) ─┴─► no_answer ─► END
                                                    │
                                      (relevant) ───┴─► compress_context
                                                          │
                                                          ▼
                                   ┌──────────────────► generate
                                   │                       │
                                   │                       ▼
                      (unsupported, 1 retry) ◄── verify_faithfulness
                                                           │
                                                           ▼
                                                    add_citations ─► END
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langgraph.graph import END, StateGraph

from app.agent import nodes
from app.agent.state import AgentState
from app.config import settings
from app.logging_config import get_logger
from app.mcp_client import MCPClient
from app.rag.retrieve import Retriever

logger = get_logger(__name__)


def build_graph(
    retriever: Retriever | None = None,
    mcp_client: MCPClient | None = None,
) -> StateGraph:
    """Wire the agent graph. Pass a retriever/client to inject fakes in tests."""
    workflow: StateGraph = StateGraph(AgentState)

    workflow.add_node("router", nodes.router)
    workflow.add_node("safety_guardrail", nodes.safety_guardrail)
    workflow.add_node("web_fallback", nodes.make_web_fallback(mcp_client))  # type: ignore[arg-type]
    workflow.add_node("query_planner", nodes.query_planner)
    # These two are built by factories so a retriever can be injected. mypy
    # cannot reconcile the returned `Callable[[AgentState], Awaitable[...]]`
    # with LangGraph's overloaded `_Node` protocol, though it matches at
    # runtime exactly as the directly-referenced nodes above do.
    workflow.add_node("retrieve", nodes.make_retrieve(retriever))  # type: ignore[arg-type]
    workflow.add_node("rerank", nodes.make_rerank(retriever))  # type: ignore[arg-type]
    workflow.add_node("grade", nodes.grade_documents)
    workflow.add_node("rewrite_query", nodes.rewrite_query)
    workflow.add_node("no_answer", nodes.no_answer)
    workflow.add_node("compress_context", nodes.compress_context_node)
    workflow.add_node("generate", nodes.generate)
    workflow.add_node("verify_faithfulness", nodes.verify_faithfulness)
    workflow.add_node("add_citations", nodes.add_citations)

    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        nodes.route_selector,
        {
            "high_risk": "safety_guardrail",
            "out_of_scope": "web_fallback",
            "in_scope": "query_planner",
        },
    )

    # Safety and out-of-scope branches terminate without ever reaching generate.
    workflow.add_edge("safety_guardrail", END)
    workflow.add_edge("web_fallback", END)

    workflow.add_edge("query_planner", "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "grade")

    workflow.add_conditional_edges(
        "grade",
        nodes.grade_selector,
        {
            "generate": "compress_context",
            "rewrite": "rewrite_query",
            "give_up": "no_answer",
        },
    )

    # Rewrite re-plans, so a second pass can pick a different strategy.
    workflow.add_edge("rewrite_query", "query_planner")
    workflow.add_edge("no_answer", END)

    workflow.add_edge("compress_context", "generate")
    workflow.add_edge("generate", "verify_faithfulness")

    workflow.add_conditional_edges(
        "verify_faithfulness",
        nodes.faithfulness_selector,
        {
            "regenerate": "generate",
            "cite": "add_citations",
        },
    )

    workflow.add_edge("add_citations", END)

    return workflow


@asynccontextmanager
async def agent_with_checkpointer(
    retriever: Retriever | None = None,
    mcp_client: MCPClient | None = None,
) -> AsyncIterator[Any]:
    """Yield a compiled graph backed by the Postgres checkpointer.

    Postgres (not an in-process dict) so conversation state survives a restart
    and is shared correctly across workers. ``setup()`` is idempotent and
    creates the checkpoint tables on first use.
    """
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncPostgresSaver.from_conn_string(settings.postgres_url) as saver:
        await saver.setup()
        logger.info("checkpointer_ready", backend="postgres")
        yield build_graph(retriever, mcp_client).compile(checkpointer=saver)


def build_agent_in_memory(
    retriever: Retriever | None = None,
    mcp_client: MCPClient | None = None,
) -> Any:
    """Compile with an in-memory checkpointer.

    For tests and local experiments only -- state is lost on restart, which is
    exactly what the Postgres checkpointer exists to avoid in production.
    """
    from langgraph.checkpoint.memory import InMemorySaver

    return build_graph(retriever, mcp_client).compile(checkpointer=InMemorySaver())


def graph_mermaid() -> str:
    """Mermaid source for the graph, for docs and the UI trace panel."""
    return build_graph().compile().get_graph().draw_mermaid()
