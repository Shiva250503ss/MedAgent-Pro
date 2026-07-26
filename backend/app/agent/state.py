"""Agent graph state and its typed sub-models."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, TypedDict

from pydantic import BaseModel, Field

from app.agent.safety import RiskCategory
from app.models.schemas import RetrievalStrategy, RetrievedChunk


class Route(StrEnum):
    """Where the router sends a query."""

    IN_SCOPE = "in_scope"
    OUT_OF_SCOPE = "out_of_scope"
    HIGH_RISK = "high_risk"


class QueryComplexity(StrEnum):
    """Drives which retrieval strategy the planner selects."""

    SIMPLE = "simple"
    AMBIGUOUS = "ambiguous"
    COMPLEX = "complex"


class FaithfulnessVerdict(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    SKIPPED = "skipped"


# ------------------------------------------------------------ LLM I/O schemas
class RouteDecision(BaseModel):
    """Router classification."""

    route: Route = Field(description="in_scope, out_of_scope, or high_risk")
    reason: str = Field(default="", description="one short sentence of justification")


class ComplexityDecision(BaseModel):
    complexity: QueryComplexity = Field(description="simple, ambiguous, or complex")
    reason: str = Field(default="")


class RelevanceGrade(BaseModel):
    relevant: bool = Field(description="true if the passage helps answer the question")


class BatchRelevanceGrades(BaseModel):
    """Relevance for several passages in one call.

    Returns the 1-based numbers of the relevant passages rather than a parallel
    list of booleans: a model that drops or adds an entry would silently
    mis-grade every passage after the gap, whereas a stray index is harmless.
    """

    relevant_passages: list[int] = Field(
        default_factory=list,
        description="1-based numbers of passages that help answer the question",
    )


class FaithfulnessCheck(BaseModel):
    verdict: FaithfulnessVerdict = Field(description="supported, partial, or unsupported")
    unsupported_claims: list[str] = Field(
        default_factory=list, description="claims not backed by the context"
    )


class QueryVariants(BaseModel):
    queries: list[str] = Field(description="alternative phrasings of the question")


# --------------------------------------------------------------------- trace
class TraceEvent(BaseModel):
    """One node execution, surfaced in the UI's trace panel.

    The point of the product is that its reasoning is inspectable, so the trace
    is first-class state rather than log output.
    """

    node: str
    detail: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Citation(BaseModel):
    """A numbered source backing part of the answer."""

    marker: int
    chunk_id: str
    filename: str
    citation: str
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    text: str
    score: float = 0.0


# --------------------------------------------------------------------- state
class AgentState(TypedDict, total=False):
    """State threaded through the graph.

    ``total=False`` because nodes populate fields progressively; only
    ``question``/``original_question``/``session_id`` are set at entry.
    """

    # input
    question: str  # mutated by rewrite_query
    original_question: str  # never mutated -- what the user actually asked
    session_id: str

    # routing
    route: Route
    route_reason: str
    risk_category: RiskCategory

    # planning + retrieval
    complexity: QueryComplexity
    strategy: RetrievalStrategy
    retrieved: list[RetrievedChunk]
    grades: list[bool]
    rewrite_count: int

    # generation
    answer: str
    faithfulness: FaithfulnessVerdict
    unsupported_claims: list[str]
    citations: list[Citation]
    low_confidence: bool
    regenerate_count: int

    # observability
    trace: list[TraceEvent]
    error: str | None


def initial_state(question: str, session_id: str) -> AgentState:
    """Build the entry state for a turn."""
    return AgentState(
        question=question,
        original_question=question,
        session_id=session_id,
        rewrite_count=0,
        retrieved=[],
        grades=[],
        citations=[],
        trace=[],
        low_confidence=False,
        error=None,
    )
