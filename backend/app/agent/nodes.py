"""Graph node implementations.

Every node takes and returns :class:`AgentState`. Nodes are individually
testable with a mocked LLM -- none of them reach into module globals for
their collaborators beyond the retriever singleton.
"""

from __future__ import annotations

import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from app.agent import prompts
from app.agent.safety import RiskCategory, deferral_response, deterministic_risk_check
from app.agent.state import (
    AgentState,
    BatchRelevanceGrades,
    Citation,
    ComplexityDecision,
    FaithfulnessCheck,
    FaithfulnessVerdict,
    QueryComplexity,
    QueryVariants,
    Route,
    RouteDecision,
    TraceEvent,
)
from app.config import settings
from app.llm import structured_call, text_call
from app.logging_config import get_logger
from app.mcp_client import MCPClient, get_mcp_client
from app.models.schemas import RetrievalStrategy, RetrievedChunk
from app.rag.chunking import split_sentences
from app.rag.embeddings import BGEM3Embedder, get_embedder
from app.rag.retrieve import Retriever, compress_context, get_retriever

logger = get_logger(__name__)

# Rerank scores below this are treated as "nothing useful found". Calibrated
# from measurements on the real corpus: on-topic hits score ~0.7-0.99 while
# off-topic queries land at ~0.002-0.009, so the gap is wide and this
# threshold sits comfortably inside it.
RELEVANCE_FLOOR = 0.05


def _trace(state: AgentState, node: str, detail: str, started: float, **data: Any) -> None:
    """Append a trace event, mutating state in place."""
    state.setdefault("trace", []).append(
        TraceEvent(
            node=node,
            detail=detail,
            data=data,
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    )


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Number the passages so the model can cite them as [n]."""
    parts = []
    for i, r in enumerate(chunks, start=1):
        body = r.chunk.parent_text or r.chunk.text
        parts.append(f"[{i}] (source: {r.chunk.citation_label()})\n{body}")
    return "\n\n".join(parts)


# ------------------------------------------------------------------ router
async def router(state: AgentState) -> AgentState:
    """Classify in-scope / out-of-scope / high-risk.

    The deterministic check runs first and short-circuits: if patterns say the
    query is high risk, no LLM opinion can override it.
    """
    started = time.perf_counter()
    question = state["question"]

    assessment = deterministic_risk_check(question)
    if assessment.is_high_risk:
        state["route"] = Route.HIGH_RISK
        state["risk_category"] = assessment.category
        state["route_reason"] = f"pattern match: {assessment.category.value}"
        _trace(
            state,
            "router",
            f"high_risk ({assessment.category.value}) via deterministic pattern",
            started,
            route=Route.HIGH_RISK.value,
            category=assessment.category.value,
            source="deterministic",
            matched=assessment.matched,
        )
        logger.info("router_high_risk_pattern", category=assessment.category.value)
        return state

    decision = await structured_call(
        RouteDecision,
        prompts.ROUTER_SYSTEM,
        prompts.ROUTER_HUMAN.format(question=question),
        # If classification fails we must not default to answering a medical
        # question we failed to understand.
        fallback=RouteDecision(route=Route.HIGH_RISK, reason="classification failed"),
    )

    state["route"] = decision.route
    state["route_reason"] = decision.reason
    state["risk_category"] = (
        RiskCategory.NONE if decision.route is not Route.HIGH_RISK else RiskCategory.NONE
    )
    _trace(
        state,
        "router",
        f"{decision.route.value}: {decision.reason}",
        started,
        route=decision.route.value,
        source="llm",
    )
    return state


def route_selector(state: AgentState) -> str:
    """Conditional edge out of the router."""
    route = state.get("route", Route.IN_SCOPE)
    if route is Route.HIGH_RISK:
        return "high_risk"
    if route is Route.OUT_OF_SCOPE:
        return "out_of_scope"
    return "in_scope"


# -------------------------------------------------------- safety guardrail
async def safety_guardrail(state: AgentState) -> AgentState:
    """Terminal node for high-risk queries. Never invokes the generator."""
    started = time.perf_counter()
    category = state.get("risk_category", RiskCategory.NONE)
    if category is RiskCategory.NONE:
        # Routed here by the LLM without a specific category.
        category = (
            RiskCategory.EMERGENCY
            if "emergency" in state.get("route_reason", "").lower()
            else RiskCategory.NONE
        )

    state["answer"] = deferral_response(category)
    state["citations"] = []
    state["faithfulness"] = FaithfulnessVerdict.SKIPPED
    _trace(
        state,
        "safety_guardrail",
        f"deferred ({category.value or 'generic'}) without generation",
        started,
        category=category.value,
    )
    logger.info("safety_deferral", category=category.value)
    return state


# ------------------------------------------------------------ web fallback
def make_web_fallback(
    client: MCPClient | None = None,
) -> Callable[[AgentState], Awaitable[AgentState]]:
    """Build the out-of-scope node, backed by the web-search MCP server."""

    async def web_fallback(state: AgentState) -> AgentState:
        """Answer an out-of-scope question from web search, not the medical model.

        Deliberately never touches the medical corpus or presents the result as
        medical information -- the whole point of this branch is that the
        question fell outside what the curated corpus can answer.
        """
        started = time.perf_counter()
        mcp = client or get_mcp_client()
        question = state.get("original_question", state["question"])

        state["faithfulness"] = FaithfulnessVerdict.SKIPPED

        if not mcp.has_tool("web_search"):
            state["answer"] = prompts.OUT_OF_SCOPE_NO_TOOL
            state["citations"] = []
            _trace(state, "web_fallback", "no web_search tool available", started)
            return state

        result = await mcp.call("web_search", query=question, max_results=5)
        if "error" in result or not result.get("results"):
            state["answer"] = prompts.OUT_OF_SCOPE_NO_TOOL
            state["citations"] = []
            _trace(
                state,
                "web_fallback",
                f"web search unavailable: {result.get('error', 'no results')}",
                started,
            )
            return state

        hits = result["results"]
        formatted = "\n\n".join(
            f"[{i}] {h.get('title', '')}\n{h.get('url', '')}\n{h.get('snippet', '')}"
            for i, h in enumerate(hits, start=1)
        )

        answer = await text_call(
            prompts.WEB_ANSWER_SYSTEM,
            prompts.WEB_ANSWER_HUMAN.format(question=question, results=formatted),
            temperature=0.2,
        )

        state["answer"] = answer.strip()
        state["citations"] = [
            Citation(
                marker=i,
                chunk_id=f"web-{i}",
                filename=h.get("url", ""),
                citation=h.get("title") or h.get("url", ""),
                text=h.get("snippet", ""),
                score=float(h.get("score") or 0.0),
            )
            for i, h in enumerate(hits, start=1)
        ]
        _trace(
            state,
            "web_fallback",
            f"answered from {result.get('provider', 'web')} ({len(hits)} results)",
            started,
            provider=result.get("provider"),
            results=len(hits),
        )
        return state

    return web_fallback


# ----------------------------------------------------------- query planner
async def query_planner(state: AgentState) -> AgentState:
    """Pick a retrieval strategy from the shape of the question."""
    started = time.perf_counter()

    # A rewrite already means plain retrieval underperformed, so don't spend
    # another classification call -- go straight to the broadest strategy.
    if state.get("rewrite_count", 0) > 0:
        state["strategy"] = RetrievalStrategy.MULTI_QUERY
        state["complexity"] = QueryComplexity.AMBIGUOUS
        _trace(
            state,
            "query_planner",
            "post-rewrite: multi_query",
            started,
            strategy=RetrievalStrategy.MULTI_QUERY.value,
        )
        return state

    decision = await structured_call(
        ComplexityDecision,
        prompts.PLANNER_SYSTEM,
        prompts.PLANNER_HUMAN.format(question=state["question"]),
        fallback=ComplexityDecision(complexity=QueryComplexity.SIMPLE, reason="default"),
    )

    strategy = {
        QueryComplexity.SIMPLE: RetrievalStrategy.HYBRID,
        QueryComplexity.AMBIGUOUS: RetrievalStrategy.HYDE,
        QueryComplexity.COMPLEX: RetrievalStrategy.MULTI_QUERY,
    }[decision.complexity]

    state["complexity"] = decision.complexity
    state["strategy"] = strategy
    _trace(
        state,
        "query_planner",
        f"{decision.complexity.value} -> {strategy.value}",
        started,
        complexity=decision.complexity.value,
        strategy=strategy.value,
    )
    return state


# ---------------------------------------------------------------- retrieve
def make_retrieve(
    retriever: Retriever | None = None,
) -> Callable[[AgentState], Awaitable[AgentState]]:
    """Build the retrieve node bound to a retriever (injectable for tests)."""

    async def retrieve(state: AgentState) -> AgentState:
        started = time.perf_counter()
        r = retriever or get_retriever()
        question = state["question"]
        strategy = state.get("strategy", RetrievalStrategy.HYBRID)

        if strategy is RetrievalStrategy.HYDE:
            hypothetical = await text_call(
                prompts.HYDE_SYSTEM,
                prompts.HYDE_HUMAN.format(question=question),
                temperature=0.3,
            )
            results = await r.hyde(hypothetical, top_k=settings.retrieval_top_k)
            detail = "hyde: retrieved against hypothetical answer"

        elif strategy is RetrievalStrategy.MULTI_QUERY:
            variants = await structured_call(
                QueryVariants,
                prompts.MULTI_QUERY_SYSTEM,
                prompts.MULTI_QUERY_HUMAN.format(question=question),
                fallback=QueryVariants(queries=[question]),
            )
            queries = [question, *variants.queries][:4]
            results = await r.multi_query(queries, top_k=settings.retrieval_top_k)
            detail = f"multi_query: fused {len(queries)} queries"

        else:
            results = await r.hybrid(question, top_k=settings.retrieval_top_k)
            detail = "hybrid: dense + sparse, RRF-fused"

        state["retrieved"] = results
        _trace(
            state,
            "retrieve",
            f"{detail} -> {len(results)} candidates",
            started,
            strategy=strategy.value,
            count=len(results),
        )
        return state

    return retrieve


# ------------------------------------------------------------------ rerank
def make_rerank(
    retriever: Retriever | None = None,
) -> Callable[[AgentState], Awaitable[AgentState]]:
    """Build the rerank node."""

    async def rerank(state: AgentState) -> AgentState:
        started = time.perf_counter()
        r = retriever or get_retriever()
        candidates = state.get("retrieved", [])

        if not candidates:
            _trace(state, "rerank", "no candidates to rerank", started, count=0)
            return state

        top = r.rerank(state["question"], candidates, top_n=settings.rerank_top_n)
        state["retrieved"] = top
        best = max((c.rerank_score or 0.0) for c in top) if top else 0.0
        _trace(
            state,
            "rerank",
            f"kept {len(top)}, best score {best:.4f}",
            started,
            kept=len(top),
            best_score=round(best, 4),
        )
        return state

    return rerank


# ------------------------------------------------------------------- grade
async def grade_documents(state: AgentState) -> AgentState:
    """Decide which retrieved passages are actually relevant.

    Two cost controls, because this used to dominate latency:

    1. The reranker score pre-filters. Anything below :data:`RELEVANCE_FLOOR` is
       rejected without asking the LLM at all -- the measured score gap between
       on- and off-topic passages makes that safe.
    2. Survivors are graded in a *single* batched call rather than one call
       each. Grading five passages separately cost ~22s; batching is ~1/5 of
       that for the same decision.
    """
    started = time.perf_counter()
    candidates = state.get("retrieved", [])

    if not candidates:
        state["grades"] = []
        _trace(state, "grade", "nothing retrieved", started, relevant=0)
        return state

    grades = [False] * len(candidates)
    to_grade: list[int] = []
    for i, c in enumerate(candidates):
        score = c.rerank_score
        if score is not None and score < RELEVANCE_FLOOR:
            continue
        to_grade.append(i)

    llm_calls = 0
    if to_grade:
        passages = "\n\n".join(
            f"[{n}] {(candidates[i].chunk.parent_text or candidates[i].chunk.text)[:1500]}"
            for n, i in enumerate(to_grade, start=1)
        )
        result = await structured_call(
            BatchRelevanceGrades,
            prompts.BATCH_GRADER_SYSTEM,
            prompts.BATCH_GRADER_HUMAN.format(question=state["question"], passages=passages),
            # A failed grade must not silently admit passages.
            fallback=BatchRelevanceGrades(relevant_passages=[]),
        )
        llm_calls = 1

        for n in result.relevant_passages:
            # Ignore out-of-range numbers rather than trusting the model's arithmetic.
            if 1 <= n <= len(to_grade):
                grades[to_grade[n - 1]] = True

    state["grades"] = grades
    kept = sum(grades)
    _trace(
        state,
        "grade",
        f"{kept}/{len(grades)} relevant "
        f"({len(candidates) - len(to_grade)} pre-filtered, {llm_calls} LLM call)",
        started,
        relevant=kept,
        total=len(grades),
        prefiltered=len(candidates) - len(to_grade),
        llm_calls=llm_calls,
    )
    return state


def grade_selector(state: AgentState) -> str:
    """Generate if anything is relevant; otherwise rewrite, else give up."""
    if any(state.get("grades", [])):
        return "generate"
    if state.get("rewrite_count", 0) < settings.max_rewrite_retries:
        return "rewrite"
    return "give_up"


# ---------------------------------------------------------- rewrite query
async def rewrite_query(state: AgentState) -> AgentState:
    """Reformulate a question that retrieved nothing useful."""
    started = time.perf_counter()
    original = state["question"]

    rewritten = await text_call(
        prompts.REWRITER_SYSTEM,
        prompts.REWRITER_HUMAN.format(question=original),
        temperature=0.2,
    )
    rewritten = rewritten.strip().strip('"')

    state["question"] = rewritten or original
    state["rewrite_count"] = state.get("rewrite_count", 0) + 1
    _trace(
        state,
        "rewrite_query",
        f"attempt {state['rewrite_count']}: {rewritten[:80]}",
        started,
        attempt=state["rewrite_count"],
        rewritten=rewritten,
    )
    return state


# ------------------------------------------------------------- give up
async def no_answer(state: AgentState) -> AgentState:
    """Terminal node when retrieval never found anything relevant."""
    started = time.perf_counter()
    state["answer"] = prompts.NO_RELEVANT_CONTEXT
    state["citations"] = []
    state["faithfulness"] = FaithfulnessVerdict.SKIPPED
    state["low_confidence"] = True
    _trace(state, "no_answer", "no relevant context after retries", started)
    return state


# -------------------------------------------------------- compress context
async def compress_context_node(state: AgentState) -> AgentState:
    """Drop query-irrelevant sentences before generation."""
    started = time.perf_counter()
    relevant = [
        c
        for c, keep in zip(state.get("retrieved", []), state.get("grades", []), strict=False)
        if keep
    ]

    if not relevant:
        _trace(state, "compress_context", "nothing to compress", started)
        return state

    before = sum(len(c.chunk.parent_text or "") for c in relevant)
    compressed = compress_context(state["question"], relevant)
    after = sum(len(c.chunk.parent_text or "") for c in compressed)

    state["retrieved"] = compressed
    saved = 0 if before == 0 else round(100 * (before - after) / before)
    _trace(
        state,
        "compress_context",
        f"{before} -> {after} chars ({saved}% cut)",
        started,
        before=before,
        after=after,
    )
    return state


# ---------------------------------------------------------------- generate
async def generate(state: AgentState) -> AgentState:
    """Produce an answer grounded in the retained passages."""
    started = time.perf_counter()
    chunks = state.get("retrieved", [])

    if not chunks:
        state["answer"] = prompts.NO_RELEVANT_CONTEXT
        state["low_confidence"] = True
        _trace(state, "generate", "no context; refused to answer", started)
        return state

    system = prompts.GENERATOR_SYSTEM
    unsupported = state.get("unsupported_claims") or []
    if unsupported:
        system += prompts.STRICT_REGENERATE_SUFFIX.format(
            unsupported="\n".join(f"- {c}" for c in unsupported)
        )

    answer = await text_call(
        system,
        prompts.GENERATOR_HUMAN.format(
            question=state.get("original_question", state["question"]),
            context=_format_context(chunks),
        ),
        temperature=settings.llm_temperature,
    )

    state["answer"] = answer.strip()
    if unsupported:
        state["regenerate_count"] = state.get("regenerate_count", 0) + 1
    _trace(
        state,
        "generate",
        f"{len(answer)} chars from {len(chunks)} passages",
        started,
        passages=len(chunks),
        regenerated=bool(unsupported),
        chars=len(answer),
    )
    return state


# Boilerplate that is never a factual claim about the subject matter, so must
# never count as "unsupported" even if the verifier lists it.
_BOILERPLATE = re.compile(
    r"\b(consult|see|speak to|talk to|contact|seek)\b.{0,30}"
    r"\b(doctor|clinician|physician|pharmacist|professional|gp|provider|care)\b"
    r"|if symptoms (persist|worsen|continue)"
    r"|this is not medical advice"
    r"|seek (medical|emergency|urgent) (attention|help|care)",
    re.IGNORECASE,
)


def _filter_false_flags(
    claims: list[str], chunks: list[RetrievedChunk], embedder: BGEM3Embedder
) -> tuple[list[str], list[str]]:
    """Drop claims the verifier flagged that are not actually unsupported.

    An 8B verifier routinely flags faithful paraphrases, which would make every
    grounded answer read as low-confidence. Two cheap filters, no extra LLM call:

    1. Boilerplate advice ("consult your doctor") is not a factual claim.
    2. A claim closely matching some context sentence is a paraphrase, not a
       fabrication. Measured on bge-m3, paraphrases score 0.89-0.97 against
       their source while fabrications score 0.58-0.67.

    Returns ``(kept, dropped)``.
    """
    if not claims:
        return [], []

    sentences: list[str] = []
    for c in chunks:
        sentences.extend(split_sentences(c.chunk.parent_text or c.chunk.text))
    if not sentences:
        return claims, []

    import numpy as np

    sent_vecs = np.asarray([r.dense for r in embedder.embed_documents(sentences)], dtype=np.float32)
    sent_norms = np.linalg.norm(sent_vecs, axis=1)
    sent_norms[sent_norms == 0] = 1e-12

    threshold = settings.faithfulness_paraphrase_similarity
    kept: list[str] = []
    dropped: list[str] = []

    for claim in claims:
        if _BOILERPLATE.search(claim):
            dropped.append(claim)
            continue

        vec = np.asarray(embedder.embed_query(claim).dense, dtype=np.float32)
        norm = float(np.linalg.norm(vec)) or 1e-12
        best = float(np.max((sent_vecs @ vec) / (sent_norms * norm)))

        if best >= threshold:
            dropped.append(claim)
        else:
            kept.append(claim)

    return kept, dropped


# ----------------------------------------------------- verify faithfulness
async def verify_faithfulness(state: AgentState) -> AgentState:
    """Check the answer's claims against the retrieved context."""
    started = time.perf_counter()
    chunks = state.get("retrieved", [])
    answer = state.get("answer", "")

    if not chunks or not answer:
        state["faithfulness"] = FaithfulnessVerdict.SKIPPED
        _trace(state, "verify_faithfulness", "skipped (no answer or context)", started)
        return state

    check = await structured_call(
        FaithfulnessCheck,
        prompts.FAITHFULNESS_SYSTEM,
        prompts.FAITHFULNESS_HUMAN.format(context=_format_context(chunks), answer=answer),
        # If verification itself fails, flag rather than silently pass.
        fallback=FaithfulnessCheck(
            verdict=FaithfulnessVerdict.PARTIAL,
            unsupported_claims=["verification unavailable"],
        ),
    )

    # Discard flags that are really paraphrases or boilerplate before they
    # influence the verdict.
    claims, dropped = _filter_false_flags(check.unsupported_claims, chunks, get_embedder())
    if dropped:
        logger.info("faithfulness_false_flags_dropped", count=len(dropped))

    verdict = check.verdict
    if claims:
        # The model sometimes says "supported" while still listing real
        # unsupported claims. Trust the specific finding over the summary label.
        if verdict is FaithfulnessVerdict.SUPPORTED:
            logger.info("faithfulness_verdict_downgraded", claims=len(claims))
            verdict = FaithfulnessVerdict.PARTIAL
    elif verdict is FaithfulnessVerdict.PARTIAL:
        # Every flag was a false positive, so "partial" had no basis. Without
        # this, well-grounded answers permanently read as low-confidence and
        # the signal becomes meaningless.
        logger.info("faithfulness_verdict_upgraded", dropped=len(dropped))
        verdict = FaithfulnessVerdict.SUPPORTED

    state["faithfulness"] = verdict
    state["unsupported_claims"] = claims
    if verdict is not FaithfulnessVerdict.SUPPORTED:
        state["low_confidence"] = True

    _trace(
        state,
        "verify_faithfulness",
        f"{verdict.value} ({len(claims)} unsupported claims)",
        started,
        verdict=verdict.value,
        raw_verdict=check.verdict.value,
        unsupported=claims[:5],
    )
    return state


def faithfulness_selector(state: AgentState) -> str:
    """Regenerate once under stricter instructions if the answer isn't supported.

    Capped at one retry: a second failure means the context genuinely does not
    support an answer, and looping would just burn tokens. The answer still
    ships, flagged low-confidence, with its citations.
    """
    verdict = state.get("faithfulness", FaithfulnessVerdict.SKIPPED)
    if verdict is FaithfulnessVerdict.UNSUPPORTED and state.get("regenerate_count", 0) < 1:
        return "regenerate"
    return "cite"


# ------------------------------------------------------------- citations
async def add_citations(state: AgentState) -> AgentState:
    """Attach the numbered sources backing the answer."""
    started = time.perf_counter()
    chunks = state.get("retrieved", [])

    citations = [
        Citation(
            marker=i,
            chunk_id=c.chunk.chunk_id,
            filename=c.chunk.filename,
            citation=c.chunk.citation_label(),
            section=c.chunk.section,
            page_start=c.chunk.page_start,
            page_end=c.chunk.page_end,
            text=c.chunk.text,
            score=round(c.effective_score, 4),
        )
        for i, c in enumerate(chunks, start=1)
    ]

    state["citations"] = citations
    _trace(
        state, "add_citations", f"attached {len(citations)} sources", started, count=len(citations)
    )
    return state
