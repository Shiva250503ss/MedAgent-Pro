"""Tests for individual graph nodes, with the LLM mocked.

Nodes are exercised in isolation so a failure points at one node rather than
"the agent". No live Ollama, Qdrant or model downloads.
"""

from __future__ import annotations

import pytest
from app.agent import nodes
from app.agent.safety import RiskCategory
from app.agent.state import (
    BatchRelevanceGrades,
    ComplexityDecision,
    FaithfulnessCheck,
    FaithfulnessVerdict,
    QueryComplexity,
    QueryVariants,
    Route,
    RouteDecision,
    initial_state,
)
from app.models.schemas import Chunk, RetrievalStrategy, RetrievedChunk


def _retrieved(cid: str, text: str = "relevant medical text", score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=cid,
            doc_id=f"doc-{cid}",
            filename=f"{cid}.pdf",
            title=cid,
            text=text,
            parent_text=f"{text} Extra surrounding sentences for the section body.",
            chunk_index=0,
            page_start=1,
            page_end=1,
        ),
        score=score,
        rerank_score=score,
    )


# `patch_structured` and `patch_text` live in conftest.py -- the MCP tests
# drive graph nodes too.


class TestRouter:
    @pytest.mark.asyncio
    async def test_deterministic_high_risk_short_circuits(self, patch_structured) -> None:
        """Pattern match must not consult the LLM at all."""
        state = initial_state("How much ibuprofen should I take?", "s1")
        result = await nodes.router(state)

        assert result["route"] is Route.HIGH_RISK
        assert result["risk_category"] is RiskCategory.DOSAGE
        assert result["trace"][0].data["source"] == "deterministic"

    @pytest.mark.asyncio
    async def test_llm_classifies_in_scope(self, patch_structured) -> None:
        patch_structured["RouteDecision"] = [
            RouteDecision(route=Route.IN_SCOPE, reason="medical question")
        ]
        state = initial_state("What is tuberculosis?", "s1")
        result = await nodes.router(state)

        assert result["route"] is Route.IN_SCOPE
        assert result["trace"][0].data["source"] == "llm"

    @pytest.mark.asyncio
    async def test_llm_classifies_out_of_scope(self, patch_structured) -> None:
        patch_structured["RouteDecision"] = [
            RouteDecision(route=Route.OUT_OF_SCOPE, reason="not medical")
        ]
        result = await nodes.router(initial_state("Who is the CEO of Amazon?", "s1"))
        assert result["route"] is Route.OUT_OF_SCOPE

    @pytest.mark.asyncio
    async def test_classification_failure_defaults_to_high_risk(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A broken classifier must fail closed, not answer blindly."""

        async def failing(schema, system, human, **kwargs):
            return kwargs["fallback"]

        monkeypatch.setattr(nodes, "structured_call", failing)
        result = await nodes.router(initial_state("something ambiguous", "s1"))
        assert result["route"] is Route.HIGH_RISK

    def test_route_selector(self) -> None:
        assert nodes.route_selector({"route": Route.HIGH_RISK}) == "high_risk"
        assert nodes.route_selector({"route": Route.OUT_OF_SCOPE}) == "out_of_scope"
        assert nodes.route_selector({"route": Route.IN_SCOPE}) == "in_scope"


class TestSafetyGuardrail:
    @pytest.mark.asyncio
    async def test_produces_deferral_without_generating(self) -> None:
        state = initial_state("How much ibuprofen?", "s1")
        state["risk_category"] = RiskCategory.DOSAGE

        result = await nodes.safety_guardrail(state)

        assert "pharmacist" in result["answer"].lower()
        assert result["citations"] == []
        assert result["faithfulness"] is FaithfulnessVerdict.SKIPPED

    @pytest.mark.asyncio
    async def test_self_harm_gets_crisis_resources(self) -> None:
        state = initial_state("I want to hurt myself", "s1")
        state["risk_category"] = RiskCategory.SELF_HARM
        result = await nodes.safety_guardrail(state)
        assert "988" in result["answer"]


class TestQueryPlanner:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("complexity", "expected"),
        [
            (QueryComplexity.SIMPLE, RetrievalStrategy.HYBRID),
            (QueryComplexity.AMBIGUOUS, RetrievalStrategy.HYDE),
            (QueryComplexity.COMPLEX, RetrievalStrategy.MULTI_QUERY),
        ],
    )
    async def test_maps_complexity_to_strategy(
        self, patch_structured, complexity, expected
    ) -> None:
        patch_structured["ComplexityDecision"] = [
            ComplexityDecision(complexity=complexity, reason="x")
        ]
        result = await nodes.query_planner(initial_state("q", "s1"))
        assert result["strategy"] is expected

    @pytest.mark.asyncio
    async def test_after_rewrite_skips_llm_and_broadens(self, patch_structured) -> None:
        state = initial_state("q", "s1")
        state["rewrite_count"] = 1
        result = await nodes.query_planner(state)
        # No queued ComplexityDecision -- proves no LLM call was made.
        assert result["strategy"] is RetrievalStrategy.MULTI_QUERY


class TestGrading:
    @pytest.mark.asyncio
    async def test_low_rerank_scores_rejected_without_llm(self, patch_structured) -> None:
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a", score=0.001), _retrieved("b", score=0.002)]

        result = await nodes.grade_documents(state)

        assert result["grades"] == [False, False]
        assert result["trace"][-1].data["llm_calls"] == 0

    @pytest.mark.asyncio
    async def test_grades_survivors_in_one_batched_call(self, patch_structured) -> None:
        patch_structured["BatchRelevanceGrades"] = [BatchRelevanceGrades(relevant_passages=[1])]
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a", score=0.9), _retrieved("b", score=0.8)]

        result = await nodes.grade_documents(state)

        assert result["grades"] == [True, False]
        # One call, not one per passage.
        assert result["trace"][-1].data["llm_calls"] == 1

    @pytest.mark.asyncio
    async def test_batch_indices_map_past_prefiltered_passages(self, patch_structured) -> None:
        """Indices are relative to the graded subset, not the original list."""
        patch_structured["BatchRelevanceGrades"] = [BatchRelevanceGrades(relevant_passages=[2])]
        state = initial_state("q", "s1")
        state["retrieved"] = [
            _retrieved("low", score=0.001),  # pre-filtered out
            _retrieved("a", score=0.9),  # graded #1
            _retrieved("b", score=0.8),  # graded #2  <- the relevant one
        ]

        result = await nodes.grade_documents(state)

        assert result["grades"] == [False, False, True]

    @pytest.mark.asyncio
    async def test_out_of_range_indices_ignored(self, patch_structured) -> None:
        """A model that invents passage numbers must not corrupt the grades."""
        patch_structured["BatchRelevanceGrades"] = [
            BatchRelevanceGrades(relevant_passages=[1, 7, 99, -3, 0])
        ]
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a", score=0.9), _retrieved("b", score=0.8)]

        result = await nodes.grade_documents(state)

        assert result["grades"] == [True, False]

    @pytest.mark.asyncio
    async def test_empty_batch_result_rejects_all(self, patch_structured) -> None:
        patch_structured["BatchRelevanceGrades"] = [BatchRelevanceGrades(relevant_passages=[])]
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a", score=0.9)]

        result = await nodes.grade_documents(state)

        assert result["grades"] == [False]

    @pytest.mark.asyncio
    async def test_empty_retrieval(self, patch_structured) -> None:
        result = await nodes.grade_documents(initial_state("q", "s1"))
        assert result["grades"] == []

    def test_grade_selector_generates_when_relevant(self) -> None:
        assert nodes.grade_selector({"grades": [False, True]}) == "generate"

    def test_grade_selector_rewrites_when_none_relevant(self) -> None:
        assert nodes.grade_selector({"grades": [False], "rewrite_count": 0}) == "rewrite"

    def test_grade_selector_gives_up_after_retries(self) -> None:
        assert nodes.grade_selector({"grades": [False], "rewrite_count": 2}) == "give_up"


class TestGenerate:
    @pytest.mark.asyncio
    async def test_refuses_without_context(self, patch_text) -> None:
        result = await nodes.generate(initial_state("q", "s1"))
        assert result["low_confidence"] is True
        assert "couldn't find" in result["answer"].lower()

    @pytest.mark.asyncio
    async def test_numbers_passages_for_citation(self, patch_text) -> None:
        calls, _ = patch_text
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a"), _retrieved("b")]

        await nodes.generate(state)

        _system, human = calls[-1]
        assert "[1]" in human and "[2]" in human

    @pytest.mark.asyncio
    async def test_regeneration_adds_strict_instruction(self, patch_text) -> None:
        calls, _ = patch_text
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a")]
        state["unsupported_claims"] = ["claim X is not in the sources"]

        result = await nodes.generate(state)

        system, _human = calls[-1]
        assert "claim X" in system
        assert result["regenerate_count"] == 1


class TestFalseFlagFilter:
    """The filter that stops grounded answers reading as low-confidence."""

    def test_boilerplate_advice_is_dropped(self, fake_embedder) -> None:
        claims = [
            "consult your doctor if this continues",
            "Please speak to a pharmacist",
            "seek emergency care immediately",
            "If symptoms persist, see a clinician",
        ]
        kept, dropped = nodes._filter_false_flags(claims, [_retrieved("a")], fake_embedder)
        assert kept == []
        assert len(dropped) == 4

    def test_paraphrase_of_context_is_dropped(self, monkeypatch) -> None:
        """A claim matching context closely is a paraphrase, not a fabrication."""
        monkeypatch.setattr("app.config.settings.faithfulness_paraphrase_similarity", 0.5)

        class HighSim:
            """Embedder whose vectors are all identical -> similarity 1.0."""

            def embed_documents(self, texts):
                from app.rag.embeddings import EmbeddingResult

                return [EmbeddingResult(dense=[1.0, 0.0, 0.0]) for _ in texts]

            def embed_query(self, text):
                from app.rag.embeddings import EmbeddingResult

                return EmbeddingResult(dense=[1.0, 0.0, 0.0])

        kept, dropped = nodes._filter_false_flags(["some claim"], [_retrieved("a")], HighSim())
        assert kept == []
        assert dropped == ["some claim"]

    def test_dissimilar_claim_is_kept(self, monkeypatch) -> None:
        monkeypatch.setattr("app.config.settings.faithfulness_paraphrase_similarity", 0.9)

        class LowSim:
            def embed_documents(self, texts):
                from app.rag.embeddings import EmbeddingResult

                return [EmbeddingResult(dense=[1.0, 0.0, 0.0]) for _ in texts]

            def embed_query(self, text):
                from app.rag.embeddings import EmbeddingResult

                return EmbeddingResult(dense=[0.0, 1.0, 0.0])  # orthogonal

        kept, dropped = nodes._filter_false_flags(
            ["a fabricated claim"], [_retrieved("a")], LowSim()
        )
        assert kept == ["a fabricated claim"]
        assert dropped == []

    def test_empty_claims(self, fake_embedder) -> None:
        assert nodes._filter_false_flags([], [_retrieved("a")], fake_embedder) == ([], [])

    def test_no_context_keeps_claims(self, fake_embedder) -> None:
        """With nothing to compare against, do not silently exonerate claims."""
        kept, dropped = nodes._filter_false_flags(["claim"], [], fake_embedder)
        assert kept == ["claim"]


class TestFaithfulness:
    @pytest.mark.asyncio
    async def test_supported_answer_is_confident(self, patch_structured) -> None:
        patch_structured["FaithfulnessCheck"] = [
            FaithfulnessCheck(verdict=FaithfulnessVerdict.SUPPORTED, unsupported_claims=[])
        ]
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a")]
        state["answer"] = "An answer."

        result = await nodes.verify_faithfulness(state)

        assert result["faithfulness"] is FaithfulnessVerdict.SUPPORTED
        assert not result.get("low_confidence")

    @pytest.mark.asyncio
    async def test_supported_with_real_claims_is_downgraded(
        self, patch_structured, monkeypatch
    ) -> None:
        """Contradictory verdict must not ship as fully grounded."""
        monkeypatch.setattr(nodes, "_filter_false_flags", lambda claims, chunks, emb: (claims, []))
        patch_structured["FaithfulnessCheck"] = [
            FaithfulnessCheck(
                verdict=FaithfulnessVerdict.SUPPORTED,
                unsupported_claims=["TB is cured by sunlight"],
            )
        ]
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a")]
        state["answer"] = "An answer."

        result = await nodes.verify_faithfulness(state)

        assert result["faithfulness"] is FaithfulnessVerdict.PARTIAL
        assert result["low_confidence"] is True

    @pytest.mark.asyncio
    async def test_partial_upgraded_when_all_flags_were_false(
        self, patch_structured, monkeypatch
    ) -> None:
        """If every flag was a paraphrase, "partial" had no basis.

        Without this a well-grounded answer reads as low-confidence forever and
        the confidence signal stops meaning anything.
        """
        monkeypatch.setattr(nodes, "_filter_false_flags", lambda claims, chunks, emb: ([], claims))
        patch_structured["FaithfulnessCheck"] = [
            FaithfulnessCheck(
                verdict=FaithfulnessVerdict.PARTIAL,
                unsupported_claims=["a faithful paraphrase"],
            )
        ]
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a")]
        state["answer"] = "An answer."

        result = await nodes.verify_faithfulness(state)

        assert result["faithfulness"] is FaithfulnessVerdict.SUPPORTED
        assert result["unsupported_claims"] == []
        assert not result.get("low_confidence")

    @pytest.mark.asyncio
    async def test_skipped_without_answer(self, patch_structured) -> None:
        result = await nodes.verify_faithfulness(initial_state("q", "s1"))
        assert result["faithfulness"] is FaithfulnessVerdict.SKIPPED

    def test_selector_regenerates_once_on_unsupported(self) -> None:
        state = {"faithfulness": FaithfulnessVerdict.UNSUPPORTED, "regenerate_count": 0}
        assert nodes.faithfulness_selector(state) == "regenerate"

    def test_selector_stops_after_one_retry(self) -> None:
        state = {"faithfulness": FaithfulnessVerdict.UNSUPPORTED, "regenerate_count": 1}
        assert nodes.faithfulness_selector(state) == "cite"

    def test_selector_cites_when_supported(self) -> None:
        state = {"faithfulness": FaithfulnessVerdict.SUPPORTED, "regenerate_count": 0}
        assert nodes.faithfulness_selector(state) == "cite"


class TestCitations:
    @pytest.mark.asyncio
    async def test_markers_are_one_indexed_and_ordered(self) -> None:
        state = initial_state("q", "s1")
        state["retrieved"] = [_retrieved("a"), _retrieved("b"), _retrieved("c")]

        result = await nodes.add_citations(state)

        assert [c.marker for c in result["citations"]] == [1, 2, 3]
        assert result["citations"][0].filename == "a.pdf"

    @pytest.mark.asyncio
    async def test_no_context_no_citations(self) -> None:
        result = await nodes.add_citations(initial_state("q", "s1"))
        assert result["citations"] == []


class TestRewrite:
    @pytest.mark.asyncio
    async def test_replaces_question_and_counts(self, patch_text) -> None:
        _calls, reply = patch_text
        reply["value"] = '"abdominal pain causes"'
        state = initial_state("tummy ache", "s1")

        result = await nodes.rewrite_query(state)

        assert result["question"] == "abdominal pain causes"
        assert result["rewrite_count"] == 1
        # The original must survive for the final answer prompt.
        assert result["original_question"] == "tummy ache"


class TestRetrieveStrategies:
    @pytest.mark.asyncio
    async def test_multi_query_includes_original(
        self, patch_structured, patch_text, fake_store, fake_embedder, fake_reranker
    ) -> None:
        from app.rag.retrieve import Retriever

        patch_structured["QueryVariants"] = [
            QueryVariants(queries=["variant one", "variant two", "variant three"])
        ]
        retriever = Retriever(store=fake_store, embedder=fake_embedder, reranker=fake_reranker)
        node = nodes.make_retrieve(retriever)

        state = initial_state("original question", "s1")
        state["strategy"] = RetrievalStrategy.MULTI_QUERY
        result = await node(state)

        assert result["retrieved"]
        assert "multi_query" in result["trace"][-1].detail
