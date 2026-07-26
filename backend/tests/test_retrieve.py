"""Tests for fusion, reranking, compression and the retriever."""

from __future__ import annotations

import pytest
from app.models.schemas import Chunk, RetrievalStrategy, RetrievedChunk
from app.rag.retrieve import Retriever, compress_context, reciprocal_rank_fusion


def _chunk(cid: str, text: str = "some text") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=f"doc-{cid}",
        filename=f"{cid}.pdf",
        title=cid,
        text=text,
        parent_text=text,
        chunk_index=0,
    )


class TestReciprocalRankFusion:
    def test_rewards_agreement_across_lists(self) -> None:
        a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
        # `b` is mid-ranked in both lists; `a` and `c` are top of only one each.
        fused = reciprocal_rank_fusion([[(a, 9.0), (b, 8.0)], [(c, 9.0), (b, 8.0)]])
        ids = [ch.chunk_id for ch, _ in fused]
        assert ids[0] == "b"

    def test_single_list_preserves_order(self) -> None:
        a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
        fused = reciprocal_rank_fusion([[(a, 3.0), (b, 2.0), (c, 1.0)]])
        assert [ch.chunk_id for ch, _ in fused] == ["a", "b", "c"]

    def test_deduplicates(self) -> None:
        a = _chunk("a")
        fused = reciprocal_rank_fusion([[(a, 1.0)], [(a, 1.0)], [(a, 1.0)]])
        assert len(fused) == 1

    def test_empty_input(self) -> None:
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[], []]) == []

    def test_k_dampens_rank_influence(self) -> None:
        a, b = _chunk("a"), _chunk("b")
        results = [[(a, 1.0), (b, 0.5)]]
        small_k = reciprocal_rank_fusion(results, k=1)
        large_k = reciprocal_rank_fusion(results, k=1000)
        gap_small = small_k[0][1] - small_k[1][1]
        gap_large = large_k[0][1] - large_k[1][1]
        assert gap_small > gap_large


class TestCompressContext:
    def test_drops_irrelevant_sentences(self, fake_embedder) -> None:
        chunk = _chunk("a")
        chunk.parent_text = (
            "Chest pain may signal a cardiac event. "
            "The building was constructed in 1974. "
            "Seek emergency care for crushing chest pain. "
            "Parking is available on the north side. "
            "Cardiac risk rises with age."
        )
        original_len = len(chunk.parent_text)
        result = compress_context(
            "chest pain cardiac emergency",
            [RetrievedChunk(chunk=chunk, score=1.0)],
            fake_embedder,
            keep_ratio=0.6,
        )
        assert len(result[0].chunk.parent_text) < original_len

    def test_short_passages_untouched(self, fake_embedder) -> None:
        chunk = _chunk("a")
        chunk.parent_text = "Only one sentence here."
        original = chunk.parent_text
        result = compress_context("query", [RetrievedChunk(chunk=chunk, score=1.0)], fake_embedder)
        assert result[0].chunk.parent_text == original

    def test_empty_input(self, fake_embedder) -> None:
        assert compress_context("q", [], fake_embedder) == []


class TestRetriever:
    @pytest.mark.asyncio
    async def test_hybrid_returns_results(self, fake_store, fake_embedder, fake_reranker) -> None:
        r = Retriever(store=fake_store, embedder=fake_embedder, reranker=fake_reranker)
        results = await r.hybrid("back pain")
        assert len(results) == 3
        assert all(x.strategy is RetrievalStrategy.HYBRID for x in results)

    @pytest.mark.asyncio
    async def test_doc_filter_narrows(self, fake_store, fake_embedder, fake_reranker) -> None:
        r = Retriever(store=fake_store, embedder=fake_embedder, reranker=fake_reranker)
        results = await r.hybrid("pain", doc_filter=["backPain.pdf"])
        assert len(results) == 1
        assert results[0].chunk.filename == "backPain.pdf"

    @pytest.mark.asyncio
    async def test_multi_query_fuses(self, fake_store, fake_embedder, fake_reranker) -> None:
        r = Retriever(store=fake_store, embedder=fake_embedder, reranker=fake_reranker)
        results = await r.multi_query(["back pain", "lumbar ache", "spine discomfort"])
        assert results
        assert all(x.strategy is RetrievalStrategy.MULTI_QUERY for x in results)
        # Fusion must dedupe rather than return 3x the chunks.
        assert len({x.chunk.chunk_id for x in results}) == len(results)

    @pytest.mark.asyncio
    async def test_multi_query_empty(self, fake_store, fake_embedder, fake_reranker) -> None:
        r = Retriever(store=fake_store, embedder=fake_embedder, reranker=fake_reranker)
        assert await r.multi_query([]) == []

    @pytest.mark.asyncio
    async def test_hyde_marks_strategy(self, fake_store, fake_embedder, fake_reranker) -> None:
        r = Retriever(store=fake_store, embedder=fake_embedder, reranker=fake_reranker)
        results = await r.hyde("Back pain is typically mechanical and self-limiting.")
        assert all(x.strategy is RetrievalStrategy.HYDE for x in results)

    @pytest.mark.asyncio
    async def test_search_reranks_and_truncates(
        self, fake_store, fake_embedder, fake_reranker
    ) -> None:
        r = Retriever(store=fake_store, embedder=fake_embedder, reranker=fake_reranker)
        results = await r.search("persistent cough tuberculosis", top_n=2)
        assert len(results) <= 2
        assert all(x.rerank_score is not None for x in results)

    @pytest.mark.asyncio
    async def test_search_without_rerank_keeps_scores_raw(
        self, fake_store, fake_embedder, fake_reranker
    ) -> None:
        r = Retriever(store=fake_store, embedder=fake_embedder, reranker=fake_reranker)
        results = await r.search("cough", rerank=False)
        assert all(x.rerank_score is None for x in results)


class TestRetrievedChunk:
    def test_effective_score_prefers_rerank(self) -> None:
        rc = RetrievedChunk(chunk=_chunk("a"), score=0.2, rerank_score=0.9)
        assert rc.effective_score == 0.9

    def test_effective_score_falls_back(self) -> None:
        rc = RetrievedChunk(chunk=_chunk("a"), score=0.2)
        assert rc.effective_score == 0.2
