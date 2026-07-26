"""Retrieval and reranking.

Stage 1 exposes the hybrid path plus the cross-encoder rerank and contextual
compression steps. The agent's ``query_planner`` (Stage 2) selects between
hybrid / HyDE / multi-query by calling into this module -- the strategy plumbing
lives here so the graph nodes stay thin.
"""

from __future__ import annotations

import threading
from typing import Any

from app.config import settings
from app.logging_config import get_logger
from app.models.schemas import Chunk, RetrievalStrategy, RetrievedChunk
from app.rag.chunking import split_sentences
from app.rag.embeddings import BGEM3Embedder, get_embedder
from app.rag.store import QdrantStore, get_store

logger = get_logger(__name__)


class CrossEncoderReranker:
    """Lazy wrapper around the bge-reranker cross-encoder.

    A cross-encoder scores (query, passage) jointly rather than comparing two
    independently-computed vectors, which is markedly more accurate but far too
    slow to run over the whole corpus -- hence retrieve-then-rerank.
    """

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        self.model_name = model_name or settings.reranker_model
        self.device = device or settings.embedding_device
        self._model: Any = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            logger.info("loading_reranker", model=self.model_name, device=self.device)
            from FlagEmbedding import FlagReranker

            self._model = FlagReranker(
                self.model_name,
                use_fp16=settings.use_fp16 and self.device != "cpu",
                devices=self.device,
            )
            logger.info("reranker_loaded", model=self.model_name)
            return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score candidates against the query and return the best ``top_n``."""
        top_n = top_n or settings.rerank_top_n
        if not candidates:
            return []

        model = self._ensure_loaded()
        pairs = [[query, c.chunk.text] for c in candidates]
        scores = model.compute_score(pairs, normalize=True)

        # compute_score returns a bare float for a single pair.
        if not isinstance(scores, list):
            scores = [scores]

        for candidate, score in zip(candidates, scores, strict=True):
            candidate.rerank_score = float(score)

        ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        return ranked[:top_n]


_reranker: CrossEncoderReranker | None = None
_reranker_lock = threading.Lock()


def get_reranker() -> CrossEncoderReranker:
    """Return the process-wide reranker singleton."""
    global _reranker
    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                _reranker = CrossEncoderReranker()
    return _reranker


def reciprocal_rank_fusion(
    result_sets: list[list[tuple[Chunk, float]]],
    k: int | None = None,
) -> list[tuple[Chunk, float]]:
    """Fuse several ranked lists with RRF.

    Score for a document is ``sum(1 / (k + rank))`` across the lists it appears
    in. Rank-based rather than score-based, so result sets whose raw scores are
    on different scales can be combined without normalisation.
    """
    k = k or settings.rrf_k
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}

    for results in result_sets:
        for rank, (chunk, _score) in enumerate(results, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            chunks.setdefault(chunk.chunk_id, chunk)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(chunks[cid], score) for cid, score in ordered]


def compress_context(
    query: str,
    retrieved: list[RetrievedChunk],
    embedder: BGEM3Embedder | None = None,
    keep_ratio: float = 0.6,
    min_sentences: int = 2,
) -> list[RetrievedChunk]:
    """Drop sentences from each parent section that are irrelevant to the query.

    Extractive and embedding-based rather than LLM-based: it costs one batch of
    embeddings instead of one generation call per chunk, which matters when this
    runs on every request.
    """
    if not retrieved:
        return []

    embedder = embedder or get_embedder()
    query_vec = embedder.embed_query(query).dense

    import numpy as np

    q = np.asarray(query_vec, dtype=np.float32)
    q_norm = float(np.linalg.norm(q)) or 1e-12

    for item in retrieved:
        sentences = split_sentences(item.chunk.parent_text)
        if len(sentences) <= min_sentences:
            continue

        sent_vecs = [r.dense for r in embedder.embed_documents(sentences)]
        mat = np.asarray(sent_vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1)
        norms[norms == 0] = 1e-12
        sims = (mat @ q) / (norms * q_norm)

        keep_count = max(min_sentences, int(len(sentences) * keep_ratio))
        top_idx = sorted(np.argsort(sims)[-keep_count:])
        # Reassemble in original order so the passage still reads sequentially.
        item.chunk.parent_text = " ".join(sentences[i] for i in top_idx)

    return retrieved


class Retriever:
    """Entry point for retrieval. Owns store + embedder + reranker wiring."""

    def __init__(
        self,
        store: QdrantStore | None = None,
        embedder: BGEM3Embedder | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.store = store or get_store()
        self.embedder = embedder or get_embedder()
        self.reranker = reranker or get_reranker()

    async def hybrid(
        self,
        query: str,
        top_k: int | None = None,
        doc_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Dense + sparse retrieval, RRF-fused by Qdrant."""
        embedding = self.embedder.embed_query(query)
        raw = await self.store.hybrid_search(embedding, limit=top_k, doc_filter=doc_filter)
        return [
            RetrievedChunk(chunk=chunk, score=score, strategy=RetrievalStrategy.HYBRID)
            for chunk, score in raw
        ]

    async def multi_query(
        self,
        queries: list[str],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """RAG-Fusion: retrieve for each paraphrase, fuse the ranked lists."""
        if not queries:
            return []

        result_sets: list[list[tuple[Chunk, float]]] = []
        for q in queries:
            embedding = self.embedder.embed_query(q)
            result_sets.append(await self.store.hybrid_search(embedding, limit=top_k))

        fused = reciprocal_rank_fusion(result_sets)
        return [
            RetrievedChunk(chunk=chunk, score=score, strategy=RetrievalStrategy.MULTI_QUERY)
            for chunk, score in fused
        ]

    async def hyde(
        self,
        hypothetical_answer: str,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve against a hypothetical answer rather than the raw question.

        The caller generates the hypothetical text; embedding an answer-shaped
        string lands closer to real answer passages than a terse question does.
        """
        embedding = self.embedder.embed_query(hypothetical_answer)
        raw = await self.store.dense_search(embedding, limit=top_k)
        return [
            RetrievedChunk(chunk=chunk, score=score, strategy=RetrievalStrategy.HYDE)
            for chunk, score in raw
        ]

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        return self.reranker.rerank(query, candidates, top_n=top_n)

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        top_n: int | None = None,
        rerank: bool = True,
        compress: bool = False,
        doc_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Full Stage 1 path: hybrid retrieve -> rerank -> (optional) compress."""
        candidates = await self.hybrid(query, top_k=top_k, doc_filter=doc_filter)
        logger.info("retrieved", query_len=len(query), candidates=len(candidates))

        if rerank and candidates:
            candidates = self.rerank(query, candidates, top_n=top_n)
            logger.info("reranked", kept=len(candidates))

        if compress and candidates:
            candidates = compress_context(query, candidates, self.embedder)

        return candidates


_retriever: Retriever | None = None
_retriever_lock = threading.Lock()


def get_retriever() -> Retriever:
    """Return the process-wide retriever singleton."""
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                _retriever = Retriever()
    return _retriever
