"""Shared pytest fixtures.

Tests must not download models or reach out to live services. Anything that
would do so is faked here, so the suite runs offline and fast in CI.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Any

import pytest
from app.models.schemas import Chunk, RetrievedChunk
from app.rag.embeddings import EmbeddingResult


class FakeEmbedder:
    """Deterministic stand-in for BGEM3Embedder.

    Vectors are derived from a hash of the text, so the same input always yields
    the same vector and different inputs reliably differ -- enough for exercising
    chunking and fusion logic without loading a 2.2GB model.
    """

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [digest[i % len(digest)] / 255.0 for i in range(self.dim)]
        norm = sum(v * v for v in raw) ** 0.5 or 1.0
        return [v / norm for v in raw]

    def _sparse(self, text: str) -> dict[int, float]:
        return {
            (hash(tok) % 10_000): 1.0 for tok in {t for t in text.lower().split() if len(t) > 2}
        }

    def embed_documents(self, texts: list[str]) -> list[EmbeddingResult]:
        self.calls.append(texts)
        return [EmbeddingResult(dense=self._vector(t), sparse=self._sparse(t)) for t in texts]

    def embed_query(self, text: str) -> EmbeddingResult:
        return EmbeddingResult(dense=self._vector(text), sparse=self._sparse(text))

    @property
    def dimension(self) -> int:
        return self.dim


class FakeReranker:
    """Reranker stand-in scoring by lexical overlap with the query."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        q_terms = {t for t in query.lower().split() if len(t) > 2}
        for c in candidates:
            terms = {t for t in c.chunk.text.lower().split() if len(t) > 2}
            overlap = len(q_terms & terms) / (len(q_terms) or 1)
            c.rerank_score = float(overlap)
        ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        return ranked[: (top_n or 5)]


@pytest.fixture
def patch_structured(monkeypatch: pytest.MonkeyPatch):
    """Queue ``structured_call`` return values by schema name.

    Shared: both the node tests and the MCP tests drive graph nodes.
    """
    from app.agent import nodes

    queued: dict[str, list[Any]] = {}

    async def fake_structured(schema, system, human, **kwargs):
        name = schema.__name__
        if queued.get(name):
            return queued[name].pop(0)
        if kwargs.get("fallback") is not None:
            return kwargs["fallback"]
        raise AssertionError(f"no queued response for {name}")

    monkeypatch.setattr(nodes, "structured_call", fake_structured)
    return queued


@pytest.fixture
def patch_text(monkeypatch: pytest.MonkeyPatch):
    """Capture ``text_call`` invocations and return a canned reply."""
    from app.agent import nodes

    calls: list[tuple[str, str]] = []
    reply = {"value": "generated text"}

    async def fake_text(system, human, **kwargs):
        calls.append((system, human))
        return reply["value"]

    monkeypatch.setattr(nodes, "text_call", fake_text)
    return calls, reply


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


@pytest.fixture
def sample_chunk() -> Chunk:
    return Chunk(
        chunk_id="chunk-1",
        doc_id="doc-1",
        filename="backPain.pdf",
        title="backPain",
        text="Lower back pain often resolves within six weeks.",
        parent_text=(
            "Lower back pain often resolves within six weeks. "
            "Most cases are mechanical rather than serious. "
            "Red flag symptoms warrant imaging."
        ),
        chunk_index=0,
        page_start=12,
        page_end=12,
        section="Prognosis",
        token_estimate=12,
    )


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    specs = [
        ("chunk-a", "backPain.pdf", "Lower back pain usually improves with movement.", 3),
        ("chunk-b", "chestPain.pdf", "Chest pain with breathlessness needs urgent review.", 7),
        ("chunk-c", "tuberculosis.pdf", "Tuberculosis presents with a persistent cough.", 2),
    ]
    return [
        Chunk(
            chunk_id=cid,
            doc_id=f"doc-{cid}",
            filename=fname,
            title=fname.replace(".pdf", ""),
            text=text,
            parent_text=f"{text} Additional surrounding context for the section.",
            chunk_index=i,
            page_start=page,
            page_end=page,
            token_estimate=len(text) // 4,
        )
        for i, (cid, fname, text, page) in enumerate(specs)
    ]


@pytest.fixture(autouse=True)
def _reset_singletons() -> Iterator[None]:
    """Clear module-level singletons so tests don't leak state into each other."""
    import app.rag.embeddings as emb
    import app.rag.retrieve as ret
    import app.rag.store as st

    yield

    emb._embedder = None
    ret._reranker = None
    ret._retriever = None
    st._store = None


class FakeQdrantStore:
    """In-memory stand-in for QdrantStore covering the paths tests exercise."""

    def __init__(self, chunks: list[Chunk] | None = None) -> None:
        self._chunks = chunks or []
        self.collection = "test_collection"
        self.upserted: list[Chunk] = []
        self._exists = True

    def collection_exists(self) -> bool:
        return self._exists

    def ensure_collection(self, recreate: bool = False) -> None:
        self._exists = True
        if recreate:
            self._chunks = []
            self.upserted = []

    def count(self) -> int:
        return len(self._chunks)

    def existing_doc_hashes(self) -> set[str]:
        return {c.doc_id for c in self._chunks}

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[Any],
        batch_size: int = 64,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunk/embedding count mismatch")
        self.upserted.extend(chunks)
        self._chunks.extend(chunks)
        return len(chunks)

    async def hybrid_search(
        self,
        query_embedding: EmbeddingResult,
        limit: int | None = None,
        doc_filter: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        pool = self._chunks
        if doc_filter:
            pool = [c for c in pool if c.filename in doc_filter]
        return [(c, 1.0 / (i + 1)) for i, c in enumerate(pool[: (limit or 20)])]

    async def dense_search(
        self,
        query_embedding: EmbeddingResult,
        limit: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        return await self.hybrid_search(query_embedding, limit=limit)

    async def health(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None

    def close(self) -> None:
        return None


@pytest.fixture
def fake_store(sample_chunks: list[Chunk]) -> FakeQdrantStore:
    return FakeQdrantStore(list(sample_chunks))
