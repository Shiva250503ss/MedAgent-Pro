"""Core domain models shared across ingestion, retrieval and the API."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RetrievalStrategy(StrEnum):
    """How a given query was retrieved for.

    Chosen per-query by the agent's ``query_planner`` node (Stage 2); Stage 1
    exercises :attr:`HYBRID` directly.
    """

    HYBRID = "hybrid"
    HYDE = "hyde"
    MULTI_QUERY = "multi_query"


class DocumentMeta(BaseModel):
    """Metadata for one ingested source document."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    filename: str
    title: str
    page_count: int = 0
    sha256: str
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Chunk(BaseModel):
    """A single indexed unit.

    Two texts are carried deliberately:

    * :attr:`text` -- the small, semantically-coherent child chunk. This is what
      gets embedded, so matching stays precise.
    * :attr:`parent_text` -- the larger surrounding section. This is what the
      generator actually reads, so it is never reasoning from a fragment.

    ``parent_text`` is denormalised into the payload rather than held in a
    separate docstore. For a corpus of this size the duplication costs a few MB
    and buys a single-round-trip read with no second store to keep in sync. A
    corpus in the millions of chunks would want a real docstore instead.
    """

    chunk_id: str
    doc_id: str
    filename: str
    title: str

    text: str
    parent_text: str

    chunk_index: int
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    token_estimate: int = 0

    def citation_label(self) -> str:
        """Human-readable source label, e.g. ``"backPain.pdf, p. 12"``."""
        if self.page_start is None:
            return self.filename
        if self.page_end is not None and self.page_end != self.page_start:
            return f"{self.filename}, pp. {self.page_start}-{self.page_end}"
        return f"{self.filename}, p. {self.page_start}"

    def to_payload(self) -> dict[str, Any]:
        """Flatten to a Qdrant payload dict."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "title": self.title,
            "text": self.text,
            "parent_text": self.parent_text,
            "chunk_index": self.chunk_index,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            "token_estimate": self.token_estimate,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Chunk:
        """Rebuild from a Qdrant payload dict."""
        return cls(**{k: payload.get(k) for k in cls.model_fields if k in payload})


class RetrievedChunk(BaseModel):
    """A chunk returned from search, with its scoring provenance."""

    chunk: Chunk
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float | None = None
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID

    @property
    def effective_score(self) -> float:
        """Reranker score when present, else the fused retrieval score."""
        return self.rerank_score if self.rerank_score is not None else self.score


class IngestionReport(BaseModel):
    """Summary returned by an ingestion run."""

    documents_processed: int = 0
    documents_skipped: int = 0
    chunks_indexed: int = 0
    failures: list[str] = Field(default_factory=list)
    duration_s: float = 0.0

    @property
    def succeeded(self) -> bool:
        return not self.failures
