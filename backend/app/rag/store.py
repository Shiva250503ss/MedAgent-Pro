"""Qdrant vector store.

The collection carries a named dense vector plus a named sparse vector, so a
single point supports both semantic and lexical matching. Server-side hybrid
search fuses the two with Reciprocal Rank Fusion via Qdrant's Query API.
"""

from __future__ import annotations

import threading
from typing import Any

from qdrant_client import AsyncQdrantClient, QdrantClient, models

from app.config import settings
from app.logging_config import get_logger
from app.models.schemas import Chunk
from app.rag.embeddings import EmbeddingResult

logger = get_logger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"

# bge-m3 dense dimension.
DEFAULT_DIM = 1024


class QdrantStore:
    """Manages the medical chunk collection and its read/write paths."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection: str | None = None,
        dim: int = DEFAULT_DIM,
    ) -> None:
        self.url = url or settings.qdrant_url
        self.api_key = api_key or settings.qdrant_api_key
        self.collection = collection or settings.qdrant_collection
        self.dim = dim

        self._client: QdrantClient | None = None
        self._aclient: AsyncQdrantClient | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ clients
    @property
    def client(self) -> QdrantClient:
        """Synchronous client, used by ingestion."""
        if self._client is None:
            with self._lock:
                if self._client is None:
                    self._client = QdrantClient(
                        url=self.url,
                        api_key=self.api_key,
                        timeout=settings.qdrant_timeout_s,
                    )
        return self._client

    @property
    def aclient(self) -> AsyncQdrantClient:
        """Asynchronous client, used by the request path."""
        if self._aclient is None:
            with self._lock:
                if self._aclient is None:
                    self._aclient = AsyncQdrantClient(
                        url=self.url,
                        api_key=self.api_key,
                        timeout=settings.qdrant_timeout_s,
                    )
        return self._aclient

    # --------------------------------------------------------- collection
    def collection_exists(self) -> bool:
        return bool(self.client.collection_exists(self.collection))

    def ensure_collection(self, recreate: bool = False) -> None:
        """Create the collection if absent (or recreate it on demand)."""
        exists = self.collection_exists()

        if exists and recreate:
            logger.warning("deleting_collection", collection=self.collection)
            self.client.delete_collection(self.collection)
            exists = False

        if exists:
            return

        logger.info("creating_collection", collection=self.collection, dim=self.dim)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(
                    size=self.dim,
                    distance=models.Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                SPARSE_VECTOR: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False),
                ),
            },
        )

        # Indexed payload fields we filter on. Without these Qdrant falls back
        # to a full scan for filtered queries.
        for field, schema in (
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("filename", models.PayloadSchemaType.KEYWORD),
        ):
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=field,
                field_schema=schema,
            )

    def count(self) -> int:
        if not self.collection_exists():
            return 0
        return int(self.client.count(self.collection, exact=True).count)

    def existing_doc_hashes(self) -> set[str]:
        """Return ``{doc_id}`` already present, so ingestion can skip them.

        ``doc_id`` is derived from filename + content hash, so an unchanged file
        yields the same id and an edited file yields a new one.
        """
        if not self.collection_exists():
            return set()

        seen: set[str] = set()
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=512,
                with_payload=["doc_id"],
                with_vectors=False,
                offset=offset,
            )
            for p in points:
                doc_id = (p.payload or {}).get("doc_id")
                if doc_id:
                    seen.add(str(doc_id))
            if offset is None:
                break
        return seen

    def delete_document(self, doc_id: str) -> None:
        """Remove every chunk belonging to a document."""
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ]
                )
            ),
        )

    # -------------------------------------------------------------- write
    def upsert_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[EmbeddingResult],
        batch_size: int = 64,
    ) -> int:
        """Index chunks with their dense + sparse vectors."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"chunk/embedding count mismatch: {len(chunks)} vs {len(embeddings)}")
        if not chunks:
            return 0

        total = 0
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embs = embeddings[start : start + batch_size]

            points = [
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        DENSE_VECTOR: emb.dense,
                        SPARSE_VECTOR: models.SparseVector(
                            indices=emb.sparse_indices,
                            values=emb.sparse_values,
                        ),
                    },
                    payload=chunk.to_payload(),
                )
                for chunk, emb in zip(batch_chunks, batch_embs, strict=True)
            ]

            self.client.upsert(collection_name=self.collection, points=points, wait=True)
            total += len(points)

        logger.info("chunks_upserted", count=total, collection=self.collection)
        return total

    # --------------------------------------------------------------- read
    async def hybrid_search(
        self,
        query_embedding: EmbeddingResult,
        limit: int | None = None,
        doc_filter: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Dense + sparse search fused server-side with RRF.

        Both branches over-fetch (``limit * 2``) so fusion has enough candidates
        to reorder meaningfully rather than merging two already-truncated lists.
        """
        limit = limit or settings.retrieval_top_k
        prefetch_limit = limit * 2

        query_filter = None
        if doc_filter:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="filename", match=models.MatchAny(any=list(doc_filter))
                    )
                ]
            )

        prefetch = [
            models.Prefetch(
                query=query_embedding.dense,
                using=DENSE_VECTOR,
                limit=prefetch_limit,
                filter=query_filter,
            ),
        ]

        # A query with no sparse terms would make Qdrant reject the branch.
        if query_embedding.sparse:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=query_embedding.sparse_indices,
                        values=query_embedding.sparse_values,
                    ),
                    using=SPARSE_VECTOR,
                    limit=prefetch_limit,
                    filter=query_filter,
                )
            )

        response = await self.aclient.query_points(
            collection_name=self.collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        results: list[tuple[Chunk, float]] = []
        for point in response.points:
            if not point.payload:
                continue
            results.append((Chunk.from_payload(point.payload), float(point.score)))
        return results

    async def dense_search(
        self,
        query_embedding: EmbeddingResult,
        limit: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Dense-only search. Used by HyDE, which has no meaningful lexical form."""
        limit = limit or settings.retrieval_top_k
        response = await self.aclient.query_points(
            collection_name=self.collection,
            query=query_embedding.dense,
            using=DENSE_VECTOR,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [
            (Chunk.from_payload(p.payload), float(p.score)) for p in response.points if p.payload
        ]

    async def health(self) -> bool:
        """True if Qdrant is reachable."""
        try:
            await self.aclient.get_collections()
            return True
        except Exception as exc:
            logger.warning("qdrant_unreachable", error=str(exc))
            return False

    async def aclose(self) -> None:
        if self._aclient is not None:
            await self._aclient.close()
            self._aclient = None

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


_store: QdrantStore | None = None
_store_lock = threading.Lock()


def get_store() -> QdrantStore:
    """Return the process-wide store singleton."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = QdrantStore()
    return _store
