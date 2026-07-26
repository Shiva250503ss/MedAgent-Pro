"""Stage 1 HTTP routes: health, system info, and raw retrieval.

The chat/agent surface arrives in Stage 2. These endpoints exist so the
retrieval pipeline is exercisable end to end -- and testable -- before any
agent complexity is layered on.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.config import settings
from app.logging_config import get_logger
from app.models.schemas import RetrievalStrategy
from app.rag.retrieve import Retriever, get_retriever
from app.rag.store import QdrantStore, get_store

logger = get_logger(__name__)

router = APIRouter()


# ---------------------------------------------------------------- schemas
class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    ready: bool
    qdrant: bool
    ollama: bool
    collection_exists: bool
    indexed_chunks: int


class SystemInfoResponse(BaseModel):
    """Surfaces the active model tag -- the UI header renders this."""

    model_name: str
    utility_model_name: str
    embedding_model: str
    reranker_model: str
    collection: str
    indexed_chunks: int
    retrieval_top_k: int
    rerank_top_n: int


class SourceOut(BaseModel):
    chunk_id: str
    filename: str
    title: str
    citation: str
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    text: str
    parent_text: str
    score: float
    rerank_score: float | None = None
    strategy: RetrievalStrategy


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    top_n: int | None = Field(default=None, ge=1, le=50)
    rerank: bool = True
    compress: bool = False
    doc_filter: list[str] | None = None


class SearchResponse(BaseModel):
    query: str
    count: int
    sources: list[SourceOut]


# ------------------------------------------------------------ dependencies
def retriever_dep() -> Retriever:
    return get_retriever()


def store_dep() -> QdrantStore:
    return get_store()


RetrieverDep = Annotated[Retriever, Depends(retriever_dep)]
StoreDep = Annotated[QdrantStore, Depends(store_dep)]


# ---------------------------------------------------------------- routes
@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Liveness probe. Never touches downstream services."""
    from app import __version__

    return HealthResponse(
        status="ok",
        version=__version__,
        environment=settings.environment.value,
    )


@router.get("/ready", response_model=ReadinessResponse, tags=["system"])
async def ready(store: StoreDep) -> ReadinessResponse:
    """Readiness probe: verifies downstream dependencies are actually reachable."""
    qdrant_ok = await store.health()

    collection_exists = False
    indexed = 0
    if qdrant_ok:
        try:
            collection_exists = store.collection_exists()
            if collection_exists:
                indexed = store.count()
        except Exception as exc:
            logger.warning("readiness_count_failed", error=str(exc))

    ollama_ok = await _ollama_reachable()

    return ReadinessResponse(
        ready=qdrant_ok and collection_exists and indexed > 0,
        qdrant=qdrant_ok,
        ollama=ollama_ok,
        collection_exists=collection_exists,
        indexed_chunks=indexed,
    )


async def _ollama_reachable() -> bool:
    """Check the Ollama API is up and the configured model is present."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            resp.raise_for_status()
            tags = {m.get("name") for m in resp.json().get("models", [])}
            if settings.model_name not in tags:
                logger.warning(
                    "configured_model_not_pulled",
                    model=settings.model_name,
                    available=sorted(t for t in tags if t),
                )
                return False
            return True
    except Exception as exc:
        logger.warning("ollama_unreachable", error=str(exc))
        return False


@router.get("/system/info", response_model=SystemInfoResponse, tags=["system"])
async def system_info(store: StoreDep) -> SystemInfoResponse:
    """Active configuration, including the model tag shown in the UI header."""
    indexed = 0
    try:
        if store.collection_exists():
            indexed = store.count()
    except Exception as exc:
        logger.warning("system_info_count_failed", error=str(exc))

    return SystemInfoResponse(
        model_name=settings.model_name,
        utility_model_name=settings.utility_model,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
        collection=settings.qdrant_collection,
        indexed_chunks=indexed,
        retrieval_top_k=settings.retrieval_top_k,
        rerank_top_n=settings.rerank_top_n,
    )


@router.post("/search", response_model=SearchResponse, tags=["retrieval"])
async def search(payload: SearchRequest, retriever: RetrieverDep) -> SearchResponse:
    """Run the retrieval pipeline directly, bypassing the agent.

    Primarily a debugging and evaluation surface -- it makes retrieval quality
    inspectable independently of generation.
    """
    try:
        results = await retriever.search(
            query=payload.query,
            top_k=payload.top_k,
            top_n=payload.top_n,
            rerank=payload.rerank,
            compress=payload.compress,
            doc_filter=payload.doc_filter,
        )
    except Exception as exc:
        logger.error("search_failed", error=str(exc), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"retrieval failed: {exc}",
        ) from exc

    return SearchResponse(
        query=payload.query,
        count=len(results),
        sources=[_to_source(r) for r in results],
    )


@router.get("/documents", tags=["retrieval"])
async def list_documents(
    store: StoreDep,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> dict[str, Any]:
    """List distinct indexed documents."""
    if not store.collection_exists():
        return {"documents": [], "count": 0}

    seen: dict[str, dict[str, Any]] = {}
    offset: Any = None
    scanned = 0

    while scanned < limit:
        points, offset = store.client.scroll(
            collection_name=store.collection,
            limit=min(256, limit - scanned),
            with_payload=["doc_id", "filename", "title"],
            with_vectors=False,
            offset=offset,
        )
        if not points:
            break
        for p in points:
            payload = p.payload or {}
            doc_id = str(payload.get("doc_id", ""))
            if doc_id and doc_id not in seen:
                seen[doc_id] = {
                    "doc_id": doc_id,
                    "filename": payload.get("filename"),
                    "title": payload.get("title"),
                }
        scanned += len(points)
        if offset is None:
            break

    docs = sorted(seen.values(), key=lambda d: str(d.get("filename") or ""))
    return {"documents": docs, "count": len(docs)}


def _to_source(r: Any) -> SourceOut:
    return SourceOut(
        chunk_id=r.chunk.chunk_id,
        filename=r.chunk.filename,
        title=r.chunk.title,
        citation=r.chunk.citation_label(),
        section=r.chunk.section,
        page_start=r.chunk.page_start,
        page_end=r.chunk.page_end,
        text=r.chunk.text,
        parent_text=r.chunk.parent_text,
        score=r.score,
        rerank_score=r.rerank_score,
        strategy=r.strategy,
    )
