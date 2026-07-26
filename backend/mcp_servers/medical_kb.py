"""medical-kb-mcp -- exposes the Qdrant medical corpus as MCP tools.

Run standalone:

    python -m mcp_servers.medical_kb

Tools:
    search_medical_docs  -- hybrid dense+sparse retrieval, optionally reranked
    get_document         -- fetch chunks belonging to one source document
    list_documents       -- enumerate the indexed corpus

Note on hardware: this process owns the embedding and reranking models. On a
small GPU do not also drive retrieval in-process from the application, or both
processes will try to load ~2.2GB of models onto the same card.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from app.config import settings
from app.logging_config import configure_logging, get_logger
from mcp.server.fastmcp import FastMCP

configure_logging(stream=sys.stderr)
logger = get_logger(__name__)

mcp: FastMCP = FastMCP(
    name="medical-kb",
    instructions=(
        "Search a curated corpus of medical reference documents (symptom guides, "
        "condition overviews, clinical literature). Returns passages with source "
        "citations. Use for questions about symptoms, conditions, diagnosis "
        "concepts, terminology and treatment approaches. Every result carries a "
        "citation -- always attribute claims to it."
    ),
)


@mcp.tool(
    description=(
        "Search the medical document corpus. Returns passages ranked by "
        "relevance, each with a source citation (document and page). Set "
        "rerank=true for higher precision at some latency cost."
    )
)
async def search_medical_docs(
    query: str,
    top_k: int = 10,
    rerank: bool = True,
    filename: str | None = None,
) -> str:
    """Hybrid search over the medical corpus."""
    from app.rag.retrieve import get_retriever

    if not query or not query.strip():
        return json.dumps({"error": "query must not be empty", "results": []})

    top_k = max(1, min(top_k, 50))

    try:
        retriever = get_retriever()
        results = await retriever.search(
            query=query,
            top_k=top_k,
            top_n=settings.rerank_top_n,
            rerank=rerank,
            doc_filter=[filename] if filename else None,
        )
    except Exception as exc:
        logger.error("mcp_search_failed", error=str(exc), exc_info=True)
        return json.dumps({"error": f"retrieval failed: {exc}", "results": []})

    payload = {
        "query": query,
        "count": len(results),
        "results": [
            {
                "citation": r.chunk.citation_label(),
                "filename": r.chunk.filename,
                "page_start": r.chunk.page_start,
                "section": r.chunk.section,
                "text": r.chunk.parent_text or r.chunk.text,
                "score": round(r.effective_score, 4),
            }
            for r in results
        ],
    }
    logger.info("mcp_search", query_len=len(query), results=len(results))
    return json.dumps(payload, indent=2)


@mcp.tool(
    description=(
        "Fetch indexed passages from one source document by filename. Use after "
        "search_medical_docs to read more of a promising source."
    )
)
async def get_document(filename: str, limit: int = 20) -> str:
    """Return chunks belonging to a single document."""
    from app.rag.store import get_store

    limit = max(1, min(limit, 100))
    store = get_store()

    try:
        if not store.collection_exists():
            return json.dumps({"error": "collection does not exist", "chunks": []})

        collected: list[dict[str, Any]] = []
        offset: Any = None
        while len(collected) < limit:
            points, offset = store.client.scroll(
                collection_name=store.collection,
                limit=64,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            if not points:
                break
            for p in points:
                payload = p.payload or {}
                if payload.get("filename") != filename:
                    continue
                collected.append(
                    {
                        "chunk_index": payload.get("chunk_index"),
                        "page_start": payload.get("page_start"),
                        "section": payload.get("section"),
                        "text": payload.get("parent_text") or payload.get("text"),
                    }
                )
                if len(collected) >= limit:
                    break
            if offset is None:
                break

        collected.sort(key=lambda c: c.get("chunk_index") or 0)
        return json.dumps(
            {"filename": filename, "count": len(collected), "chunks": collected}, indent=2
        )
    except Exception as exc:
        logger.error("mcp_get_document_failed", error=str(exc), exc_info=True)
        return json.dumps({"error": str(exc), "chunks": []})


@mcp.tool(description="List the source documents available in the medical corpus.")
async def list_documents() -> str:
    """Enumerate indexed documents."""
    from app.rag.store import get_store

    store = get_store()
    try:
        if not store.collection_exists():
            return json.dumps({"documents": [], "count": 0})

        seen: set[str] = set()
        offset: Any = None
        while True:
            points, offset = store.client.scroll(
                collection_name=store.collection,
                limit=256,
                with_payload=["filename"],
                with_vectors=False,
                offset=offset,
            )
            if not points:
                break
            for p in points:
                name = (p.payload or {}).get("filename")
                if name:
                    seen.add(str(name))
            if offset is None:
                break

        docs = sorted(seen)
        return json.dumps({"documents": docs, "count": len(docs)}, indent=2)
    except Exception as exc:
        logger.error("mcp_list_documents_failed", error=str(exc), exc_info=True)
        return json.dumps({"error": str(exc), "documents": []})


def main() -> None:
    logger.info("starting_mcp_server", server="medical-kb")
    asyncio.run(mcp.run_stdio_async())


if __name__ == "__main__":
    main()
