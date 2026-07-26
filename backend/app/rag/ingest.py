"""Corpus ingestion pipeline.

Walks a directory of PDFs, parses and semantically chunks each one, embeds the
chunks and indexes them into Qdrant. Ingestion is idempotent: a document's id
is derived from its filename plus content hash, so re-running skips unchanged
files and re-indexes edited ones.
"""

from __future__ import annotations

import time
from pathlib import Path

from app.config import settings
from app.logging_config import get_logger
from app.models.schemas import Chunk, IngestionReport
from app.rag.chunking import chunk_document, compute_sha256
from app.rag.embeddings import BGEM3Embedder, get_embedder
from app.rag.store import QdrantStore, get_store

logger = get_logger(__name__)


def _doc_id_for(path: Path) -> str:
    """Recompute a document's id without doing the expensive parse."""
    import uuid

    sha = compute_sha256(path)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path.name}:{sha}"))


def ingest_file(
    path: Path,
    store: QdrantStore | None = None,
    embedder: BGEM3Embedder | None = None,
) -> tuple[int, list[Chunk]]:
    """Ingest a single PDF. Returns ``(indexed_count, chunks)``."""
    store = store or get_store()
    embedder = embedder or get_embedder()

    _meta, chunks = chunk_document(path, embedder)
    if not chunks:
        logger.warning("no_chunks_produced", file=path.name)
        return 0, []

    embeddings = embedder.embed_documents([c.text for c in chunks])
    indexed = store.upsert_chunks(chunks, embeddings)
    return indexed, chunks


def ingest_directory(
    corpus_dir: Path | None = None,
    store: QdrantStore | None = None,
    embedder: BGEM3Embedder | None = None,
    recreate: bool = False,
    force: bool = False,
) -> IngestionReport:
    """Ingest every PDF in ``corpus_dir``.

    Args:
        recreate: drop and rebuild the collection first.
        force: re-index documents even if their content hash is already present.
    """
    corpus_dir = corpus_dir or settings.corpus_dir
    store = store or get_store()
    embedder = embedder or get_embedder()

    started = time.perf_counter()
    report = IngestionReport()

    if not corpus_dir.exists():
        report.failures.append(f"corpus directory not found: {corpus_dir}")
        return report

    pdfs = sorted(corpus_dir.glob("*.pdf"))
    if not pdfs:
        report.failures.append(f"no PDFs found in {corpus_dir}")
        return report

    store.ensure_collection(recreate=recreate)

    # After a recreate the collection is empty, so skip the (now pointless) scan.
    already: set[str] = set()
    if not recreate and not force:
        already = store.existing_doc_hashes()
        if already:
            logger.info("existing_documents_found", count=len(already))

    logger.info("ingestion_started", files=len(pdfs), corpus=str(corpus_dir))

    for path in pdfs:
        try:
            if already and _doc_id_for(path) in already:
                logger.info("skipping_unchanged", file=path.name)
                report.documents_skipped += 1
                continue

            indexed, _chunks = ingest_file(path, store, embedder)
            if indexed:
                report.documents_processed += 1
                report.chunks_indexed += indexed
            else:
                report.failures.append(f"{path.name}: produced no chunks")

        except Exception as exc:
            logger.error("ingestion_failed", file=path.name, error=str(exc), exc_info=True)
            report.failures.append(f"{path.name}: {exc}")

    report.duration_s = round(time.perf_counter() - started, 2)
    logger.info(
        "ingestion_complete",
        processed=report.documents_processed,
        skipped=report.documents_skipped,
        chunks=report.chunks_indexed,
        failures=len(report.failures),
        duration_s=report.duration_s,
    )
    return report
