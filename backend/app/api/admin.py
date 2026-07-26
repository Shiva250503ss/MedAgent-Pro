"""Admin endpoints: corpus upload and re-indexing.

Ingestion is CPU/GPU-bound and takes minutes for a large PDF, so uploads return
immediately and the work runs in the background. Progress is polled via
``GET /admin/jobs/{job_id}`` rather than held open on a request.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
PDF_MAGIC = b"%PDF-"


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Job(BaseModel):
    job_id: str
    state: JobState = JobState.QUEUED
    detail: str = ""
    documents_processed: int = 0
    documents_skipped: int = 0
    chunks_indexed: int = 0
    failures: list[str] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None


# In-process job registry. Adequate for a single-worker deployment; a
# multi-worker one would need this in Redis alongside the session store.
_JOBS: dict[str, Job] = {}
_JOB_LOCK = asyncio.Lock()


class UploadResponse(BaseModel):
    filename: str
    size_bytes: int
    job_id: str
    message: str


class ReindexRequest(BaseModel):
    recreate: bool = False
    force: bool = False


def _safe_filename(name: str) -> str:
    """Reduce an uploaded name to a bare filename.

    Strips any directory component so a crafted name cannot write outside the
    corpus directory.
    """
    cleaned = Path(name).name.strip().replace("\x00", "")
    if not cleaned or cleaned in {".", ".."}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="invalid filename")
    return cleaned


async def _run_ingest(job_id: str, recreate: bool, force: bool) -> None:
    """Background ingestion."""
    from app.rag.ingest import ingest_directory

    async with _JOB_LOCK:
        job = _JOBS[job_id]
        job.state = JobState.RUNNING
        job.detail = "ingesting corpus"

    try:
        # Ingestion is synchronous and CPU/GPU-bound; a thread keeps it off the
        # event loop so the API stays responsive while it runs.
        report = await asyncio.to_thread(
            ingest_directory, settings.corpus_dir, None, None, recreate, force
        )
        async with _JOB_LOCK:
            job = _JOBS[job_id]
            job.documents_processed = report.documents_processed
            job.documents_skipped = report.documents_skipped
            job.chunks_indexed = report.chunks_indexed
            job.failures = report.failures
            job.state = JobState.DONE if report.succeeded else JobState.FAILED
            job.detail = (
                f"indexed {report.chunks_indexed} chunks from "
                f"{report.documents_processed} documents in {report.duration_s}s"
            )
            job.finished_at = datetime.now(UTC)
        logger.info("ingest_job_finished", job_id=job_id, state=job.state.value)
    except Exception as exc:
        logger.error("ingest_job_failed", job_id=job_id, error=str(exc), exc_info=True)
        async with _JOB_LOCK:
            job = _JOBS[job_id]
            job.state = JobState.FAILED
            job.detail = str(exc)
            job.failures = [str(exc)]
            job.finished_at = datetime.now(UTC)


@router.post("/documents", response_model=UploadResponse)
async def upload_document(
    background: BackgroundTasks, file: UploadFile = File(...)
) -> UploadResponse:
    """Upload a PDF into the corpus and queue incremental ingestion."""
    filename = _safe_filename(file.filename or "")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="only PDF files are accepted"
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)}MB",
        )
    # Trust the bytes, not the extension.
    if not content.startswith(PDF_MAGIC):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="file does not look like a PDF",
        )

    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    target = settings.corpus_dir / filename
    target.write_bytes(content)
    logger.info("document_uploaded", filename=filename, bytes=len(content))

    job = Job(job_id=str(uuid.uuid4()), detail="queued for ingestion")
    async with _JOB_LOCK:
        _JOBS[job.job_id] = job
    background.add_task(_run_ingest, job.job_id, False, False)

    return UploadResponse(
        filename=filename,
        size_bytes=len(content),
        job_id=job.job_id,
        message="uploaded; ingestion queued",
    )


@router.post("/reindex", response_model=Job)
async def reindex(payload: ReindexRequest, background: BackgroundTasks) -> Job:
    """Re-run ingestion over the corpus directory."""
    job = Job(job_id=str(uuid.uuid4()), detail="queued")
    async with _JOB_LOCK:
        _JOBS[job.job_id] = job
    background.add_task(_run_ingest, job.job_id, payload.recreate, payload.force)
    logger.info("reindex_queued", job_id=job.job_id, recreate=payload.recreate)
    return job


@router.get("/jobs/{job_id}", response_model=Job)
async def job_status(job_id: str) -> Job:
    """Poll an ingestion job."""
    async with _JOB_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="unknown job")
    return job


@router.get("/jobs")
async def list_jobs(limit: int = 20) -> dict[str, Any]:
    """Recent ingestion jobs, newest first."""
    async with _JOB_LOCK:
        jobs = sorted(_JOBS.values(), key=lambda j: j.started_at, reverse=True)
    return {"jobs": [j.model_dump(mode="json") for j in jobs[:limit]]}


@router.get("/corpus")
async def corpus_files() -> dict[str, Any]:
    """List PDFs present in the corpus directory."""
    if not settings.corpus_dir.exists():
        return {"files": [], "count": 0}

    files = [
        {"filename": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(settings.corpus_dir.glob("*.pdf"))
    ]
    return {"files": files, "count": len(files)}
