"""Tests for the admin upload / reindex endpoints.

Ingestion itself is stubbed; the concern here is validation, path safety and
job bookkeeping.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from app.api import admin
from app.main import app
from fastapi.testclient import TestClient

PDF_BYTES = b"%PDF-1.4\n fake but plausibly a pdf\n"


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the corpus directory so tests never touch the real one."""
    d = tmp_path / "corpus"
    d.mkdir()
    monkeypatch.setattr("app.config.settings.corpus_dir", d)
    return d


@pytest.fixture
def no_ingest(monkeypatch: pytest.MonkeyPatch):
    """Replace background ingestion with a no-op that records its arguments."""
    seen: list[tuple[str, bool, bool]] = []

    async def fake_run(job_id: str, recreate: bool, force: bool) -> None:
        seen.append((job_id, recreate, force))
        async with admin._JOB_LOCK:
            job = admin._JOBS[job_id]
            job.state = admin.JobState.DONE
            job.chunks_indexed = 7
            job.detail = "stubbed"

    monkeypatch.setattr(admin, "_run_ingest", fake_run)
    return seen


@pytest.fixture
def client(corpus, no_ingest, fake_store):
    with TestClient(app) as c:
        app.state.limiter.enabled = False
        try:
            yield c
        finally:
            app.state.limiter.enabled = True
    admin._JOBS.clear()


class TestUpload:
    def test_accepts_a_pdf(self, client: TestClient, corpus: Path) -> None:
        r = client.post(
            "/api/v1/admin/documents",
            files={"file": ("guide.pdf", io.BytesIO(PDF_BYTES), "application/pdf")},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["filename"] == "guide.pdf"
        assert body["job_id"]
        assert (corpus / "guide.pdf").exists()

    def test_rejects_non_pdf_extension(self, client: TestClient) -> None:
        r = client.post(
            "/api/v1/admin/documents",
            files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert r.status_code == 400

    def test_rejects_pdf_extension_with_wrong_content(self, client: TestClient) -> None:
        """Trust the bytes, not the extension."""
        r = client.post(
            "/api/v1/admin/documents",
            files={"file": ("evil.pdf", io.BytesIO(b"MZ\x90\x00 not a pdf"), "application/pdf")},
        )
        assert r.status_code == 400
        assert "does not look like a PDF" in r.json()["detail"]

    def test_rejects_empty_file(self, client: TestClient) -> None:
        r = client.post(
            "/api/v1/admin/documents",
            files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
        )
        assert r.status_code == 400

    def test_strips_directory_traversal(self, client: TestClient, corpus: Path) -> None:
        """A crafted name must not write outside the corpus directory."""
        r = client.post(
            "/api/v1/admin/documents",
            files={
                "file": (
                    "../../../../evil.pdf",
                    io.BytesIO(PDF_BYTES),
                    "application/pdf",
                )
            },
        )
        assert r.status_code == 200
        assert (corpus / "evil.pdf").exists()
        # Nothing escaped above the corpus directory.
        assert not (corpus.parent.parent / "evil.pdf").exists()

    def test_queues_an_ingest_job(self, client: TestClient, no_ingest) -> None:
        client.post(
            "/api/v1/admin/documents",
            files={"file": ("a.pdf", io.BytesIO(PDF_BYTES), "application/pdf")},
        )
        assert len(no_ingest) == 1
        # An upload is incremental, never a destructive recreate.
        assert no_ingest[0][1] is False


class TestReindex:
    def test_queues_job(self, client: TestClient, no_ingest) -> None:
        r = client.post("/api/v1/admin/reindex", json={"recreate": False, "force": False})
        assert r.status_code == 200
        assert r.json()["job_id"]
        assert len(no_ingest) == 1

    def test_passes_recreate_flag(self, client: TestClient, no_ingest) -> None:
        client.post("/api/v1/admin/reindex", json={"recreate": True, "force": True})
        _job_id, recreate, force = no_ingest[0]
        assert recreate is True
        assert force is True


class TestJobs:
    def test_poll_job_status(self, client: TestClient) -> None:
        job_id = client.post("/api/v1/admin/reindex", json={}).json()["job_id"]
        r = client.get(f"/api/v1/admin/jobs/{job_id}")
        assert r.status_code == 200
        assert r.json()["job_id"] == job_id

    def test_unknown_job_404s(self, client: TestClient) -> None:
        assert client.get("/api/v1/admin/jobs/nope").status_code == 404

    def test_lists_jobs(self, client: TestClient) -> None:
        client.post("/api/v1/admin/reindex", json={})
        client.post("/api/v1/admin/reindex", json={})
        r = client.get("/api/v1/admin/jobs")
        assert len(r.json()["jobs"]) == 2


class TestCorpusListing:
    def test_lists_pdfs(self, client: TestClient, corpus: Path) -> None:
        (corpus / "one.pdf").write_bytes(PDF_BYTES)
        (corpus / "two.pdf").write_bytes(PDF_BYTES)
        (corpus / "ignored.txt").write_text("x")

        r = client.get("/api/v1/admin/corpus")
        body = r.json()

        assert body["count"] == 2
        assert {f["filename"] for f in body["files"]} == {"one.pdf", "two.pdf"}


class TestFilenameSanitising:
    @pytest.mark.parametrize("bad", ["", "   ", ".", "..", "/", "\\"])
    def test_rejects_degenerate_names(self, bad: str) -> None:
        from fastapi import HTTPException

        with pytest.raises(HTTPException):
            admin._safe_filename(bad)

    def test_keeps_a_plain_name(self) -> None:
        assert admin._safe_filename("report.pdf") == "report.pdf"

    def test_strips_path_components(self) -> None:
        assert admin._safe_filename("/etc/passwd.pdf") == "passwd.pdf"
        assert admin._safe_filename("..\\..\\x.pdf") == "x.pdf"
