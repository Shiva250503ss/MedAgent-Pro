"""Tests for the ingestion pipeline's control flow.

PDF parsing itself is not exercised here (that needs real files and is covered
by the integration path); these cover skip/force/failure handling.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.models.schemas import Chunk, DocumentMeta
from app.rag.ingest import ingest_directory


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    d = tmp_path / "corpus"
    d.mkdir()
    for name in ("alpha.pdf", "beta.pdf"):
        (d / name).write_bytes(b"%PDF-1.4 fake content " + name.encode())
    return d


def _fake_chunk(doc_id: str, idx: int) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}-{idx}",
        doc_id=doc_id,
        filename=f"{doc_id}.pdf",
        title=doc_id,
        text=f"chunk {idx}",
        parent_text=f"parent section for chunk {idx}",
        chunk_index=idx,
    )


@pytest.fixture
def patched_chunker(monkeypatch: pytest.MonkeyPatch):
    """Replace chunk_document so no real PDF parsing happens."""

    def fake_chunk_document(path: Path, embedder=None):
        doc_id = f"doc-{path.stem}"
        meta = DocumentMeta(
            doc_id=doc_id, filename=path.name, title=path.stem, sha256="deadbeef", page_count=1
        )
        return meta, [_fake_chunk(doc_id, i) for i in range(3)]

    monkeypatch.setattr("app.rag.ingest.chunk_document", fake_chunk_document)
    # `_doc_id_for` must agree with the ids the fake chunker produces, or the
    # skip logic under test would never match.
    monkeypatch.setattr("app.rag.ingest._doc_id_for", lambda p: f"doc-{p.stem}")


class TestIngestDirectory:
    def test_indexes_all_documents(
        self, corpus_dir, fake_store, fake_embedder, patched_chunker
    ) -> None:
        fake_store._chunks = []
        report = ingest_directory(corpus_dir, store=fake_store, embedder=fake_embedder)
        assert report.documents_processed == 2
        assert report.chunks_indexed == 6
        assert report.succeeded

    def test_skips_already_indexed(
        self, corpus_dir, fake_store, fake_embedder, patched_chunker
    ) -> None:
        fake_store._chunks = []
        ingest_directory(corpus_dir, store=fake_store, embedder=fake_embedder)
        second = ingest_directory(corpus_dir, store=fake_store, embedder=fake_embedder)
        assert second.documents_skipped == 2
        assert second.documents_processed == 0

    def test_force_reindexes(self, corpus_dir, fake_store, fake_embedder, patched_chunker) -> None:
        fake_store._chunks = []
        ingest_directory(corpus_dir, store=fake_store, embedder=fake_embedder)
        forced = ingest_directory(corpus_dir, store=fake_store, embedder=fake_embedder, force=True)
        assert forced.documents_processed == 2
        assert forced.documents_skipped == 0

    def test_recreate_clears_collection(
        self, corpus_dir, fake_store, fake_embedder, patched_chunker
    ) -> None:
        fake_store._chunks = []
        ingest_directory(corpus_dir, store=fake_store, embedder=fake_embedder)
        recreated = ingest_directory(
            corpus_dir, store=fake_store, embedder=fake_embedder, recreate=True
        )
        assert recreated.documents_processed == 2
        assert recreated.documents_skipped == 0

    def test_missing_directory_reports_failure(self, tmp_path, fake_store, fake_embedder) -> None:
        report = ingest_directory(tmp_path / "nope", store=fake_store, embedder=fake_embedder)
        assert not report.succeeded
        assert "not found" in report.failures[0]

    def test_empty_directory_reports_failure(self, tmp_path, fake_store, fake_embedder) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        report = ingest_directory(empty, store=fake_store, embedder=fake_embedder)
        assert not report.succeeded
        assert "no PDFs" in report.failures[0]

    def test_one_bad_file_does_not_abort_run(
        self, corpus_dir, fake_store, fake_embedder, monkeypatch
    ) -> None:
        """A single unparseable document must not kill the whole ingestion."""

        def selective_failure(path: Path, embedder=None):
            if path.stem == "alpha":
                raise RuntimeError("corrupt PDF")
            doc_id = f"doc-{path.stem}"
            meta = DocumentMeta(
                doc_id=doc_id, filename=path.name, title=path.stem, sha256="x", page_count=1
            )
            return meta, [_fake_chunk(doc_id, 0)]

        monkeypatch.setattr("app.rag.ingest.chunk_document", selective_failure)
        monkeypatch.setattr("app.rag.ingest._doc_id_for", lambda p: f"doc-{p.stem}")
        fake_store._chunks = []

        report = ingest_directory(corpus_dir, store=fake_store, embedder=fake_embedder)

        assert report.documents_processed == 1  # beta still succeeded
        assert len(report.failures) == 1
        assert "corrupt PDF" in report.failures[0]

    def test_records_duration(self, corpus_dir, fake_store, fake_embedder, patched_chunker) -> None:
        fake_store._chunks = []
        report = ingest_directory(corpus_dir, store=fake_store, embedder=fake_embedder)
        assert report.duration_s >= 0.0


class TestUpsertValidation:
    def test_mismatched_counts_rejected(self, fake_store) -> None:
        with pytest.raises(ValueError, match="mismatch"):
            fake_store.upsert_chunks([_fake_chunk("d", 0)], [])
