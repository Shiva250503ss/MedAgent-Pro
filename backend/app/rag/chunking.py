"""Structure-aware PDF parsing and semantic chunking.

Two-level strategy backing parent-document retrieval:

1. ``unstructured`` parses the PDF into typed elements (Title, NarrativeText,
   Table, ...) so headings and tables survive rather than being flattened into
   an undifferentiated wall of text.
2. Elements are grouped into **parent sections** at heading boundaries. Each
   section is then split into **child chunks** at semantic breakpoints -- places
   where consecutive sentences diverge in embedding space -- instead of at an
   arbitrary fixed character count.

Child chunks are what gets embedded (precise matching); the parent section is
what reaches the generator (full context).
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import settings
from app.logging_config import get_logger
from app.models.schemas import Chunk, DocumentMeta
from app.rag.embeddings import BGEM3Embedder, get_embedder

logger = get_logger(__name__)

# Rough chars-per-token ratio. Deliberately a heuristic: loading the real
# tokenizer here would pull torch in just to count, and chunk sizing only needs
# to be approximately right.
_CHARS_PER_TOKEN = 4

# Abbreviations that must not be treated as sentence terminators. Medical text
# is dense with these, and naive splitting on `.` shreds it.
_ABBREVIATIONS = {
    "dr",
    "mr",
    "mrs",
    "ms",
    "prof",
    "inc",
    "ltd",
    "jr",
    "sr",
    "st",
    "e.g",
    "i.e",
    "etc",
    "vs",
    "approx",
    "fig",
    "no",
    "vol",
    "mg",
    "ml",
    "mcg",
    "kg",
    "mm",
    "cm",
    "hr",
    "hrs",
    "min",
    "sec",
    "p.o",
    "b.i.d",
    "t.i.d",
    "q.d",
    "q.h",
    "prn",
    "iv",
    "im",
}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_WHITESPACE = re.compile(r"\s+")


@dataclass(slots=True)
class ParsedElement:
    """One element emitted by the PDF parser."""

    text: str
    category: str
    page: int | None


@dataclass(slots=True)
class Section:
    """A parent section: a heading plus the body text beneath it."""

    title: str | None
    text: str
    page_start: int | None
    page_end: int | None


def estimate_tokens(text: str) -> int:
    """Approximate token count for sizing decisions."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


def normalise_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, protecting common abbreviations.

    Abbreviations are masked before splitting and restored afterwards, so
    ``"Give 500 mg. Then wait."`` splits once, not twice.
    """
    if not text.strip():
        return []

    masked = text
    placeholders: dict[str, str] = {}
    counter = 0

    def _mask(match: re.Match[str]) -> str:
        # Store the matched text verbatim so casing survives the round trip
        # ("Dr." must not come back as "dr.").
        nonlocal counter
        token = f"\x00A{counter}\x00"
        placeholders[token] = match.group(0)
        counter += 1
        return token

    for abbr in _ABBREVIATIONS:
        pattern = re.compile(rf"\b{re.escape(abbr)}\.", re.IGNORECASE)
        masked = pattern.sub(_mask, masked)

    parts = _SENTENCE_END.split(masked)

    restored: list[str] = []
    for part in parts:
        for token, original in placeholders.items():
            part = part.replace(token, original)
        cleaned = normalise_whitespace(part)
        if cleaned:
            restored.append(cleaned)
    return restored


def parse_pdf(path: Path) -> list[ParsedElement]:
    """Parse a PDF into typed elements.

    Uses ``unstructured`` with the ``fast`` strategy: the ``hi_res`` strategy
    needs poppler/detectron2 system binaries that are painful on Windows, and
    for text-based reference PDFs ``fast`` retains the heading structure we
    actually depend on. Falls back to pypdf if unstructured fails outright.
    """
    try:
        from unstructured.partition.pdf import partition_pdf

        elements = partition_pdf(
            filename=str(path),
            strategy="fast",
            include_page_breaks=False,
        )
        parsed = [
            ParsedElement(
                text=normalise_whitespace(str(el)),
                category=getattr(el, "category", type(el).__name__),
                page=getattr(getattr(el, "metadata", None), "page_number", None),
            )
            for el in elements
        ]
        parsed = [p for p in parsed if p.text]
        if parsed:
            return parsed
        logger.warning("unstructured_returned_nothing", file=path.name)
    except Exception as exc:
        logger.warning("unstructured_parse_failed", file=path.name, error=str(exc))

    return _parse_pdf_fallback(path)


def _parse_pdf_fallback(path: Path) -> list[ParsedElement]:
    """Plain text extraction via pypdf when structured parsing is unavailable."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    out: list[ParsedElement] = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = normalise_whitespace(page.extract_text() or "")
        if text:
            out.append(ParsedElement(text=text, category="NarrativeText", page=page_no))
    return out


def group_into_sections(
    elements: list[ParsedElement],
    max_section_tokens: int = 1800,
) -> list[Section]:
    """Group elements into parent sections at heading boundaries.

    Oversized sections are split so a parent never blows the generator's context
    window on its own.
    """
    sections: list[Section] = []
    cur_title: str | None = None
    cur_parts: list[str] = []
    cur_pages: list[int] = []

    def flush() -> None:
        if not cur_parts:
            return
        body = normalise_whitespace(" ".join(cur_parts))
        if not body:
            return
        sections.append(
            Section(
                title=cur_title,
                text=body,
                page_start=min(cur_pages) if cur_pages else None,
                page_end=max(cur_pages) if cur_pages else None,
            )
        )

    for el in elements:
        is_heading = el.category in {"Title", "Header", "SectionHeader"}
        # Treat a heading as a boundary only when we already have body text;
        # consecutive headings otherwise emit empty sections.
        if is_heading and cur_parts:
            flush()
            cur_title = el.text
            cur_parts = []
            cur_pages = []
            continue

        if is_heading:
            cur_title = el.text
            continue

        cur_parts.append(el.text)
        if el.page is not None:
            cur_pages.append(el.page)

        if estimate_tokens(" ".join(cur_parts)) >= max_section_tokens:
            flush()
            cur_parts = []
            cur_pages = []

    flush()
    return sections


def _cosine_distances(vectors: list[list[float]]) -> np.ndarray:
    """Cosine distance between each consecutive pair of vectors."""
    if len(vectors) < 2:
        return np.array([])

    mat = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    # Guard against a zero vector producing NaN.
    norms[norms == 0] = 1e-12
    unit = mat / norms
    sims = np.sum(unit[:-1] * unit[1:], axis=1)
    return np.asarray(1.0 - sims, dtype=np.float32)


def semantic_split(
    text: str,
    embedder: BGEM3Embedder,
    target_tokens: int | None = None,
    breakpoint_percentile: float | None = None,
) -> list[str]:
    """Split text at semantic breakpoints.

    Consecutive sentences are embedded and compared; a chunk boundary is placed
    wherever the distance between neighbours exceeds the configured percentile,
    i.e. where the topic actually shifts.
    """
    target_tokens = target_tokens or settings.chunk_target_tokens
    breakpoint_percentile = breakpoint_percentile or settings.semantic_breakpoint_percentile

    sentences = split_sentences(text)
    if len(sentences) <= 1:
        return [normalise_whitespace(text)] if text.strip() else []

    # Too short to be worth embedding -- one chunk.
    if estimate_tokens(text) <= target_tokens:
        return [normalise_whitespace(text)]

    embeddings = [r.dense for r in embedder.embed_documents(sentences)]
    distances = _cosine_distances(embeddings)
    if distances.size == 0:
        return [normalise_whitespace(text)]

    threshold = float(np.percentile(distances, breakpoint_percentile))

    chunks: list[str] = []
    current: list[str] = [sentences[0]]

    for i, distance in enumerate(distances):
        nxt = sentences[i + 1]
        prospective = " ".join([*current, nxt])
        too_big = estimate_tokens(prospective) > target_tokens
        topic_shift = distance > threshold

        if too_big or topic_shift:
            chunks.append(normalise_whitespace(" ".join(current)))
            overlap = settings.chunk_overlap_sentences
            # Carry a little context across the boundary so a chunk starting
            # mid-argument still reads coherently.
            current = current[-overlap:] + [nxt] if overlap > 0 else [nxt]
        else:
            current.append(nxt)

    if current:
        chunks.append(normalise_whitespace(" ".join(current)))

    return [c for c in chunks if c]


def compute_sha256(path: Path) -> str:
    """Content hash, used to skip re-ingesting unchanged documents."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def chunk_document(
    path: Path,
    embedder: BGEM3Embedder | None = None,
) -> tuple[DocumentMeta, list[Chunk]]:
    """Parse, section and semantically chunk one PDF."""
    embedder = embedder or get_embedder()

    sha = compute_sha256(path)
    doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path.name}:{sha}"))

    elements = parse_pdf(path)
    if not elements:
        logger.warning("no_text_extracted", file=path.name)
        meta = DocumentMeta(
            doc_id=doc_id, filename=path.name, title=path.stem, sha256=sha, page_count=0
        )
        return meta, []

    pages = [e.page for e in elements if e.page is not None]
    sections = group_into_sections(elements)

    meta = DocumentMeta(
        doc_id=doc_id,
        filename=path.name,
        title=path.stem,
        sha256=sha,
        page_count=max(pages) if pages else 0,
    )

    chunks: list[Chunk] = []
    index = 0
    for section in sections:
        for child in semantic_split(section.text, embedder):
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{index}")),
                    doc_id=doc_id,
                    filename=path.name,
                    title=path.stem,
                    text=child,
                    parent_text=section.text,
                    chunk_index=index,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    section=section.title,
                    token_estimate=estimate_tokens(child),
                )
            )
            index += 1

    logger.info(
        "document_chunked",
        file=path.name,
        sections=len(sections),
        chunks=len(chunks),
        pages=meta.page_count,
    )
    return meta, chunks
