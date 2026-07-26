"""Tests for sentence splitting, sectioning and semantic chunking."""

from __future__ import annotations

from app.rag.chunking import (
    ParsedElement,
    estimate_tokens,
    group_into_sections,
    normalise_whitespace,
    semantic_split,
    split_sentences,
)


class TestSplitSentences:
    def test_splits_on_terminators(self) -> None:
        text = "Back pain is common. It usually resolves. See a doctor if severe."
        assert len(split_sentences(text)) == 3

    def test_does_not_split_on_medical_abbreviations(self) -> None:
        # The naive `split on '.'` bug this guards against would yield 4+.
        text = "Give 500 mg. of paracetamol. Repeat every 6 hrs. as needed."
        sentences = split_sentences(text)
        assert all("mg" not in s or "mg." in s for s in sentences)
        assert len(sentences) <= 3

    def test_preserves_abbreviation_text(self) -> None:
        text = "Consult Dr. Smith immediately. Do not delay."
        joined = " ".join(split_sentences(text))
        assert "Dr. Smith" in joined

    def test_empty_input(self) -> None:
        assert split_sentences("") == []
        assert split_sentences("    ") == []

    def test_single_sentence(self) -> None:
        assert len(split_sentences("A single statement without terminator")) == 1


class TestNormaliseWhitespace:
    def test_collapses_runs(self) -> None:
        assert normalise_whitespace("a  \n\t b   c") == "a b c"

    def test_strips_edges(self) -> None:
        assert normalise_whitespace("  padded  ") == "padded"


class TestEstimateTokens:
    def test_scales_with_length(self) -> None:
        assert estimate_tokens("a" * 400) > estimate_tokens("a" * 40)

    def test_never_zero(self) -> None:
        assert estimate_tokens("") >= 1


class TestGroupIntoSections:
    def test_groups_body_under_heading(self) -> None:
        elements = [
            ParsedElement("Symptoms", "Title", 1),
            ParsedElement("Pain radiates down the leg.", "NarrativeText", 1),
            ParsedElement("Treatment", "Title", 2),
            ParsedElement("Rest and gentle movement help.", "NarrativeText", 2),
        ]
        sections = group_into_sections(elements)
        assert len(sections) == 2
        assert sections[0].title == "Symptoms"
        assert "radiates" in sections[0].text
        assert sections[1].title == "Treatment"

    def test_tracks_page_range(self) -> None:
        elements = [
            ParsedElement("Overview", "Title", 3),
            ParsedElement("First part.", "NarrativeText", 3),
            ParsedElement("Second part.", "NarrativeText", 5),
        ]
        sections = group_into_sections(elements)
        assert sections[0].page_start == 3
        assert sections[0].page_end == 5

    def test_consecutive_headings_do_not_emit_empty_sections(self) -> None:
        elements = [
            ParsedElement("Chapter 1", "Title", 1),
            ParsedElement("Subsection", "Title", 1),
            ParsedElement("Actual body text here.", "NarrativeText", 1),
        ]
        sections = group_into_sections(elements)
        assert len(sections) == 1
        # The nearest preceding heading wins.
        assert sections[0].title == "Subsection"

    def test_splits_oversized_section(self) -> None:
        big = ParsedElement("word " * 500, "NarrativeText", 1)
        sections = group_into_sections([big, big, big], max_section_tokens=200)
        assert len(sections) > 1

    def test_empty_input(self) -> None:
        assert group_into_sections([]) == []


class TestSemanticSplit:
    def test_short_text_is_single_chunk(self, fake_embedder) -> None:
        chunks = semantic_split("One short sentence.", fake_embedder)
        assert len(chunks) == 1

    def test_long_text_splits(self, fake_embedder) -> None:
        text = " ".join(f"Distinct medical sentence number {i}." for i in range(60))
        chunks = semantic_split(text, fake_embedder, target_tokens=50)
        assert len(chunks) > 1

    def test_respects_target_size(self, fake_embedder) -> None:
        text = " ".join(f"Sentence about condition {i}." for i in range(40))
        chunks = semantic_split(text, fake_embedder, target_tokens=40)
        # Allow generous headroom: a single long sentence can exceed the target,
        # and overlap adds a sentence back on each boundary.
        assert all(estimate_tokens(c) < 200 for c in chunks)

    def test_no_content_lost(self, fake_embedder) -> None:
        text = " ".join(f"Fact number {i} about symptoms." for i in range(30))
        chunks = semantic_split(text, fake_embedder, target_tokens=40)
        joined = " ".join(chunks)
        for i in (0, 15, 29):
            assert f"Fact number {i} " in joined + " "

    def test_empty_text(self, fake_embedder) -> None:
        assert semantic_split("", fake_embedder) == []
