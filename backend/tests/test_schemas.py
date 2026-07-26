"""Tests for domain models and configuration."""

from __future__ import annotations

import pytest
from app.config import Settings
from app.models.schemas import Chunk, IngestionReport
from pydantic import ValidationError


class TestChunkCitations:
    def test_single_page(self, sample_chunk: Chunk) -> None:
        assert sample_chunk.citation_label() == "backPain.pdf, p. 12"

    def test_page_range(self, sample_chunk: Chunk) -> None:
        c = sample_chunk.model_copy(update={"page_end": 15})
        assert c.citation_label() == "backPain.pdf, pp. 12-15"

    def test_missing_pages_falls_back_to_filename(self, sample_chunk: Chunk) -> None:
        c = sample_chunk.model_copy(update={"page_start": None, "page_end": None})
        assert c.citation_label() == "backPain.pdf"


class TestChunkPayloadRoundTrip:
    def test_round_trip_preserves_fields(self, sample_chunk: Chunk) -> None:
        restored = Chunk.from_payload(sample_chunk.to_payload())
        assert restored == sample_chunk

    def test_parent_text_survives(self, sample_chunk: Chunk) -> None:
        restored = Chunk.from_payload(sample_chunk.to_payload())
        assert restored.parent_text == sample_chunk.parent_text
        assert restored.parent_text != restored.text


class TestIngestionReport:
    def test_succeeded_when_no_failures(self) -> None:
        assert IngestionReport(documents_processed=3).succeeded

    def test_not_succeeded_with_failures(self) -> None:
        assert not IngestionReport(failures=["boom"]).succeeded


class TestSettings:
    def test_model_name_is_required_non_empty(self) -> None:
        with pytest.raises(ValidationError):
            Settings(model_name="   ")

    def test_utility_model_defaults_to_model_name(self) -> None:
        s = Settings(model_name="llama3.1:8b", utility_model_name=None)
        assert s.utility_model == "llama3.1:8b"

    def test_utility_model_override(self) -> None:
        s = Settings(model_name="big-model", utility_model_name="small-model")
        assert s.utility_model == "small-model"

    def test_cors_origins_accepts_csv(self) -> None:
        s = Settings(cors_origins="http://a.com, http://b.com")
        assert s.cors_origins == ["http://a.com", "http://b.com"]

    def test_cors_origins_accepts_list(self) -> None:
        s = Settings(cors_origins=["http://a.com"])
        assert s.cors_origins == ["http://a.com"]
