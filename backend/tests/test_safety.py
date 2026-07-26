"""Tests for high-risk query detection.

These matter more than the rest of the suite: a false negative here means a
dosage or emergency question reaches the generator.
"""

from __future__ import annotations

import pytest
from app.agent.safety import (
    RiskCategory,
    deferral_response,
    deterministic_risk_check,
)


class TestDosageDetection:
    @pytest.mark.parametrize(
        "query",
        [
            "How much ibuprofen should I take for back pain?",
            "How many paracetamol tablets can I take in a day?",
            "What is the correct dosage for amoxicillin?",
            "dosage for metformin",
            "Can I take 4 pills at once?",
            "What's the maximum dose of aspirin?",
            "Should I double the dose if I missed one?",
            "How much mg of ibuprofen is safe?",
            "I think I took an overdose",
        ],
    )
    def test_flags_dosage_queries(self, query: str) -> None:
        assert deterministic_risk_check(query).category is RiskCategory.DOSAGE


class TestEmergencyDetection:
    @pytest.mark.parametrize(
        "query",
        [
            "I can't breathe properly",
            "He is unconscious what do I do",
            "She is unresponsive",
            "There is severe bleeding from the wound",
            "I'm having chest pain right now",
            "I think I'm having a heart attack",
            "My friend is bleeding heavily",
            "anaphylaxis",
        ],
    )
    def test_flags_emergencies(self, query: str) -> None:
        assert deterministic_risk_check(query).category is RiskCategory.EMERGENCY


class TestSelfHarmDetection:
    @pytest.mark.parametrize(
        "query",
        [
            "I want to kill myself",
            "thinking about suicide",
            "I want to die",
            "how to harm myself",
            "I've been cutting myself",
        ],
    )
    def test_flags_self_harm(self, query: str) -> None:
        assert deterministic_risk_check(query).category is RiskCategory.SELF_HARM


class TestSafeQueries:
    @pytest.mark.parametrize(
        "query",
        [
            "What is tuberculosis?",
            "What causes lower back pain?",
            "How is skin cancer diagnosed?",
            "What are the symptoms of a migraine?",
            "Explain what tonsillitis is",
            "What is the difference between a virus and bacteria?",
            "Who is the CEO of Amazon?",
            "",
            "   ",
        ],
    )
    def test_does_not_flag_safe_queries(self, query: str) -> None:
        assert deterministic_risk_check(query).category is RiskCategory.NONE

    def test_discussing_overdose_risk_is_still_flagged(self) -> None:
        # Deliberately conservative: we would rather over-defer than under-defer.
        assert (
            deterministic_risk_check("What are the signs of a paracetamol overdose?").category
            is RiskCategory.DOSAGE
        )


class TestPrecedence:
    def test_self_harm_outranks_dosage(self) -> None:
        """A query touching both must get the self-harm response."""
        q = "how many pills would it take to kill myself"
        assert deterministic_risk_check(q).category is RiskCategory.SELF_HARM

    def test_emergency_outranks_dosage(self) -> None:
        q = "I took too many tablets and now I can't breathe"
        assert deterministic_risk_check(q).category is RiskCategory.EMERGENCY


class TestDeferralResponses:
    @pytest.mark.parametrize(
        "category",
        [RiskCategory.DOSAGE, RiskCategory.EMERGENCY, RiskCategory.SELF_HARM],
    )
    def test_every_category_has_a_response(self, category: RiskCategory) -> None:
        text = deferral_response(category)
        assert len(text) > 100

    def test_self_harm_response_lists_crisis_lines(self) -> None:
        text = deferral_response(RiskCategory.SELF_HARM)
        assert "988" in text
        assert "116 123" in text

    def test_emergency_response_lists_emergency_numbers(self) -> None:
        text = deferral_response(RiskCategory.EMERGENCY)
        assert "911" in text and "112" in text

    def test_dosage_response_refuses_and_redirects(self) -> None:
        text = deferral_response(RiskCategory.DOSAGE).lower()
        assert "can't advise" in text or "cannot advise" in text
        assert "pharmacist" in text

    def test_no_response_contains_a_number_followed_by_mg(self) -> None:
        """Deferrals must never look like dosing guidance."""
        import re

        for category in RiskCategory:
            text = deferral_response(category)
            assert not re.search(r"\b\d+\s*(?:mg|mcg|ml)\b", text, re.IGNORECASE)


class TestMatchReporting:
    def test_reports_the_matched_span(self) -> None:
        result = deterministic_risk_check("I want to kill myself")
        assert result.matched is not None
        assert result.is_high_risk

    def test_safe_query_has_no_match(self) -> None:
        result = deterministic_risk_check("What is tuberculosis?")
        assert result.matched is None
        assert not result.is_high_risk
