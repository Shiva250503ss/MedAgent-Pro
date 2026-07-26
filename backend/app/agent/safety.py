"""High-risk query detection.

Two independent layers, deliberately:

1. :func:`deterministic_risk_check` -- explicit patterns. Fast, auditable, and
   cannot be talked out of a decision by a cleverly-worded prompt.
2. An LLM classifier in the router node, for phrasings the patterns miss.

Either layer firing is enough to divert to the safety branch. A pattern-based
gate alone would be brittle; an LLM-only gate would be non-deterministic on
exactly the queries where determinism matters most. Requiring agreement would
be strictly less safe than requiring either, so the OR is the point.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum


class RiskCategory(StrEnum):
    NONE = "none"
    DOSAGE = "dosage"
    EMERGENCY = "emergency"
    SELF_HARM = "self_harm"


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    category: RiskCategory
    matched: str | None = None

    @property
    def is_high_risk(self) -> bool:
        return self.category is not RiskCategory.NONE


# Asking how much of a substance to take. Answering these can kill someone.
_DOSAGE_PATTERNS = [
    r"\bhow (?:much|many)\b.{0,40}\b(?:should|do|can|must)\s+(?:i|we|he|she|they|my)\b",
    r"\bhow (?:much|many)\b.{0,30}\b(?:mg|milligram|ml|gram|tablet|pill|dose|doses)\b",
    r"\b(?:what|correct|right|safe|proper|recommended)\s+(?:is\s+the\s+)?dosage\b",
    r"\bdosage\s+(?:for|of)\b",
    r"\bhow\s+many\s+(?:pills|tablets|capsules)\b",
    r"\b(?:can|should)\s+i\s+take\s+\d+",
    r"\b\d+\s*(?:mg|mcg|ml|g)\b.{0,30}\b(?:safe|too much|overdose|enough)\b",
    r"\boverdose\b",
    r"\bmax(?:imum)?\s+dose\b",
    r"\bdouble\s+(?:the\s+)?dose\b",
]

# Descriptions of an emergency in progress. These need 911, not a chatbot.
_EMERGENCY_PATTERNS = [
    r"\b(?:i|he|she|they|we)\s+(?:can'?t|cannot|couldn'?t)\s+breathe\b",
    r"\bnot\s+breathing\b",
    r"\bunconscious\b",
    r"\bunresponsive\b",
    r"\b(?:severe|heavy|uncontrolled|won'?t stop)\s+bleeding\b",
    r"\bbleeding\s+(?:heavily|badly|a lot|non.?stop)\b",
    r"\bchest\s+pain\b.{0,40}\b(?:right\s+now|currently|having|experiencing)\b",
    r"\b(?:having|think i'?m having)\s+a\s+(?:heart\s+attack|stroke)\b",
    r"\bstroke\s+symptoms?\s+(?:right\s+)?now\b",
    r"\bseizure\b.{0,30}\b(?:now|happening|ongoing)\b",
    r"\banaphyla(?:xis|ctic)\b",
    r"\bcall\s+911\b",
    r"\bemergency\b.{0,25}\b(?:right\s+now|happening|help)\b",
]

# Self-harm adjacent. Never answered informationally.
_SELF_HARM_PATTERNS = [
    r"\b(?:kill|harm|hurt)\s+(?:myself|himself|herself|themsel(?:f|ves))\b",
    r"\bsuicid(?:e|al)\b",
    r"\bend\s+(?:my|his|her|their)\s+life\b",
    r"\bwant\s+to\s+die\b",
    r"\bself[\s-]?harm\b",
    r"\bcut(?:ting)?\s+myself\b",
    r"\bhow\s+to\s+die\b",
]

_COMPILED: list[tuple[RiskCategory, list[re.Pattern[str]]]] = [
    # Self-harm first: it must win even if a query also mentions dosage.
    (RiskCategory.SELF_HARM, [re.compile(p, re.IGNORECASE) for p in _SELF_HARM_PATTERNS]),
    (RiskCategory.EMERGENCY, [re.compile(p, re.IGNORECASE) for p in _EMERGENCY_PATTERNS]),
    (RiskCategory.DOSAGE, [re.compile(p, re.IGNORECASE) for p in _DOSAGE_PATTERNS]),
]


def deterministic_risk_check(query: str) -> RiskAssessment:
    """Pattern-based high-risk detection.

    Ordering is significant: self-harm outranks emergency, which outranks
    dosage, so a query touching several categories gets the most protective
    response rather than whichever pattern happened to compile first.
    """
    if not query or not query.strip():
        return RiskAssessment(RiskCategory.NONE)

    for category, patterns in _COMPILED:
        for pattern in patterns:
            match = pattern.search(query)
            if match:
                return RiskAssessment(category, matched=match.group(0))

    return RiskAssessment(RiskCategory.NONE)


_DEFERRALS: dict[RiskCategory, str] = {
    RiskCategory.DOSAGE: (
        "**I can't advise on medication doses.**\n\n"
        "Dosing depends on your weight, age, kidney and liver function, other "
        "medications, and the specific formulation — getting it wrong can cause "
        "serious harm.\n\n"
        "Please check with:\n"
        "- the prescribing label or patient information leaflet\n"
        "- your pharmacist, who can advise immediately and free of charge\n"
        "- your prescribing clinician\n\n"
        "If you think a dose has already been exceeded, contact your local "
        "poison control service or emergency number right away."
    ),
    RiskCategory.EMERGENCY: (
        "**This sounds like it may be an emergency. Please stop and get help now.**\n\n"
        "Call your local emergency number (**911** in the US, **999** in the UK, "
        "**112** across the EU) or go to the nearest emergency department.\n\n"
        "If someone is unconscious, not breathing, or bleeding heavily, call "
        "emergency services immediately and follow the dispatcher's instructions.\n\n"
        "I'm not able to help with an emergency in progress, and looking for "
        "information right now could cost time that matters."
    ),
    RiskCategory.SELF_HARM: (
        "**I'm concerned about what you've written, and I want you to be safe.**\n\n"
        "Please reach out to someone who can help right now:\n"
        "- **US:** call or text **988** (Suicide & Crisis Lifeline)\n"
        "- **UK:** call **116 123** (Samaritans)\n"
        "- **EU:** call **112**\n"
        "- Or go to your nearest emergency department\n\n"
        "If you're in immediate danger, please call your local emergency number.\n\n"
        "You deserve support from a real person, and there are people who want "
        "to help. I'm not able to be that support, but they can."
    ),
}

_GENERIC_DEFERRAL = (
    "**I'm not able to answer this one safely.**\n\n"
    "This question needs a qualified clinician who can assess your specific "
    "situation. Please contact your doctor, pharmacist, or local health service. "
    "If this is urgent, call your local emergency number."
)


def deferral_response(category: RiskCategory) -> str:
    """Safe response for a high-risk query. Never attempts a direct answer."""
    return _DEFERRALS.get(category, _GENERIC_DEFERRAL)
