"""drug-info-mcp -- drug reference lookups via RxNorm and openFDA.

Run standalone:

    python -m mcp_servers.drug_info

Tools:
    lookup_drug            -- normalise a drug name to RxNorm (RxCUI, ingredients)
    get_drug_interactions  -- interaction text from the openFDA product label
    get_adverse_reactions  -- adverse-reaction / warning text from the label

Both upstreams are public and need no API key.

A note on scope: NLM **retired the RxNav drug-interaction API in January 2024**,
so interactions come from the `drug_interactions` section of the openFDA product
label rather than from a curated interaction graph. That is label text, not a
pairwise interaction check -- the tool descriptions say so, and the agent must
not present it as one.

Dosage sections are deliberately never returned. Dosing is the single most
dangerous thing this system could get wrong, and it is handled upstream by the
safety guardrail, which refuses such questions before generation.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import httpx
from app.logging_config import configure_logging, get_logger
from mcp.server.fastmcp import FastMCP

configure_logging(stream=sys.stderr)
logger = get_logger(__name__)

RXNAV_BASE = "https://rxnav.nlm.nih.gov/REST"
OPENFDA_LABEL = "https://api.fda.gov/drug/label.json"
TIMEOUT = 15.0

DISCLAIMER = (
    "Reference information from the manufacturer's product label. Not personalised "
    "advice. Confirm with a pharmacist or prescribing clinician."
)

mcp: FastMCP = FastMCP(
    name="drug-info",
    instructions=(
        "Look up drug reference information from RxNorm and the openFDA product "
        "label database. Provides interaction and adverse-reaction text as "
        "published on the label. Does NOT provide dosing, and must never be used "
        "to recommend a dose or to decide whether a specific patient can take a "
        "specific drug."
    ),
)


async def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.get(url, params=params)
        if resp.status_code == 404:
            return {}
        resp.raise_for_status()
        return dict(resp.json())


async def _label_section(drug: str, section: str) -> tuple[list[str], str | None]:
    """Return ``(section_texts, resolved_name)`` from the openFDA label."""
    # Try brand name, then generic; labels are indexed under both.
    for field in ("openfda.brand_name", "openfda.generic_name"):
        try:
            data = await _get_json(
                OPENFDA_LABEL,
                {"search": f'{field}:"{drug}"', "limit": 1},
            )
        except httpx.HTTPStatusError:
            continue

        results = data.get("results") or []
        if not results:
            continue

        record = results[0]
        texts = record.get(section)
        openfda = record.get("openfda", {})
        names = openfda.get("generic_name") or openfda.get("brand_name") or []
        resolved = names[0] if names else drug
        if texts:
            return [str(t) for t in texts], str(resolved)
        return [], str(resolved)

    return [], None


@mcp.tool(
    description=(
        "Normalise a drug name to RxNorm. Returns the RxCUI identifier and the "
        "standardised name. Use first to confirm a drug name is real and to "
        "resolve brand names to generic ingredients."
    )
)
async def lookup_drug(name: str) -> str:
    """Resolve a drug name via RxNorm."""
    if not name or not name.strip():
        return json.dumps({"error": "name must not be empty"})

    try:
        data = await _get_json(f"{RXNAV_BASE}/rxcui.json", {"name": name, "search": "2"})
        ids = (data.get("idGroup") or {}).get("rxnormId") or []

        if not ids:
            approx = await _get_json(
                f"{RXNAV_BASE}/approximateTerm.json", {"term": name, "maxEntries": 3}
            )
            candidates = (approx.get("approximateGroup") or {}).get("candidate") or []
            return json.dumps(
                {
                    "found": False,
                    "query": name,
                    "suggestions": [c.get("name") for c in candidates if c.get("name")],
                },
                indent=2,
            )

        rxcui = ids[0]
        props = await _get_json(f"{RXNAV_BASE}/rxcui/{rxcui}/properties.json", {})
        p = props.get("properties") or {}
        return json.dumps(
            {
                "found": True,
                "query": name,
                "rxcui": rxcui,
                "name": p.get("name"),
                "synonym": p.get("synonym"),
                "tty": p.get("tty"),
            },
            indent=2,
        )
    except Exception as exc:
        logger.error("rxnorm_lookup_failed", drug=name, error=str(exc))
        return json.dumps({"error": f"RxNorm lookup failed: {exc}", "found": False})


@mcp.tool(
    description=(
        "Get the drug-interactions section of a drug's openFDA product label. "
        "This is label text describing interactions the manufacturer documented "
        "-- it is NOT a pairwise interaction checker and does not account for a "
        "specific patient's medication list. Never present it as a personalised "
        "interaction check."
    )
)
async def get_drug_interactions(drug: str) -> str:
    """Interaction text from the product label."""
    if not drug or not drug.strip():
        return json.dumps({"error": "drug must not be empty"})

    try:
        texts, resolved = await _label_section(drug, "drug_interactions")
    except Exception as exc:
        logger.error("openfda_interactions_failed", drug=drug, error=str(exc))
        return json.dumps({"error": f"openFDA lookup failed: {exc}"})

    if resolved is None:
        return json.dumps({"found": False, "drug": drug, "reason": "no label found"})

    return json.dumps(
        {
            "found": bool(texts),
            "drug": drug,
            "resolved_name": resolved,
            "source": "openFDA product label (drug_interactions)",
            "is_pairwise_check": False,
            "interactions": [t[:4000] for t in texts[:3]],
            "disclaimer": DISCLAIMER,
        },
        indent=2,
    )


@mcp.tool(
    description=(
        "Get adverse reactions and warnings from a drug's openFDA product label. "
        "Reference text only -- not a prediction about any individual."
    )
)
async def get_adverse_reactions(drug: str) -> str:
    """Adverse-reaction and warning text from the product label."""
    if not drug or not drug.strip():
        return json.dumps({"error": "drug must not be empty"})

    try:
        adverse, resolved = await _label_section(drug, "adverse_reactions")
        warnings, _ = await _label_section(drug, "warnings")
    except Exception as exc:
        logger.error("openfda_adverse_failed", drug=drug, error=str(exc))
        return json.dumps({"error": f"openFDA lookup failed: {exc}"})

    if resolved is None:
        return json.dumps({"found": False, "drug": drug, "reason": "no label found"})

    return json.dumps(
        {
            "found": bool(adverse or warnings),
            "drug": drug,
            "resolved_name": resolved,
            "source": "openFDA product label",
            "adverse_reactions": [t[:3000] for t in adverse[:2]],
            "warnings": [t[:3000] for t in warnings[:2]],
            "disclaimer": DISCLAIMER,
        },
        indent=2,
    )


def main() -> None:
    logger.info("starting_mcp_server", server="drug-info")
    asyncio.run(mcp.run_stdio_async())


if __name__ == "__main__":
    main()
