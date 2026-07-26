"""web-search-mcp -- web search for out-of-scope questions.

Run standalone:

    python -m mcp_servers.web_search

Tools:
    web_search  -- search the web and return ranked results with URLs

Backed by Tavily when ``TAVILY_API_KEY`` is set, falling back to Wikipedia,
which needs no key. The fallback exists so the out-of-scope branch degrades to
something useful rather than erroring on a fresh clone -- and so the tool
contract is identical either way, with the source named in the response.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import httpx
from app.config import settings
from app.logging_config import configure_logging, get_logger
from mcp.server.fastmcp import FastMCP

configure_logging(stream=sys.stderr)
logger = get_logger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
TIMEOUT = 20.0

mcp: FastMCP = FastMCP(
    name="web-search",
    instructions=(
        "Search the web for questions outside the medical knowledge base. "
        "Returns ranked results with titles, URLs and snippets. Use only for "
        "non-medical questions -- medical questions belong to the medical-kb "
        "server, whose corpus is curated and citable."
    ),
)


async def _tavily(query: str, max_results: int) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.post(
            TAVILY_URL,
            json={
                "api_key": settings.tavily_api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",
            },
        )
        resp.raise_for_status()
        data = resp.json()

    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": (r.get("content") or "")[:600],
            "score": r.get("score"),
        }
        for r in (data.get("results") or [])
    ]


async def _wikipedia(query: str, max_results: int) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.get(
            WIKIPEDIA_API,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json",
            },
            headers={"User-Agent": "MedAgentPro/0.1 (portfolio project)"},
        )
        resp.raise_for_status()
        hits = (resp.json().get("query") or {}).get("search") or []

    import re

    out: list[dict[str, Any]] = []
    for h in hits:
        title = h.get("title", "")
        # The API returns snippets with HTML highlight markup.
        snippet = re.sub(r"<[^>]+>", "", h.get("snippet", ""))
        out.append(
            {
                "title": title,
                "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                "snippet": snippet,
                "score": None,
            }
        )
    return out


@mcp.tool(
    description=(
        "Search the web. Returns ranked results with title, URL and snippet. "
        "Use for questions outside the medical corpus."
    )
)
async def web_search(query: str, max_results: int = 5) -> str:
    """Search the web, preferring Tavily and falling back to Wikipedia."""
    if not query or not query.strip():
        return json.dumps({"error": "query must not be empty", "results": []})

    max_results = max(1, min(max_results, 10))
    provider = "tavily" if settings.tavily_api_key else "wikipedia"

    try:
        if provider == "tavily":
            results = await _tavily(query, max_results)
        else:
            results = await _wikipedia(query, max_results)
    except Exception as exc:
        logger.warning("web_search_failed", provider=provider, error=str(exc))
        # A Tavily outage or bad key should not leave the branch with nothing.
        if provider == "tavily":
            try:
                results = await _wikipedia(query, max_results)
                provider = "wikipedia (tavily failed)"
            except Exception as exc2:
                return json.dumps({"error": f"search failed: {exc2}", "results": []})
        else:
            return json.dumps({"error": f"search failed: {exc}", "results": []})

    logger.info("web_search", provider=provider, results=len(results))
    return json.dumps(
        {"query": query, "provider": provider, "count": len(results), "results": results},
        indent=2,
    )


def main() -> None:
    logger.info("starting_mcp_server", server="web-search")
    asyncio.run(mcp.run_stdio_async())


if __name__ == "__main__":
    main()
