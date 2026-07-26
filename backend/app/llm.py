"""LLM access.

Every generation call in the system resolves its model tag from
:attr:`Settings.model_name`, so swapping the base model for a fine-tuned GGUF is
a one-line ``.env`` change. Nothing here hardcodes a model name.
"""

from __future__ import annotations

import json
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

# Cache by (model, temperature) -- constructing ChatOllama is cheap but the
# underlying httpx client is not, and reusing it keeps connections warm.
_clients: dict[tuple[str, float], ChatOllama] = {}


def get_llm(model: str | None = None, temperature: float | None = None) -> ChatOllama:
    """Return a (cached) ChatOllama bound to the configured model."""
    model = model or settings.model_name
    temperature = settings.llm_temperature if temperature is None else temperature

    key = (model, temperature)
    if key not in _clients:
        logger.info("creating_llm_client", model=model, temperature=temperature)
        _clients[key] = ChatOllama(
            model=model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
            num_ctx=settings.llm_num_ctx,
            client_kwargs={"timeout": settings.llm_timeout_s},
        )
    return _clients[key]


def get_utility_llm(temperature: float = 0.0) -> ChatOllama:
    """LLM for mechanical graph work (routing, grading, rewriting).

    Deterministic by default -- these are classification calls, not prose.
    """
    return get_llm(model=settings.utility_model, temperature=temperature)


def _coerce(schema: type[T], result: object) -> T:
    """Turn whatever the backend returned into a ``schema`` instance."""
    if isinstance(result, schema):
        return result
    if isinstance(result, dict):
        return schema.model_validate(result)
    if isinstance(result, str):
        return schema.model_validate_json(_extract_json(result))
    raise TypeError(f"unexpected structured-output type: {type(result)!r}")


def _extract_json(text: str) -> str:
    """Pull the first JSON object out of a reply.

    Smaller models like to wrap JSON in prose or ```json fences.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        if cleaned.lstrip().lower().startswith("json"):
            cleaned = cleaned.lstrip()[4:]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


async def _json_mode_call(
    schema: type[T], system: str, human: str, model: str, temperature: float
) -> T:
    """Ask for raw JSON and parse it ourselves.

    Fallback for schemas the backend's native structured output cannot handle.
    Ollama returns ``None`` for some schema shapes (enums combined with list
    fields, in particular) rather than erroring, so retrying the same call is
    pointless -- this takes a different route entirely.
    """
    llm = get_llm(model=model, temperature=temperature)
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    instruction = (
        f"{system}\n\n"
        f"Reply with a single JSON object matching this schema, and nothing "
        f"else -- no prose, no code fences:\n{schema_json}"
    )
    response = await llm.bind(format="json").ainvoke(
        [SystemMessage(content=instruction), HumanMessage(content=human)]
    )
    content = response.content
    text = "".join(str(p) for p in content) if isinstance(content, list) else str(content)
    return schema.model_validate_json(_extract_json(text))


async def structured_call(
    schema: type[T],
    system: str,
    human: str,
    *,
    model: str | None = None,
    temperature: float = 0.0,
    retries: int = 1,
    fallback: T | None = None,
) -> T:
    """Call the LLM and coerce the reply into ``schema``.

    Tries the backend's native structured output first, then falls back to
    JSON-mode prompting with manual parsing. The two paths fail for different
    reasons, so trying both beats retrying either -- measured: llama3.1:8b
    returns ``None`` for ``FaithfulnessCheck`` on every native attempt, and
    three identical retries cost ~90s each for nothing.

    A caller-supplied ``fallback`` keeps a parse failure from taking down the
    graph; safety-critical callers pass a *conservative* one.
    """
    resolved = model or settings.utility_model
    last_error: Exception | None = None

    # 1. Native structured output.
    try:
        llm = get_llm(model=resolved, temperature=temperature)
        return _coerce(
            schema,
            await llm.with_structured_output(schema).ainvoke(
                [SystemMessage(content=system), HumanMessage(content=human)]
            ),
        )
    except Exception as exc:
        last_error = exc
        logger.info(
            "structured_native_failed_trying_json_mode",
            schema=schema.__name__,
            error=str(exc),
        )

    # 2. JSON mode with manual parsing.
    for attempt in range(retries + 1):
        try:
            return await _json_mode_call(schema, system, human, resolved, temperature)
        except Exception as exc:
            last_error = exc
            logger.warning(
                "structured_json_mode_failed",
                schema=schema.__name__,
                attempt=attempt + 1,
                error=str(exc),
            )

    if fallback is not None:
        logger.error(
            "structured_call_using_fallback",
            schema=schema.__name__,
            error=str(last_error),
        )
        return fallback

    raise RuntimeError(
        f"structured call for {schema.__name__} failed via both paths"
    ) from last_error


async def text_call(
    system: str,
    human: str,
    *,
    model: str | None = None,
    temperature: float | None = None,
) -> str:
    """Plain text generation."""
    llm = get_llm(model=model, temperature=temperature)
    response = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=human)])
    content = response.content
    if isinstance(content, list):  # some providers return content blocks
        return "".join(str(part) for part in content)
    return str(content)


async def check_model_available(model: str | None = None) -> tuple[bool, str]:
    """Verify the configured model is actually pulled in Ollama."""
    import httpx

    model = model or settings.model_name
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            resp.raise_for_status()
            tags = {m.get("name", "") for m in resp.json().get("models", [])}
        if model in tags:
            return True, "ok"
        return False, f"model {model!r} not pulled; available: {sorted(t for t in tags if t)}"
    except Exception as exc:
        return False, f"ollama unreachable: {exc}"


def reset_clients() -> None:
    """Drop cached clients (used by tests)."""
    _clients.clear()
