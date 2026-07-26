"""Import-time compatibility shims for RAGAS.

Isolated here so the workaround is one obvious, documented place rather than
scattered through the harness -- and so it is easy to delete once upstream
catches up.
"""

from __future__ import annotations

import importlib.util
import sys
import types


def patch_ragas_imports() -> list[str]:
    """Make ``import ragas`` work against current langchain packages.

    ragas 0.4.3 imports ``langchain_community.chat_models.vertexai`` at module
    scope. langchain-community 0.4.x (now sunset) removed that module, so the
    import chain dies before ragas is usable.

    A stub is registered rather than pinning langchain-community backwards:
    this project never imports langchain-community itself -- it is purely a
    transitive dependency -- and downgrading a shared package to satisfy a
    dev-only tool would be the wrong trade. The placeholder is never
    instantiated; ragas only needs the symbol to exist for an isinstance check
    against a provider we do not use.

    Returns the names of shims applied, for logging.
    """
    applied: list[str] = []

    if importlib.util.find_spec("langchain_community") is None:
        return applied

    missing_vertexai = (
        importlib.util.find_spec("langchain_community.chat_models") is not None
        and importlib.util.find_spec("langchain_community.chat_models.vertexai") is None
    )
    if missing_vertexai and "langchain_community.chat_models.vertexai" not in sys.modules:
        module = types.ModuleType("langchain_community.chat_models.vertexai")

        class ChatVertexAI:
            """Placeholder for a provider this project does not use."""

        module.ChatVertexAI = ChatVertexAI  # type: ignore[attr-defined]
        sys.modules["langchain_community.chat_models.vertexai"] = module
        applied.append("langchain_community.chat_models.vertexai")

    return applied
