"""Server entrypoint.

Use this rather than `uvicorn app.main:app` on Windows.

psycopg's async driver refuses to run on Windows' default ProactorEventLoop,
which the Postgres checkpointer needs. The policy must be swapped *before* the
event loop is created -- and `uvicorn app.main:app` imports the application
from inside its already-running loop, so a module-level fix in `app.main`
happens too late to help. Setting it here, before `uvicorn.run`, is early
enough.

On Linux (including the Docker image) this is a no-op and plain uvicorn works.
"""

from __future__ import annotations

import asyncio
import sys

if sys.platform == "win32":  # pragma: no cover - platform specific
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import uvicorn
from app.config import settings


def main() -> None:
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.environment.value == "local",
        log_config=None,  # structlog owns formatting
    )


if __name__ == "__main__":
    main()
