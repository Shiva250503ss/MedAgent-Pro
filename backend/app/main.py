"""FastAPI application entrypoint."""

from __future__ import annotations

import asyncio
import sys
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

# psycopg's async driver cannot run on Windows' default ProactorEventLoop, which
# the Postgres checkpointer needs. This helps when `app.main` is imported before
# a loop exists (pytest, scripts), but NOT under `uvicorn app.main:app` -- that
# imports this module from inside its own running loop, far too late. Use
# `python run.py` on Windows, which sets the policy before the loop is created.
if sys.platform == "win32":  # pragma: no cover - platform specific
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from app import __version__
from app.agent.graph import agent_with_checkpointer
from app.api.admin import router as admin_router
from app.api.chat import router as chat_router
from app.api.routes import router
from app.config import settings
from app.logging_config import configure_logging, get_logger
from app.mcp_client import get_mcp_client
from app.rag.store import get_store

configure_logging()
logger = get_logger(__name__)

limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start-up / shut-down.

    Deliberately does not block start-up on a dependency being reachable: the
    service should come up and report unready via ``/ready`` rather than
    crash-loop while Postgres or Qdrant is still starting.
    """
    logger.info(
        "starting",
        version=__version__,
        environment=settings.environment.value,
        model=settings.model_name,
    )

    store = get_store()
    if await store.health():
        logger.info("qdrant_connected", url=settings.qdrant_url)
    else:
        logger.warning("qdrant_unavailable_at_startup", url=settings.qdrant_url)

    # MCP servers are subprocesses plus a handshake -- far too expensive to
    # start per request, so they live for the process lifetime.
    #
    # `include_heavy` is False: medical-kb loads the embedding and reranking
    # models and this process already holds them for in-process retrieval; on a
    # 4GB GPU both copies do not fit. That server stays fully usable by external
    # MCP clients -- see mcp_servers/medical_kb.py.
    mcp_client = get_mcp_client()
    app.state.mcp = mcp_client
    try:
        await mcp_client.connect(include_heavy=False)
    except Exception as exc:
        logger.error("mcp_connect_failed", error=str(exc), exc_info=True)

    # The checkpointer owns a connection pool, so it is opened for the process
    # lifetime rather than per request.
    app.state.agent = None
    checkpointer_cm = None
    try:
        checkpointer_cm = agent_with_checkpointer(mcp_client=mcp_client)
        app.state.agent = await checkpointer_cm.__aenter__()
        logger.info("agent_ready", checkpointer="postgres")
    except Exception as exc:
        logger.error("agent_init_failed", error=str(exc), exc_info=True)
        checkpointer_cm = None

    yield

    if checkpointer_cm is not None:
        try:
            await checkpointer_cm.__aexit__(None, None, None)
        except Exception as exc:
            logger.warning("checkpointer_close_failed", error=str(exc))

    await mcp_client.aclose()
    await store.aclose()
    store.close()
    logger.info("shutdown_complete")


app = FastAPI(
    title="MedAgent Pro",
    description="Agentic medical RAG assistant with grounded, cited answers.",
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.state.limiter = limiter
# slowapi's handler is typed against its own exception rather than the broader
# `Exception` signature Starlette declares; the pairing is correct at runtime.
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Bind a request id to the log context and record latency."""
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        request_id=request_id,
        path=request.url.path,
        method=request.method,
    )

    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        logger.error("unhandled_exception", error=str(exc), exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "internal server error", "request_id": request_id},
            headers={"x-request-id": request_id},
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info("request_complete", status=response.status_code, duration_ms=elapsed_ms)
    response.headers["x-request-id"] = request_id
    return response


app.include_router(router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")


@app.get("/", tags=["system"])
async def root() -> dict[str, str]:
    return {
        "service": "MedAgent Pro",
        "version": __version__,
        "model": settings.model_name,
        "docs": "/docs",
    }
