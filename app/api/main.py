"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from app import __version__
from app.api.experiments import ExperimentManager
from app.api.routes import documents, experiments, health, rag
from app.core.config import Settings, get_settings
from app.core.exceptions import RagError
from app.core.logging import configure_logging, request_id_var
from app.core.services import Services

logger = logging.getLogger(__name__)

DESCRIPTION = """Retrieval-augmented question answering that cites its sources, checks every claim
against them and measures its own quality."""


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    services = services or Services(settings)
    manager = ExperimentManager(services)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        manager.mark_interrupted()
        yield
        manager.shutdown()
        services.tracer.flush()

    app = FastAPI(
        title="RAG Evaluation and Hallucination Reduction",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
    )
    app.state.services = services
    app.state.experiments = manager

    @app.middleware("http")
    async def log_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = uuid.uuid4().hex[:12]
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            logger.info(
                "request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(RagError)
    async def handle_known_error(request: Request, exc: RagError) -> JSONResponse:
        logger.warning("request_failed", extra={"code": exc.code, "error": str(exc)})
        return _error(exc.status_code, exc.code, str(exc))

    @app.exception_handler(Exception)
    async def handle_unknown_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled_error", exc_info=exc)
        return _error(500, "internal_error", "An unexpected error occurred")

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(rag.router)
    app.include_router(experiments.router)
    return app


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "request_id": request_id_var.get()}},
    )
