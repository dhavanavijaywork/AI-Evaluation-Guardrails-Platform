"""FastAPI application entrypoint for TRUST-AI."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import dataset_routes, evaluation_routes, routes
from app.config import get_settings
from app.database.database import init_db
from app.utils.logging_config import get_logger, setup_logging

logger = get_logger("main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    settings.ensure_directories()
    init_db()
    logger.info(
        "TRUST-AI backend started",
        extra={
            "version": settings.app_version,
            "mode": settings.effective_evaluation_mode,
            "gemini_configured": settings.gemini_configured,
            "langfuse_configured": settings.langfuse_configured,
        },
    )
    yield
    logger.info("TRUST-AI backend shutting down")


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="TRUST-AI — AI Evaluation, Observability & Guardrails Platform",
        description=(
            "Production-style evaluation engine for testing AI responses, detecting hallucinations, "
            "validating citations, enforcing configurable guardrails, evaluating RAG pipelines, "
            "running regression suites, and tracking metrics with optional Gemini & Langfuse integrations."
        ),
        version=settings.app_version,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.exception_handler(Exception)
    async def generic_error_handler(_request: Request, exc: Exception):
        logger.error("Unhandled API exception", extra={"error_type": type(exc).__name__})
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred. Check server logs for details."},
        )

    application.include_router(routes.router)
    application.include_router(evaluation_routes.router)
    application.include_router(dataset_routes.router)

    @application.get("/", tags=["System"])
    def root():
        return {
            "service": "TRUST-AI",
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/health",
            "mode": settings.effective_evaluation_mode,
        }

    return application


app = create_app()
