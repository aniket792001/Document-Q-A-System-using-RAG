"""FastAPI entrypoint and dependency wiring for the Automated Medical Bill Appeal Engine."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.agents.pipeline import AppealPipeline
from src.api.routes import HealthResponse, router
from src.config import Settings, get_settings
from src.privacy import configure_pii_safe_logging
from src.rag.embeddings import get_embedding_provider
from src.rag.pgvector_store import create_policy_store


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application with initialized RAG and ADK pipeline."""
    cfg = settings or get_settings()
    configure_pii_safe_logging()

    store = create_policy_store(cfg)
    embedder = get_embedding_provider(cfg)
    pipeline = AppealPipeline(settings=cfg, store=store, embedder=embedder)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.settings = cfg
        fastapi_app.state.policy_store = store
        fastapi_app.state.embedder = embedder
        fastapi_app.state.pipeline = pipeline
        yield

    application = FastAPI(
        title="Automated Medical Bill & Insurance Claim Appeal Engine",
        version=cfg.app_version,
        description=(
            "Stateful 3-agent Google ADK + PostgreSQL/pgvector RAG system that audits "
            "itemized medical bills and drafts evidence-backed appeal letters with verifiable policy citations."
        ),
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.policy_store = store
    application.state.embedder = embedder
    application.state.pipeline = pipeline

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    async def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app_name=cfg.app_name,
            version=cfg.app_version,
            store_backend=store.backend_name,
        )

    application.include_router(router)
    return application


app = create_app()
