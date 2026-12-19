"""Shared pytest fixtures for synthetic policy PDFs, bills, and FastAPI test client."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings
from src.rag.embeddings import DeterministicHashEmbeddingProvider
from src.rag.pdf_parser import chunk_policy_pages, extract_pdf_pages
from src.rag.pgvector_store import InMemoryPolicyStore, index_policy_document

SAMPLE_DATA_DIR = Path(__file__).resolve().parent / "sample_data"


@pytest.fixture(scope="session")
def sample_policy_bytes() -> bytes:
    return (SAMPLE_DATA_DIR / "sample_policy.pdf").read_bytes()


@pytest.fixture(scope="session")
def sample_bill_json_bytes() -> bytes:
    return (SAMPLE_DATA_DIR / "sample_bill.json").read_bytes()


@pytest.fixture(scope="session")
def sample_bill_pdf_bytes() -> bytes:
    return (SAMPLE_DATA_DIR / "sample_bill.pdf").read_bytes()


@pytest.fixture
def indexed_policy_store(sample_policy_bytes: bytes):
    """Return an InMemoryPolicyStore pre-indexed with the 5-page synthetic policy PDF."""
    store = InMemoryPolicyStore()
    embedder = DeterministicHashEmbeddingProvider(dim=384)
    pages = extract_pdf_pages(sample_policy_bytes, redact_pii=True)
    chunks = chunk_policy_pages(policy_id="POL-AEGIS-2026", pages=pages)
    index_policy_document(
        policy_id="POL-AEGIS-2026",
        chunks=chunks,
        store=store,
        embedder=embedder,
    )
    return store, embedder


@pytest.fixture
def api_client() -> TestClient:
    """FastAPI TestClient configured with deterministic offline mode and fallback store."""
    cfg = Settings(
        database_url="postgresql+psycopg://postgres:postgres@127.0.0.1:59999/unavailable",
        allow_inmemory_store_fallback=True,
        use_llm_agents=False,
    )
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        yield client
