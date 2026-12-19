"""FastAPI endpoints for policy ingestion, 3-agent audit/appeal execution, and session lookup."""

from __future__ import annotations

import logging
from typing import Optional
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel

from src.agents.pipeline import AppealPipeline
from src.config import Settings
from src.rag.embeddings import EmbeddingProvider
from src.rag.pdf_parser import chunk_policy_pages, extract_pdf_pages
from src.rag.pgvector_store import PolicyStore, index_policy_document
from src.schemas.appeal import PipelineResult

logger = logging.getLogger("appeal_engine.api")
router = APIRouter(prefix="/api/v1", tags=["appeal-engine"])


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    store_backend: str


class PolicyUploadResponse(BaseModel):
    policy_id: str
    page_count: int
    chunk_count: int
    store_backend: str


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_store_dep(request: Request) -> PolicyStore:
    return request.app.state.policy_store


def get_embedder_dep(request: Request) -> EmbeddingProvider:
    return request.app.state.embedder


def get_pipeline_dep(request: Request) -> AppealPipeline:
    return request.app.state.pipeline


@router.post(
    "/policies/upload",
    response_model=PolicyUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_policy(
    policy_file: UploadFile = File(..., description="Insurance policy PDF"),
    policy_id: Optional[str] = Form(default=None),
    settings: Settings = Depends(get_settings_dep),
    store: PolicyStore = Depends(get_store_dep),
    embedder: EmbeddingProvider = Depends(get_embedder_dep),
) -> PolicyUploadResponse:
    """Parse an insurance policy PDF page-by-page, embed chunks, and index in pgvector."""
    filename = policy_file.filename or "policy.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Policy document must be a PDF file (.pdf).",
        )

    pdf_bytes = await policy_file.read()
    try:
        pages = extract_pdf_pages(pdf_bytes, redact_pii=True)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    pid = (policy_id or f"POL-{uuid.uuid4().hex[:10]}").strip()
    chunks = chunk_policy_pages(
        policy_id=pid,
        pages=pages,
        max_chars=settings.chunk_max_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )
    chunk_count = index_policy_document(
        policy_id=pid,
        chunks=chunks,
        store=store,
        embedder=embedder,
        metadata={"filename": filename, "page_count": len(pages)},
    )
    logger.info("Indexed policy_id=%s pages=%d chunks=%d", pid, len(pages), chunk_count)
    return PolicyUploadResponse(
        policy_id=pid,
        page_count=len(pages),
        chunk_count=chunk_count,
        store_backend=store.backend_name,
    )


@router.post("/audit-and-appeal", response_model=PipelineResult)
async def run_audit_and_appeal(
    bill_file: UploadFile = File(..., description="Itemized medical bill (JSON or PDF)"),
    policy_file: Optional[UploadFile] = File(
        default=None, description="Insurance policy PDF (optional if policy_id is provided)"
    ),
    policy_id: Optional[str] = Form(default=None),
    session_id: Optional[str] = Form(default=None),
    settings: Settings = Depends(get_settings_dep),
    store: PolicyStore = Depends(get_store_dep),
    embedder: EmbeddingProvider = Depends(get_embedder_dep),
    pipeline: AppealPipeline = Depends(get_pipeline_dep),
) -> PipelineResult:
    """Upload 1 bill (JSON/PDF) + 1 policy (PDF or existing policy_id) and run the 3-agent pipeline."""
    resolved_policy_id = policy_id.strip() if policy_id else None

    if policy_file is not None:
        policy_filename = policy_file.filename or "policy.pdf"
        if not policy_filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Policy file must be a PDF (.pdf).",
            )
        policy_bytes = await policy_file.read()
        try:
            pages = extract_pdf_pages(policy_bytes, redact_pii=True)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        resolved_policy_id = resolved_policy_id or f"POL-{uuid.uuid4().hex[:10]}"
        chunks = chunk_policy_pages(
            policy_id=resolved_policy_id,
            pages=pages,
            max_chars=settings.chunk_max_chars,
            overlap_chars=settings.chunk_overlap_chars,
        )
        index_policy_document(
            policy_id=resolved_policy_id,
            chunks=chunks,
            store=store,
            embedder=embedder,
            metadata={"filename": policy_filename, "page_count": len(pages)},
        )
    elif not resolved_policy_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either a policy_file PDF or an already-indexed policy_id.",
        )
    elif not store.list_policy_pages(resolved_policy_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Policy {resolved_policy_id!r} was not found in the vector store.",
        )

    bill_bytes = await bill_file.read()
    bill_filename = bill_file.filename or "bill.json"
    if not bill_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded medical bill file is empty.",
        )

    try:
        return await pipeline.run(
            bill_bytes=bill_bytes,
            bill_filename=bill_filename,
            policy_id=resolved_policy_id,
            session_id=session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/sessions/{session_id}", response_model=PipelineResult)
async def get_session_result(
    session_id: str,
    pipeline: AppealPipeline = Depends(get_pipeline_dep),
) -> PipelineResult:
    """Retrieve a completed 3-agent pipeline result by session ID."""
    result = pipeline.get_session_result(session_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id!r} not found.",
        )
    return result
