"""PostgreSQL + pgvector policy RAG store (with explicit in-memory fallback)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import re
from typing import Any, Optional, Protocol

from pgvector.sqlalchemy import Vector
from sqlalchemy import Integer, String, Text, create_engine, delete, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.types import JSON

from src.config import Settings
from src.rag.embeddings import EmbeddingProvider
from src.rag.pdf_parser import PolicyChunk, verify_verbatim_quote

logger = logging.getLogger("appeal_engine.rag")
_TERM_RE = re.compile(r"[a-z0-9]{2,}")


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for policy RAG storage."""


class PolicyChunkRecord(Base):
    """ORM model mapped to PostgreSQL table `policy_chunks` with pgvector column."""

    __tablename__ = "policy_chunks"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    policy_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    section: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(384), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


@dataclass(frozen=True, slots=True)
class PolicySearchResult:
    """Retrieved policy chunk with similarity score and page provenance."""

    chunk_id: str
    policy_id: str
    page_number: int
    section: Optional[str]
    content: str
    similarity_score: float


class PolicyStore(Protocol):
    """Interface shared by PostgreSQL pgvector store and in-memory test fallback."""

    backend_name: str

    def index_chunks(
        self,
        policy_id: str,
        chunks: list[PolicyChunk],
        embeddings: list[list[float]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        ...

    def search(
        self,
        policy_id: str,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[PolicySearchResult]:
        ...

    def get_page_text(self, policy_id: str, page_number: int) -> str:
        ...

    def verify_citation(self, policy_id: str, page_number: int, quoted_clause: str) -> bool:
        ...

    def list_policy_pages(self, policy_id: str) -> list[int]:
        ...


def _keyword_overlap_boost(query_text: str, content: str) -> float:
    q_terms = set(_TERM_RE.findall(query_text.lower()))
    if not q_terms:
        return 0.0
    c_terms = set(_TERM_RE.findall(content.lower()))
    overlap = len(q_terms & c_terms) / len(q_terms)
    return min(0.25, overlap * 0.25)


class PgVectorPolicyStore:
    """Production RAG store backed by PostgreSQL + pgvector cosine distance."""

    backend_name = "postgresql+pgvector"

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        self.database_url = database_url
        self.embedding_dim = embedding_dim
        self.engine: Engine = create_engine(database_url, pool_pre_ping=True)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(self.engine)

    def index_chunks(
        self,
        policy_id: str,
        chunks: list[PolicyChunk],
        embeddings: list[list[float]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")
        meta = metadata or {}
        with self.SessionLocal() as session:
            session.execute(
                delete(PolicyChunkRecord).where(PolicyChunkRecord.policy_id == policy_id)
            )
            records = [
                PolicyChunkRecord(
                    id=chunk.chunk_id,
                    policy_id=policy_id,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    embedding=embedding,
                    metadata_json={**meta, "page_number": chunk.page_number},
                )
                for chunk, embedding in zip(chunks, embeddings, strict=True)
            ]
            session.add_all(records)
            session.commit()
        return len(chunks)

    def build_similarity_statement(
        self,
        policy_id: str,
        query_embedding: list[float],
        candidate_limit: int,
    ):
        """Build SQLAlchemy pgvector cosine distance query."""
        distance_expr = PolicyChunkRecord.embedding.cosine_distance(query_embedding).label(
            "cosine_distance"
        )
        return (
            select(PolicyChunkRecord, distance_expr)
            .where(PolicyChunkRecord.policy_id == policy_id)
            .order_by(distance_expr)
            .limit(candidate_limit)
        )

    def search(
        self,
        policy_id: str,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[PolicySearchResult]:
        stmt = self.build_similarity_statement(
            policy_id=policy_id,
            query_embedding=query_embedding,
            candidate_limit=max(top_k * 3, 12),
        )
        with self.SessionLocal() as session:
            rows = session.execute(stmt).all()

        results: list[PolicySearchResult] = []
        for record, distance in rows:
            cosine_sim = max(0.0, min(1.0, 1.0 - float(distance)))
            hybrid = min(1.0, cosine_sim + _keyword_overlap_boost(query_text, record.content))
            results.append(
                PolicySearchResult(
                    chunk_id=record.id,
                    policy_id=record.policy_id,
                    page_number=record.page_number,
                    section=record.section,
                    content=record.content,
                    similarity_score=round(hybrid, 4),
                )
            )
        results.sort(key=lambda r: r.similarity_score, reverse=True)
        return results[:top_k]

    def get_page_text(self, policy_id: str, page_number: int) -> str:
        stmt = (
            select(PolicyChunkRecord.content)
            .where(
                PolicyChunkRecord.policy_id == policy_id,
                PolicyChunkRecord.page_number == page_number,
            )
            .order_by(PolicyChunkRecord.chunk_index)
        )
        with self.SessionLocal() as session:
            parts = session.scalars(stmt).all()
        return " ".join(parts)

    def verify_citation(self, policy_id: str, page_number: int, quoted_clause: str) -> bool:
        page_text = self.get_page_text(policy_id, page_number)
        if not page_text:
            return False
        return verify_verbatim_quote(quoted_clause, page_text)

    def list_policy_pages(self, policy_id: str) -> list[int]:
        stmt = (
            select(PolicyChunkRecord.page_number)
            .where(PolicyChunkRecord.policy_id == policy_id)
            .distinct()
            .order_by(PolicyChunkRecord.page_number)
        )
        with self.SessionLocal() as session:
            return list(session.scalars(stmt).all())


class InMemoryPolicyStore:
    """In-memory cosine-similarity store mirroring PgVectorPolicyStore for offline tests."""

    backend_name = "inmemory_cosine_fallback"

    def __init__(self) -> None:
        self._policies: dict[str, list[tuple[PolicyChunk, list[float]]]] = {}

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return max(0.0, min(1.0, dot / (na * nb)))

    def index_chunks(
        self,
        policy_id: str,
        chunks: list[PolicyChunk],
        embeddings: list[list[float]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")
        self._policies[policy_id] = list(zip(chunks, embeddings, strict=True))
        return len(chunks)

    def search(
        self,
        policy_id: str,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[PolicySearchResult]:
        entries = self._policies.get(policy_id, [])
        scored: list[PolicySearchResult] = []
        for chunk, emb in entries:
            cos_sim = self._cosine_similarity(query_embedding, emb)
            hybrid = min(1.0, cos_sim + _keyword_overlap_boost(query_text, chunk.content))
            scored.append(
                PolicySearchResult(
                    chunk_id=chunk.chunk_id,
                    policy_id=chunk.policy_id,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    content=chunk.content,
                    similarity_score=round(hybrid, 4),
                )
            )
        scored.sort(key=lambda r: r.similarity_score, reverse=True)
        return scored[:top_k]

    def get_page_text(self, policy_id: str, page_number: int) -> str:
        entries = self._policies.get(policy_id, [])
        page_chunks = [c for c, _ in entries if c.page_number == page_number]
        page_chunks.sort(key=lambda c: c.chunk_index)
        return " ".join(c.content for c in page_chunks)

    def verify_citation(self, policy_id: str, page_number: int, quoted_clause: str) -> bool:
        page_text = self.get_page_text(policy_id, page_number)
        if not page_text:
            return False
        return verify_verbatim_quote(quoted_clause, page_text)

    def list_policy_pages(self, policy_id: str) -> list[int]:
        entries = self._policies.get(policy_id, [])
        return sorted({c.page_number for c, _ in entries})


def create_policy_store(settings: Settings) -> PolicyStore:
    """Create PostgreSQL + pgvector store, falling back to in-memory only if allowed."""
    try:
        store = PgVectorPolicyStore(
            database_url=settings.database_url,
            embedding_dim=settings.embedding_dim,
        )
        logger.info("Connected to %s policy store.", store.backend_name)
        return store
    except Exception as exc:
        if not settings.allow_inmemory_store_fallback:
            raise
        logger.warning(
            "PostgreSQL pgvector unavailable (%s); using in-memory cosine fallback store.",
            type(exc).__name__,
        )
        return InMemoryPolicyStore()


def index_policy_document(
    policy_id: str,
    chunks: list[PolicyChunk],
    store: PolicyStore,
    embedder: EmbeddingProvider,
    metadata: Optional[dict[str, Any]] = None,
) -> int:
    """Embed and index policy chunks into the configured vector store."""
    embeddings = embedder.embed_texts([c.content for c in chunks])
    return store.index_chunks(
        policy_id=policy_id,
        chunks=chunks,
        embeddings=embeddings,
        metadata=metadata,
    )
