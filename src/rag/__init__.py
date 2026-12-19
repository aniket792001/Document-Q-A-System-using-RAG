"""RAG pipeline components: PDF page parsing, embeddings, pgvector store, and billing rules."""

from src.rag.billing_rules import BillingIssueCandidate, detect_billing_candidates
from src.rag.embeddings import (
    DeterministicHashEmbeddingProvider,
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    get_embedding_provider,
)
from src.rag.pdf_parser import (
    PageText,
    PolicyChunk,
    chunk_policy_pages,
    extract_best_verbatim_clause,
    extract_pdf_pages,
    normalize_whitespace,
    verify_verbatim_quote,
)
from src.rag.pgvector_store import (
    InMemoryPolicyStore,
    PgVectorPolicyStore,
    PolicyChunkRecord,
    PolicySearchResult,
    PolicyStore,
    create_policy_store,
)

__all__ = [
    "BillingIssueCandidate",
    "DeterministicHashEmbeddingProvider",
    "EmbeddingProvider",
    "GeminiEmbeddingProvider",
    "InMemoryPolicyStore",
    "PageText",
    "PgVectorPolicyStore",
    "PolicyChunk",
    "PolicyChunkRecord",
    "PolicySearchResult",
    "PolicyStore",
    "chunk_policy_pages",
    "create_policy_store",
    "detect_billing_candidates",
    "extract_best_verbatim_clause",
    "extract_pdf_pages",
    "get_embedding_provider",
    "normalize_whitespace",
    "verify_verbatim_quote",
]
