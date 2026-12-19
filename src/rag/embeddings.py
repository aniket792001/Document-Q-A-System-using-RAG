"""Embedding providers for policy RAG indexing and retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from src.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

# Domain synonym expansion helps match billing errors (e.g. "99284", "denied")
# to policy language (e.g. "emergency", "prior authorization", "duplicate").
_DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "emergency": ("er", "99281", "99282", "99283", "99284", "99285", "prudent", "layperson"),
    "prior": ("preauthorization", "authorization", "preauth"),
    "authorization": ("preauthorization", "prior", "preauth", "approval"),
    "duplicate": ("identical", "repeated", "twice", "modifier", "76", "77", "59"),
    "bundling": ("unbundling", "bundled", "ncci", "36415", "venipuncture", "component"),
    "venipuncture": ("36415", "blood", "draw", "bundling", "80053"),
    "network": ("contracted", "allowed", "balance", "billing", "cap", "in-network"),
    "overcharge": ("allowed", "contracted", "balance", "billing", "excess"),
    "mri": ("72148", "imaging", "radiology", "diagnostic"),
    "appeal": ("dispute", "reconsideration", "grievance", "180"),
}


class EmbeddingProvider(Protocol):
    """Protocol for text embedding backends."""

    dim: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into unit-normalized float vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        ...


class DeterministicHashEmbeddingProvider:
    """Offline, reproducible feature-hashed TF embedding provider with domain expansion.

    Produces L2-normalized vectors of fixed dimension `dim`, enabling deterministic
    cosine similarity in PostgreSQL pgvector without external model downloads.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _hash_token(self, token: str, weight: float, vec: list[float]) -> None:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        for i, tok in enumerate(tokens):
            self._hash_token(tok, 1.0, vec)
            if i + 1 < len(tokens):
                self._hash_token(f"{tok}_{tokens[i + 1]}", 0.7, vec)
            if tok in _DOMAIN_SYNONYMS:
                for syn in _DOMAIN_SYNONYMS[tok]:
                    self._hash_token(syn, 0.55, vec)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text)


class GeminiEmbeddingProvider:
    """Google GenAI embedding provider backed by text-embedding-004."""

    def __init__(self, api_key: str, dim: int = 384, model: str = "text-embedding-004") -> None:
        from google import genai
        from google.genai import types

        self.dim = dim
        self._model = model
        self._client = genai.Client(api_key=api_key)
        self._types = types

    @staticmethod
    def _normalize(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            resp = self._client.models.embed_content(
                model=self._model,
                contents=text,
                config=self._types.EmbedContentConfig(output_dimensionality=self.dim),
            )
            values = list(resp.embeddings[0].values)
            vectors.append(self._normalize(values))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


def get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Select Gemini embeddings when explicitly enabled with an API key, else deterministic."""
    if settings.use_llm_agents and settings.google_api_key:
        return GeminiEmbeddingProvider(
            api_key=settings.google_api_key,
            dim=settings.embedding_dim,
        )
    return DeterministicHashEmbeddingProvider(dim=settings.embedding_dim)
