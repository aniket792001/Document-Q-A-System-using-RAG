"""Page-aware PDF text extraction, clause chunking, and verbatim citation verification."""

from __future__ import annotations

from dataclasses import dataclass
import io
import re
from typing import Optional

import pdfplumber
from pypdf import PdfReader

from src.privacy import redact_pii_text


@dataclass(frozen=True, slots=True)
class PageText:
    """Extracted text for a single 1-based PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class PolicyChunk:
    """Chunk of policy text anchored to a specific 1-based page number and section."""

    chunk_id: str
    policy_id: str
    page_number: int
    section: Optional[str]
    chunk_index: int
    content: str


_SECTION_HEADING_RE = re.compile(
    r"^(?:section\s+\d+(?:\.\d+)*[:.\-\s]+.+|[A-Z][A-Za-z0-9 &/\-]{4,70}:?)$"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def normalize_whitespace(text: str) -> str:
    """Collapse arbitrary whitespace/newlines to single spaces for reliable substring checks."""
    return re.sub(r"\s+", " ", text).strip()


def extract_pdf_pages(pdf_bytes: bytes, redact_pii: bool = True) -> list[PageText]:
    """Extract text page-by-page (1-based page numbers) from a PDF byte stream."""
    if not pdf_bytes:
        raise ValueError("Uploaded PDF payload is empty.")

    pages: list[PageText] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            raw_text = page.extract_text() or ""
            # Also capture table rows if extract_text missed structured tabular cells
            if not raw_text.strip():
                tables = page.extract_tables() or []
                rows = [
                    " | ".join(cell or "" for cell in row)
                    for table in tables
                    for row in table
                ]
                raw_text = "\n".join(rows)
            if redact_pii:
                raw_text = redact_pii_text(raw_text)
            pages.append(PageText(page_number=idx, text=raw_text.strip()))

    # Fallback to pypdf if pdfplumber extracted nothing at all
    if not any(p.text for p in pages):
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            if redact_pii:
                raw_text = redact_pii_text(raw_text)
            pages.append(PageText(page_number=idx, text=raw_text.strip()))

    non_empty_pages = [p for p in pages if p.text]
    if not non_empty_pages:
        raise ValueError("No extractable text found in the uploaded PDF.")
    return non_empty_pages


def _detect_section_heading(paragraph: str, current_section: Optional[str]) -> Optional[str]:
    first_line = paragraph.splitlines()[0].strip() if paragraph else ""
    if not first_line:
        return current_section
    if first_line.lower().startswith("section ") or (
        len(first_line) <= 72
        and _SECTION_HEADING_RE.match(first_line)
        and not first_line.endswith(".")
    ):
        return first_line.rstrip(":")
    return current_section


def chunk_policy_pages(
    policy_id: str,
    pages: list[PageText],
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[PolicyChunk]:
    """Split extracted pages into page-anchored chunks without crossing page boundaries.

    Keeping chunks strictly within a single page guarantees every retrieved chunk
    carries an exact 1-based page_number.
    """
    chunks: list[PolicyChunk] = []
    global_idx = 0

    for page in pages:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", page.text) if p.strip()]
        if not paragraphs:
            paragraphs = [page.text.strip()]

        current_section: Optional[str] = None
        buffer = ""

        for para in paragraphs:
            current_section = _detect_section_heading(para, current_section)
            clean_para = normalize_whitespace(para)
            if not clean_para:
                continue

            if not buffer:
                buffer = clean_para
            elif len(buffer) + 1 + len(clean_para) <= max_chars:
                buffer = f"{buffer} {clean_para}"
            else:
                chunks.append(
                    PolicyChunk(
                        chunk_id=f"{policy_id}:p{page.page_number}:c{global_idx}",
                        policy_id=policy_id,
                        page_number=page.page_number,
                        section=current_section,
                        chunk_index=global_idx,
                        content=buffer,
                    )
                )
                global_idx += 1
                overlap = buffer[-overlap_chars:].strip() if overlap_chars > 0 else ""
                if overlap and len(overlap) + 1 + len(clean_para) <= max_chars:
                    buffer = f"{overlap} {clean_para}"
                else:
                    buffer = clean_para

        if buffer:
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{policy_id}:p{page.page_number}:c{global_idx}",
                    policy_id=policy_id,
                    page_number=page.page_number,
                    section=current_section,
                    chunk_index=global_idx,
                    content=buffer,
                )
            )
            global_idx += 1

    return chunks


def verify_verbatim_quote(quoted_clause: str, page_text: str) -> bool:
    """Return True iff quoted_clause appears verbatim (modulo whitespace) in page_text."""
    norm_quote = normalize_whitespace(quoted_clause)
    norm_page = normalize_whitespace(page_text)
    if len(norm_quote) < 15:
        return False
    return norm_quote in norm_page


def extract_best_verbatim_clause(chunk_text: str, keywords: list[str], max_sentences: int = 2) -> str:
    """Extract 1-2 verbatim sentences from chunk_text that best match the query keywords."""
    normalized = normalize_whitespace(chunk_text)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized) if len(s.strip()) >= 15]
    if not sentences:
        return normalized[:350]

    kw_lower = [k.lower() for k in keywords if k]
    scored: list[tuple[int, int, str]] = []
    for idx, sentence in enumerate(sentences):
        s_low = sentence.lower()
        hits = sum(1 for k in kw_lower if k in s_low)
        scored.append((hits, -idx, sentence))

    scored.sort(reverse=True)
    best_idx = -scored[0][1]
    selected = sentences[best_idx : best_idx + max_sentences]
    clause = " ".join(selected).strip()
    if len(clause) < 15:
        return normalized[:350]
    return clause
