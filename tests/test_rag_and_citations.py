"""Tests for PDF page-level RAG chunking, pgvector SQL query generation, and strict citation verification."""

from __future__ import annotations

from sqlalchemy.dialects import postgresql

from src.agents.policy_auditor import verify_audit_report_citations
from src.rag.pdf_parser import chunk_policy_pages, extract_pdf_pages
from src.rag.pgvector_store import PgVectorPolicyStore, PolicyChunkRecord
from src.schemas.audit import (
    AuditFinding,
    AuditReport,
    DiscrepancyType,
    PolicyCitation,
    Severity,
)


def test_policy_pdf_page_extraction_and_chunking(sample_policy_bytes: bytes) -> None:
    pages = extract_pdf_pages(sample_policy_bytes, redact_pii=True)
    assert len(pages) == 5
    assert [p.page_number for p in pages] == [1, 2, 3, 4, 5]
    assert "Prudent Layperson" in pages[0].text
    assert "Duplicate Charges" in pages[2].text

    chunks = chunk_policy_pages("POL-TEST", pages, max_chars=700, overlap_chars=80)
    assert len(chunks) >= 5
    assert all(1 <= c.page_number <= 5 for c in chunks)


def test_pgvector_sqlalchemy_cosine_distance_query_compilation() -> None:
    """Verify PgVectorPolicyStore compiles genuine pgvector cosine distance SQL (<=>)."""
    # Build statement without connecting to a live server by mocking __new__
    store = PgVectorPolicyStore.__new__(PgVectorPolicyStore)
    stmt = store.build_similarity_statement(
        policy_id="POL-TEST",
        query_embedding=[0.0] * 384,
        candidate_limit=10,
    )
    sql = str(stmt.compile(dialect=postgresql.dialect()))
    assert "policy_chunks" in sql
    assert "<=>" in sql
    assert PolicyChunkRecord.__tablename__ == "policy_chunks"


def test_citation_verification_accepts_verbatim_and_rejects_hallucinations(
    indexed_policy_store,
) -> None:
    store, _ = indexed_policy_store

    # Valid verbatim clause from page 1
    valid_quote = "Claims for emergency services may not be denied solely because prior authorization was not obtained before treatment or stabilization."
    assert store.verify_citation("POL-AEGIS-2026", 1, valid_quote) is True

    # Wrong page number (clause is on page 1, not page 4)
    assert store.verify_citation("POL-AEGIS-2026", 4, valid_quote) is False

    # Hallucinated / fabricated rule text
    fabricated_quote = "All out-of-network cosmetic procedures are reimbursed at 200 percent without limit."
    assert store.verify_citation("POL-AEGIS-2026", 1, fabricated_quote) is False

    # Verify AuditReport gate strips findings whose only citation is fabricated
    report = AuditReport(
        claim_reference="CLM-TEST",
        policy_id="POL-AEGIS-2026",
        total_billed=1000.0,
        total_disputed_amount=1000.0,
        total_line_items_audited=2,
        compliant_line_numbers=[2],
        findings=[
            AuditFinding(
                finding_id="FIND-VALID",
                line_numbers=[1],
                cpt_codes=["99284"],
                discrepancy_type=DiscrepancyType.WRONGFUL_DENIAL,
                severity=Severity.HIGH,
                billed_amount=500.0,
                expected_patient_liability=0.0,
                disputed_amount=500.0,
                summary="Emergency visit wrongfully denied for prior auth.",
                billing_rule_rationale="ER visits cannot require prior authorization.",
                citations=[
                    PolicyCitation(
                        page_number=1,
                        section="Section 1.2",
                        quoted_clause=valid_quote,
                    )
                ],
            ),
            AuditFinding(
                finding_id="FIND-HALLUCINATED",
                line_numbers=[2],
                cpt_codes=["99214"],
                discrepancy_type=DiscrepancyType.OVERCHARGE,
                severity=Severity.LOW,
                billed_amount=500.0,
                expected_patient_liability=0.0,
                disputed_amount=500.0,
                summary="Fabricated finding with hallucinated rule.",
                billing_rule_rationale="Hallucinated billing rationale for test.",
                citations=[
                    PolicyCitation(
                        page_number=1,
                        section="Fake Section",
                        quoted_clause=fabricated_quote,
                    )
                ],
            ),
        ],
    )

    verified = verify_audit_report_citations(report, store=store, drop_unverified=True)
    assert len(verified.findings) == 1
    assert verified.findings[0].finding_id == "FIND-VALID"
    assert verified.findings[0].citations[0].verified is True
    assert verified.total_disputed_amount == 500.0
