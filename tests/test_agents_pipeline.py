"""End-to-end tests for the 3-agent Google ADK SequentialAgent pipeline."""

from __future__ import annotations

import pytest

from src.agents.extractor import extract_bill_from_json, extract_bill_from_pdf
from src.agents.pipeline import AppealPipeline
from src.config import Settings
from src.schemas.audit import DiscrepancyType


def test_extractor_parses_both_json_and_pdf_bills(
    sample_bill_json_bytes: bytes,
    sample_bill_pdf_bytes: bytes,
) -> None:
    json_bill = extract_bill_from_json(sample_bill_json_bytes)
    pdf_bill = extract_bill_from_pdf(sample_bill_pdf_bytes)

    assert json_bill.claim_reference == "CLM-2026-99412"
    assert pdf_bill.claim_reference == "CLM-2026-99412"
    assert len(json_bill.line_items) == 6
    assert len(pdf_bill.line_items) == 6
    assert [i.cpt_code for i in json_bill.line_items] == [
        i.cpt_code for i in pdf_bill.line_items
    ]
    assert json_bill.total_billed == pytest.approx(6565.0)
    assert pdf_bill.total_billed == pytest.approx(6565.0)


@pytest.mark.asyncio
async def test_adk_sequential_pipeline_end_to_end(
    indexed_policy_store,
    sample_bill_pdf_bytes: bytes,
) -> None:
    store, embedder = indexed_policy_store
    cfg = Settings(use_llm_agents=False)
    pipeline = AppealPipeline(settings=cfg, store=store, embedder=embedder)

    result = await pipeline.run(
        bill_bytes=sample_bill_pdf_bytes,
        bill_filename="sample_bill.pdf",
        policy_id="POL-AEGIS-2026",
        session_id="sess-test-001",
    )

    assert result.session_id == "sess-test-001"
    assert result.execution_mode == "adk_deterministic"
    assert result.citations_verified is True

    # Expected 4 discrepancies: ER denial (99284), Duplicate (80053), Unbundled (36415), Rate violation (72148)
    # Disputed total: $2,450 + $320 + $95 + ($2,440 - $190) = $5,115.00
    # Line 6 (99214) should remain compliant
    findings = result.audit_report.findings
    assert len(findings) == 4
    assert result.audit_report.total_disputed_amount == pytest.approx(5115.0)
    found_types = {f.discrepancy_type for f in findings}
    assert DiscrepancyType.WRONGFUL_DENIAL in found_types
    assert DiscrepancyType.DUPLICATE_CHARGE in found_types
    assert DiscrepancyType.UNBUNDLING in found_types
    assert DiscrepancyType.IN_NETWORK_RATE_VIOLATION in found_types
    assert 6 in result.audit_report.compliant_line_numbers

    # Every single finding citation must be verified against the exact page in the PDF
    for finding in findings:
        assert len(finding.citations) >= 1
        for citation in finding.citations:
            assert citation.verified is True
            assert store.verify_citation(
                "POL-AEGIS-2026", citation.page_number, citation.quoted_clause
            )

    # Check page accuracy of key findings
    er_finding = next(f for f in findings if f.discrepancy_type == DiscrepancyType.WRONGFUL_DENIAL)
    assert any(c.page_number == 1 for c in er_finding.citations)

    dup_finding = next(f for f in findings if f.discrepancy_type == DiscrepancyType.DUPLICATE_CHARGE)
    assert any(c.page_number == 3 for c in dup_finding.citations)

    unbundling_finding = next(f for f in findings if f.discrepancy_type == DiscrepancyType.UNBUNDLING)
    assert any(c.page_number == 3 for c in unbundling_finding.citations)

    rate_finding = next(f for f in findings if f.discrepancy_type == DiscrepancyType.IN_NETWORK_RATE_VIOLATION)
    assert any(c.page_number == 4 for c in rate_finding.citations)

    # Appeal letter must include the verified page numbers and quoted clauses
    letter = result.appeal_letter
    assert letter.all_citations_verified is True
    assert len(letter.arguments) == len(findings)
    assert "Policy Page 1" in letter.full_letter_markdown
    assert "Policy Page 3" in letter.full_letter_markdown
    assert "Policy Page 4" in letter.full_letter_markdown
    assert "CLM-2026-99412" in letter.full_letter_markdown

    # Stateful session lookup must return the stored result
    ca