"""Policy Auditor Agent: cross-checks extracted bills against RAG policy clauses with strict citation verification."""

from __future__ import annotations

import logging
from typing import Any, AsyncGenerator

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.tools import FunctionTool
from google.genai import types

from src.rag.billing_rules import BillingIssueCandidate, detect_billing_candidates
from src.rag.embeddings import EmbeddingProvider
from src.rag.pdf_parser import extract_best_verbatim_clause
from src.rag.pgvector_store import PolicyStore
from src.schemas.audit import AuditFinding, AuditReport, PolicyCitation
from src.schemas.bill import ExtractedMedicalBill

logger = logging.getLogger("appeal_engine.policy_auditor")


def verify_audit_report_citations(
    report: AuditReport,
    store: PolicyStore,
    drop_unverified: bool = True,
) -> AuditReport:
    """Strictly verify every PolicyCitation against stored policy pages.

    Non-negotiable rule: Every flagged error must include an exact page number
    and verbatim quoted clause from the policy document. Zero hallucinated rules.
    """
    verified_findings: list[AuditFinding] = []
    notes: list[str] = [report.auditor_notes] if report.auditor_notes else []

    for finding in report.findings:
        valid_citations: list[PolicyCitation] = []
        for citation in finding.citations:
            is_valid = store.verify_citation(
                policy_id=report.policy_id,
                page_number=citation.page_number,
                quoted_clause=citation.quoted_clause,
            )
            if is_valid:
                valid_citations.append(citation.model_copy(update={"verified": True}))
            else:
                logger.warning(
                    "Rejected unverified policy citation on finding=%s page=%d",
                    finding.finding_id,
                    citation.page_number,
                )

        if valid_citations:
            verified_findings.append(
                finding.model_copy(update={"citations": valid_citations})
            )
        elif not drop_unverified:
            raise ValueError(
                f"Finding {finding.finding_id} has zero verifiable policy citations."
            )
        else:
            notes.append(
                f"Suppressed unverified candidate {finding.finding_id}: no verbatim policy clause matched."
            )

    flagged_lines = {ln for f in verified_findings for ln in f.line_numbers}
    total_disputed = round(sum(f.disputed_amount for f in verified_findings), 2)

    return report.model_copy(
        update={
            "findings": verified_findings,
            "total_disputed_amount": total_disputed,
            "all_citations_verified": True,
            "auditor_notes": " ".join(n for n in notes if n).strip(),
            "compliant_line_numbers": [
                ln for ln in report.compliant_line_numbers if ln not in flagged_lines
            ],
        }
    )


def _find_verified_citation_for_candidate(
    candidate: BillingIssueCandidate,
    policy_id: str,
    store: PolicyStore,
    embedder: EmbeddingProvider,
    top_k: int = 5,
) -> list[PolicyCitation]:
    query_vec = embedder.embed_query(candidate.rag_query)
    hits = store.search(
        policy_id=policy_id,
        query_text=candidate.rag_query,
        query_embedding=query_vec,
        top_k=top_k,
    )

    citations: list[PolicyCitation] = []
    seen_pages: set[int] = set()
    for hit in hits:
        if hit.page_number in seen_pages:
            continue
        clause = extract_best_verbatim_clause(hit.content, candidate.keywords, max_sentences=2)
        if store.verify_citation(policy_id, hit.page_number, clause):
            citations.append(
                PolicyCitation(
                    page_number=hit.page_number,
                    section=hit.section,
                    quoted_clause=clause,
                    chunk_id=hit.chunk_id,
                    similarity_score=hit.similarity_score,
                    verified=True,
                )
            )
            seen_pages.add(hit.page_number)
        if len(citations) >= 2:
            break
    return citations


def audit_bill_against_policy(
    bill: ExtractedMedicalBill,
    policy_id: str,
    store: PolicyStore,
    embedder: EmbeddingProvider,
    top_k: int = 5,
) -> AuditReport:
    """Cross-check extracted medical bill items against indexed policy RAG clauses."""
    candidates = detect_billing_candidates(bill)
    findings: list[AuditFinding] = []
    ungrounded_notes: list[str] = []

    for candidate in candidates:
        citations = _find_verified_citation_for_candidate(
            candidate=candidate,
            policy_id=policy_id,
            store=store,
            embedder=embedder,
            top_k=top_k,
        )
        if not citations:
            ungrounded_notes.append(
                f"Skipped {candidate.finding_id} ({candidate.discrepancy_type.value}): "
                "no verifiable policy clause found in indexed document."
            )
            continue

        findings.append(
            AuditFinding(
                finding_id=candidate.finding_id,
                line_numbers=candidate.line_numbers,
                cpt_codes=candidate.cpt_codes,
                discrepancy_type=candidate.discrepancy_type,
                severity=candidate.severity,
                billed_amount=candidate.billed_amount,
                expected_patient_liability=candidate.expected_patient_liability,
                disputed_amount=candidate.disputed_amount,
                summary=candidate.summary,
                billing_rule_rationale=candidate.billing_rule_rationale,
                citations=citations,
            )
        )

    flagged_lines = {ln for f in findings for ln in f.line_numbers}
    compliant_lines = [
        item.line_number
        for item in bill.line_items
        if item.line_number not in flagged_lines
    ]

    report = AuditReport(
        claim_reference=bill.claim_reference,
        policy_id=policy_id,
        total_billed=bill.total_billed,
        total_disputed_amount=round(sum(f.disputed_amount for f in findings), 2),
        total_line_items_audited=len(bill.line_items),
        compliant_line_numbers=compliant_lines,
        findings=findings,
        all_citations_verified=True,
        auditor_notes=" ".join(ungrounded_notes)
        or f"Audited {len(bill.line_items)} line items against policy {policy_id} via {store.backend_name}.",
    )
    return verify_audit_report_citations(report, store=store)


def build_policy_auditor_adk_agent(
    model: str,
    store: PolicyStore,
    embedder: EmbeddingProvider,
    policy_id: str,
    top_k: int = 5,
) -> LlmAgent:
    """Build the Google ADK LlmAgent for RAG-backed policy auditing."""

    def search_policy_clauses(query: str) -> list[dict[str, Any]]:
        """Retrieve relevant policy clauses with exact page numbers from pgvector RAG."""
        vec = embedder.embed_query(query)
        hits = store.search(policy_id=policy_id, query_text=query, query_embedding=vec, top_k=top_k)
        return [
            {
                "chunk_id": h.chunk_id,
                "page_number": h.page_number,
                "section": h.section,
                "similarity_score": h.similarity_score,
                "content": h.content,
            }
            for h in hits
        ]

    def verify_policy_citation(page_number: int, quoted_clause: str) -> dict[str, Any]:
        """Verify that quoted_clause appears verbatim on page_number of the policy PDF."""
        ok = store.verify_citation(
            policy_id=policy_id,
            page_number=page_number,
            quoted_clause=quoted_clause,
        )
        return {"verified": ok, "page_number": page_number}

    return LlmAgent(
        name="policy_auditor_agent",
        model=model,
        description="Audits extracted medical bill items against pgvector policy clauses with verifiable citations.",
        instruction=(
            "You are the Medical Bill Policy Auditor Agent. "
            "Inspect `extracted_bill` in session state for wrongful denials, duplicate CPT charges, "
            "unbundled component charges, and in-network rate/balance-billing violations. "
            "Use `search_policy_clauses` to retrieve exact policy text and `verify_policy_citation` "
            "to confirm EVERY quoted_clause appears verbatim on the cited page_number. "
            "NEVER invent or paraphrase a policy clause. Zero hallucinated rules."
        ),
        tools=[
            FunctionTool(func=search_policy_clauses),
            FunctionTool(func=verify_policy_citation),
        ],
        output_schema=AuditReport,
        output_key="audit_report",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )


class PolicyAuditorBaseAgent(BaseAgent):
    """Deterministic Google ADK BaseAgent wrapper for pgvector RAG policy auditing."""

    model_config = {"arbitrary_types_allowed": True}
    store: Any
    embedder: Any
    top_k: int = 5

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        bill = ExtractedMedicalBill.model_validate(ctx.session.state["extracted_bill"])
        policy_id: str = ctx.session.state["policy_id"]
        report = audit_bill_against_policy(
            bill=bill,
            policy_id=policy_id,
            store=self.store,
            embedder=self.embedder,
            top_k=self.top_k,
        )
        payload = report.model_dump(mode="json")

        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            f"Completed policy audit for claim {report.claim_reference}: "
                            f"{len(report.findings)} verified findings, "
                            f"${report.total_disputed_amount:,.2f} disputed."
                        )
                    )
                ],
            ),
            actions=EventActions(state_delta={"audit_report": payload}),
        )
