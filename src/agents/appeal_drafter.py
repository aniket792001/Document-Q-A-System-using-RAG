"""Appeal Drafter Agent: generates a formal, citation-backed insurance appeal letter."""

from __future__ import annotations

from datetime import date
import logging
from typing import Any, AsyncGenerator

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from src.rag.pgvector_store import PolicyStore
from src.schemas.appeal import AppealArgument, AppealLetter
from src.schemas.audit import AuditFinding, AuditReport, DiscrepancyType
from src.schemas.bill import ExtractedMedicalBill

logger = logging.getLogger("appeal_engine.appeal_drafter")

_REMEDY_BY_TYPE: dict[DiscrepancyType, str] = {
    DiscrepancyType.WRONGFUL_DENIAL: (
        "Reprocess the claim at the in-network benefit level and issue full plan payment without prior-authorization penalty."
    ),
    DiscrepancyType.DUPLICATE_CHARGE: (
        "Remove the duplicate line item charge and issue a corrected Explanation of Benefits (EOB) with $0.00 member liability for the duplicate."
    ),
    DiscrepancyType.UNBUNDLING: (
        "Bundle the component charge into the comprehensive procedure and waive the separate unbundled charge."
    ),
    DiscrepancyType.IN_NETWORK_RATE_VIOLATION: (
        "Enforce the in-network contracted allowed amount and eliminate all improper balance billing above member cost-sharing."
    ),
    DiscrepancyType.OVERCHARGE: (
        "Correct the billed line total to match unit quantity multiplied by unit rate and recalculate member liability."
    ),
    DiscrepancyType.PREAUTH_ERROR: (
        "Overturn the prior-authorization denial upon clinical review and reprocess under covered plan benefits."
    ),
}


def _build_argument(finding: AuditFinding) -> AppealArgument:
    remedy = _REMEDY_BY_TYPE.get(
        finding.discrepancy_type,
        "Reprocess the disputed service line and issue an updated Explanation of Benefits.",
    )
    citation_lines = "\n".join(
        f'- Policy Page {c.page_number}'
        + (f' ({c.section})' if c.section else '')
        + f': "{c.quoted_clause}"'
        for c in finding.citations
    )
    heading = (
        f"{finding.finding_id}: {finding.discrepancy_type.value.replace('_', ' ').title()} "
        f"(CPT {', '.join(finding.cpt_codes)})"
    )
    argument_text = (
        f"{finding.summary}\n"
        f"Billing & Clinical Basis: {finding.billing_rule_rationale}\n"
        f"Controlling Policy Authority:\n{citation_lines}"
    )
    return AppealArgument(
        finding_id=finding.finding_id,
        heading=heading,
        disputed_amount=finding.disputed_amount,
        argument_text=argument_text,
        requested_remedy=remedy,
        citations=finding.citations,
    )


def draft_appeal_letter(
    bill: ExtractedMedicalBill,
    audit_report: AuditReport,
    store: PolicyStore | None = None,
) -> AppealLetter:
    """Draft a formal, evidence-backed appeal letter strictly grounded in verified audit findings."""
    today = date.today()
    arguments = [_build_argument(f) for f in audit_report.findings]

    # Verify all citations in the letter if store is provided
    all_verified = True
    if store is not None:
        for arg in arguments:
            for cit in arg.citations:
                if not store.verify_citation(audit_report.policy_id, cit.page_number, cit.quoted_clause):
                    all_verified = False
                    raise ValueError(
                        f"Refusing to include unverified citation in appeal letter (page {cit.page_number})."
                    )

    subject = (
        f"Formal First-Level Claim Appeal & Billing Dispute — Claim {bill.claim_reference} "
        f"(Disputed Amount: ${audit_report.total_disputed_amount:,.2f})"
    )

    lines: list[str] = [
        f"Date: {today.isoformat()}",
        f"To: Claims Appeals & Grievance Department, {bill.payer_name}",
        f"Provider: {bill.provider_name}",
        f"Claim Reference: {bill.claim_reference}",
        f"Member Token: {bill.anonymized_patient_token}",
        f"Policy ID: {audit_report.policy_id}",
        "",
        f"Subject: {subject}",
        "",
        "Dear Claims Review Committee,",
        "",
        (
            f"I am submitting a formal appeal regarding Claim {bill.claim_reference} "
            f"(total billed: ${bill.total_billed:,.2f}). A line-by-line audit against Policy "
            f"{audit_report.policy_id} identified {len(arguments)} verifiable billing and coverage "
            f"errors totaling ${audit_report.total_disputed_amount:,.2f} in improper denials or member liability."
        ),
        "",
    ]

    if not arguments:
        lines.extend(
            [
                "No policy violations or billing discrepancies requiring dispute were identified in this audit.",
                "",
            ]
        )
    else:
        lines.append("## Itemized Grounds for Appeal & Verifiable Policy Citations")
        lines.append("")
        for idx, arg in enumerate(arguments, start=1):
            lines.append(f"### {idx}. {arg.heading} — Disputed: ${arg.disputed_amount:,.2f}")
            lines.append(arg.argument_text)
            lines.append(f"**Requested Action:** {arg.requested_remedy}")
            lines.append("")

    lines.extend(
        [
            "## Requested Resolution",
            (
                f"Please complete a full clinical and billing reconsideration within the statutory "
                f"review period, adjust Claim {bill.claim_reference} by ${audit_report.total_disputed_amount:,.2f}, "
                f"and issue a revised Explanation of Benefits (EOB) citing the exact policy provisions applied."
            ),
            "",
            "Sincerely,",
            f"Authorized Member Representative ({bill.anonymized_patient_token})",
        ]
    )

    letter = AppealLetter(
        claim_reference=bill.claim_reference,
        policy_id=audit_report.policy_id,
        date_generated=today,
        recipient_payer=bill.payer_name,
        provider_name=bill.provider_name,
        subject_line=subject,
        total_disputed_amount=audit_report.total_disputed_amount,
        arguments=arguments,
        full_letter_markdown="\n".join(lines),
        all_citations_verified=all_verified,
    )
    logger.info(
        "Drafted appeal letter claim_reference=%s arguments=%d disputed=%.2f",
        letter.claim_reference,
        len(letter.arguments),
        letter.total_disputed_amount,
    )
    return letter


def build_appeal_drafter_adk_agent(model: str = "gemini-2.5-flash") -> LlmAgent:
    """Build the Google ADK LlmAgent for formal appeal letter drafting."""
    return LlmAgent(
        name="appeal_drafter_agent",
        model=model,
        description="Drafts a formal, citation-backed insurance appeal letter from verified audit findings.",
        instruction=(
            "You are the Medical Claim Appeal Drafter Agent. "
            "Read `extracted_bill` and `audit_report` from session state. "
            "Draft a formal, professional AppealLetter addressing every finding in `audit_report`. "
            "Every argument MUST preserve the exact `page_number` and verbatim `quoted_clause` "
            "from `audit_report.findings[*].citations`. Never fabricate policy terms or include PII."
        ),
        output_schema=AppealLetter,
        output_key="appeal_letter",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )


class AppealDrafterBaseAgent(BaseAgent):
    """Deterministic Google ADK BaseAgent wrapper for formal appeal letter drafting."""

    model_config = {"arbitrary_types_allowed": True}
    store: Any

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        bill = ExtractedMedicalBill.model_validate(ctx.session.state["extracted_bill"])
        report = AuditReport.model_validate(ctx.session.state["audit_report"])
        letter = draft_appeal_letter(bill=bill, audit_report=report, store=self.store)
        payload = letter.model_dump(mode="json")

        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            f"Drafted appeal letter for claim {letter.claim_reference} "
                            f"with {len(letter.arguments)} cited arguments."
                        )
                    )
                ],
            ),
            actions=EventActions(state_delta={"appeal_letter": payload}),
        )
