"""Pydantic v2 models for evidence-backed appeal letters and pipeline responses."""

from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.audit import AuditReport, PolicyCitation
from src.schemas.bill import ExtractedMedicalBill


class AppealArgument(BaseModel):
    """Individual dispute argument inside the formal appeal letter."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    finding_id: str
    heading: str = Field(..., min_length=4)
    disputed_amount: float = Field(..., ge=0.0)
    argument_text: str = Field(..., min_length=20)
    requested_remedy: str = Field(..., min_length=10)
    citations: list[PolicyCitation] = Field(..., min_length=1)


class AppealLetter(BaseModel):
    """Formal, ready-to-send insurance claim appeal letter with verified policy citations."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    claim_reference: str
    policy_id: str
    date_generated: date
    recipient_payer: str
    provider_name: str
    subject_line: str = Field(..., min_length=10)
    total_disputed_amount: float = Field(..., ge=0.0)
    arguments: list[AppealArgument] = Field(default_factory=list)
    full_letter_markdown: str = Field(..., min_length=50)
    all_citations_verified: bool = Field(default=True)


class PipelineResult(BaseModel):
    """End-to-end stateful 3-agent pipeline response."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    policy_id: str
    execution_mode: str = Field(
        default="adk_deterministic",
        description="adk_gemini or adk_deterministic",
    )
    extracted_bill: ExtractedMedicalBill
    audit_report: AuditReport
    appeal_letter: AppealLetter
    citations_verified: bool = Field(default=True)
    warnings: list[str] = Field(default_factory=list)
