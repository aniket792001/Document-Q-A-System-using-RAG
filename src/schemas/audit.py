"""Pydantic v2 models for RAG policy citations and bill audit reports."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class DiscrepancyType(str, Enum):
    WRONGFUL_DENIAL = "wrongful_denial"
    DUPLICATE_CHARGE = "duplicate_charge"
    OVERCHARGE = "overcharge"
    UNBUNDLING = "unbundling"
    IN_NETWORK_RATE_VIOLATION = "in_network_rate_violation"
    PREAUTH_ERROR = "preauth_error"


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class PolicyCitation(BaseModel):
    """Exact, verifiable citation anchored to a page and verbatim clause in the policy PDF."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    page_number: int = Field(..., ge=1, description="1-based page number in the policy PDF")
    section: Optional[str] = Field(default=None, description="Policy section heading if detected")
    quoted_clause: str = Field(
        ...,
        min_length=15,
        description="Verbatim excerpt from the policy PDF on the cited page",
    )
    chunk_id: Optional[str] = Field(default=None)
    similarity_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    verified: bool = Field(default=False)


class AuditFinding(BaseModel):
    """Single billing discrepancy or wrongful denial backed by verifiable policy citations."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    finding_id: str = Field(..., min_length=2)
    line_numbers: list[int] = Field(..., min_length=1)
    cpt_codes: list[str] = Field(..., min_length=1)
    discrepancy_type: DiscrepancyType
    severity: Severity
    billed_amount: float = Field(..., ge=0.0)
    expected_patient_liability: float = Field(..., ge=0.0)
    disputed_amount: float = Field(..., ge=0.0)
    summary: str = Field(..., min_length=10)
    billing_rule_rationale: str = Field(..., min_length=10)
    citations: list[PolicyCitation] = Field(
        ...,
        min_length=1,
        description="Every finding must include at least one verified policy citation.",
    )


class AuditReport(BaseModel):
    """Complete structured output from the Policy Auditor Agent."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    claim_reference: str
    policy_id: str
    total_billed: float = Field(..., ge=0.0)
    total_disputed_amount: float = Field(..., ge=0.0)
    total_line_items_audited: int = Field(..., ge=1)
    compliant_line_numbers: list[int] = Field(default_factory=list)
    findings: list[AuditFinding] = Field(default_factory=list)
    all_citations_verified: bool = Field(default=True)
    auditor_notes: str = Field(default="")
