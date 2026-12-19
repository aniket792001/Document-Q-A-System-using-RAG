"""Pydantic v2 models for extracted itemized medical bills (PII-free)."""

from __future__ import annotations

from datetime import date
from enum import Enum
import re
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ClaimStatus(str, Enum):
    PAID = "paid"
    PARTIALLY_PAID = "partially_paid"
    DENIED = "denied"
    PENDING = "pending"
    PATIENT_BILLED = "patient_billed"


class NetworkStatus(str, Enum):
    IN_NETWORK = "in_network"
    OUT_OF_NETWORK = "out_of_network"
    UNKNOWN = "unknown"


_CPT_RE = re.compile(r"^[A-Za-z0-9]{4,5}$")


class BillLineItem(BaseModel):
    """Single itemized service line parsed from a hospital or clinic bill."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    line_number: int = Field(..., ge=1)
    service_date: date
    cpt_code: str = Field(..., min_length=4, max_length=7, description="CPT or HCPCS code")
    modifiers: list[str] = Field(default_factory=list, description="CPT modifiers such as 59, 76, 25")
    icd10_codes: list[str] = Field(default_factory=list, description="Diagnosis ICD-10-CM codes")
    description: str = Field(..., min_length=2)
    units: int = Field(default=1, ge=1)
    unit_charge: Optional[float] = Field(default=None, ge=0.0)
    billed_amount: float = Field(..., ge=0.0)
    allowed_amount: Optional[float] = Field(default=None, ge=0.0)
    insurance_paid: float = Field(default=0.0, ge=0.0)
    patient_responsibility: float = Field(default=0.0, ge=0.0)
    place_of_service: Optional[str] = Field(default=None, description="e.g. Emergency Room, Outpatient")
    network_status: NetworkStatus = Field(default=NetworkStatus.IN_NETWORK)
    claim_status: ClaimStatus = Field(default=ClaimStatus.PENDING)
    denial_reason: Optional[str] = Field(default=None)

    @field_validator("cpt_code")
    @classmethod
    def normalize_cpt(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not _CPT_RE.match(cleaned):
            raise ValueError(f"Invalid CPT/HCPCS code format: {value!r}")
        return cleaned

    @field_validator("modifiers")
    @classmethod
    def normalize_modifiers(cls, values: list[str]) -> list[str]:
        return [v.strip().upper() for v in values if v and v.strip()]

    @field_validator("icd10_codes")
    @classmethod
    def normalize_icd10(cls, values: list[str]) -> list[str]:
        return [v.strip().upper() for v in values if v and v.strip()]


class ExtractedMedicalBill(BaseModel):
    """Structured, PII-redacted representation of an itemized medical bill."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    claim_reference: str = Field(..., min_length=2, description="Anonymized claim or encounter ID")
    anonymized_patient_token: str = Field(
        default="ANON-PATIENT",
        description="Non-identifying synthetic token; raw PII is never stored.",
    )
    provider_name: str = Field(..., min_length=2)
    payer_name: str = Field(..., min_length=2)
    statement_date: Optional[date] = Field(default=None)
    network_status: NetworkStatus = Field(default=NetworkStatus.IN_NETWORK)
    total_billed: float = Field(..., ge=0.0)
    total_allowed: Optional[float] = Field(default=None, ge=0.0)
    total_insurance_paid: float = Field(default=0.0, ge=0.0)
    total_patient_responsibility: float = Field(default=0.0, ge=0.0)
    line_items: list[BillLineItem] = Field(..., min_length=1)
    source_format: str = Field(default="json", pattern="^(json|pdf)$")
    pii_redacted: bool = Field(default=True)
