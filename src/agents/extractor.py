"""Extractor Agent: parses uploaded JSON or PDF medical bills into PII-free Pydantic models."""

from __future__ import annotations

from datetime import date, datetime
import json
import logging
import re
from typing import Any, AsyncGenerator, Optional

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from src.privacy import redact_pii_dict, redact_pii_text
from src.rag.pdf_parser import extract_pdf_pages
from src.schemas.bill import (
    BillLineItem,
    ClaimStatus,
    ExtractedMedicalBill,
    NetworkStatus,
)

logger = logging.getLogger("appeal_engine.extractor")

_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y")

# Matches structured line rows in PDF bills:
# Line 1 | 2026-11-10 | 99284 | Mod: - | ICD-10: R07.9 | Emergency Dept Visit | Units: 1 | Billed: $2,450.00 | Allowed: $0.00 | Paid: $0.00 | Patient: $2,450.00 | Status: DENIED (No Prior Authorization)
_PIPE_LINE_RE = re.compile(
    r"(?i)^(?:line\s*)?(?P<line>\d+)\s*\|\s*"
    r"(?P<dos>\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\s*\|\s*"
    r"(?P<cpt>[A-Za-z0-9]{4,5})\s*\|\s*"
    r"(?:mod(?:ifiers?)?:\s*(?P<mods>[^|]*)\|)?\s*"
    r"(?:icd-?10:\s*(?P<icd>[^|]*)\|)?\s*"
    r"(?P<desc>[^|]+)\|\s*"
    r"units?:\s*(?P<units>\d+)\s*\|\s*"
    r"billed:\s*\$?(?P<billed>[\d,]+(?:\.\d{1,2})?)\s*"
    r"(?:\|\s*allowed:\s*\$?(?P<allowed>[\d,]+(?:\.\d{1,2})?))?\s*"
    r"(?:\|\s*paid:\s*\$?(?P<paid>[\d,]+(?:\.\d{1,2})?))?\s*"
    r"(?:\|\s*patient:\s*\$?(?P<patient>[\d,]+(?:\.\d{1,2})?))?\s*"
    r"(?:\|\s*network:\s*(?P<network>[^|]+))?\s*"
    r"(?:\|\s*pos:\s*(?P<pos>[^|]+))?\s*"
    r"(?:\|\s*status:\s*(?P<status>.+))?$"
)


def _parse_date(raw: Any) -> Optional[date]:
    if raw is None:
        return None
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    text = str(raw).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _parse_money(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    cleaned = raw.replace(",", "").replace("$", "").strip()
    if not cleaned or cleaned in {"-", "N/A", "NA"}:
        return None
    return float(cleaned)


def _parse_status_and_denial(raw_status: Optional[str]) -> tuple[ClaimStatus, Optional[str]]:
    if not raw_status:
        return ClaimStatus.PENDING, None
    s = raw_status.strip()
    denial_reason: Optional[str] = None
    match = re.search(r"\(([^)]+)\)", s)
    if match:
        denial_reason = match.group(1).strip()
        s_clean = re.sub(r"\([^)]*\)", "", s).strip().lower().replace(" ", "_")
    else:
        s_clean = s.lower().replace(" ", "_")

    mapping = {
        "paid": ClaimStatus.PAID,
        "partially_paid": ClaimStatus.PARTIALLY_PAID,
        "denied": ClaimStatus.DENIED,
        "pending": ClaimStatus.PENDING,
        "patient_billed": ClaimStatus.PATIENT_BILLED,
    }
    return mapping.get(s_clean, ClaimStatus.PENDING), denial_reason


def _parse_network(raw_net: Optional[str]) -> NetworkStatus:
    if not raw_net:
        return NetworkStatus.IN_NETWORK
    val = raw_net.strip().lower().replace("-", "_").replace(" ", "_")
    if "out" in val:
        return NetworkStatus.OUT_OF_NETWORK
    if "in" in val:
        return NetworkStatus.IN_NETWORK
    return NetworkStatus.UNKNOWN


def extract_bill_from_json(raw_payload: str | bytes | dict[str, Any]) -> ExtractedMedicalBill:
    """Parse and validate a JSON itemized bill after stripping all patient PII."""
    if isinstance(raw_payload, bytes):
        data = json.loads(raw_payload.decode("utf-8"))
    elif isinstance(raw_payload, str):
        data = json.loads(raw_payload)
    else:
        data = raw_payload

    sanitized = redact_pii_dict(data)

    # Support either direct ExtractedMedicalBill shape or common hospital JSON keys
    normalized: dict[str, Any] = {
        "claim_reference": sanitized.get("claim_reference")
        or sanitized.get("claim_id")
        or "CLM-SYNTHETIC-001",
        "anonymized_patient_token": sanitized.get("anonymized_patient_token")
        or sanitized.get("patient_token")
        or "ANON-PATIENT",
        "provider_name": sanitized.get("provider_name")
        or sanitized.get("provider")
        or "Unknown Provider",
        "payer_name": sanitized.get("payer_name")
        or sanitized.get("insurer")
        or sanitized.get("payer")
        or "Unknown Payer",
        "statement_date": sanitized.get("statement_date"),
        "network_status": sanitized.get("network_status", NetworkStatus.IN_NETWORK),
        "line_items": sanitized.get("line_items") or sanitized.get("items") or [],
        "source_format": "json",
        "pii_redacted": True,
    }

    line_items = [BillLineItem.model_validate(item) for item in normalized["line_items"]]
    normalized["line_items"] = line_items
    normalized["total_billed"] = (
        sanitized.get("total_billed")
        if sanitized.get("total_billed") is not None
        else round(sum(it.billed_amount for it in line_items), 2)
    )
    if sanitized.get("total_allowed") is not None:
        normalized["total_allowed"] = sanitized["total_allowed"]
    else:
        allowed_vals = [it.allowed_amount for it in line_items if it.allowed_amount is not None]
        normalized["total_allowed"] = round(sum(allowed_vals), 2) if allowed_vals else None

    normalized["total_insurance_paid"] = (
        sanitized.get("total_insurance_paid")
        if sanitized.get("total_insurance_paid") is not None
        else round(sum(it.insurance_paid for it in line_items), 2)
    )
    normalized["total_patient_responsibility"] = (
        sanitized.get("total_patient_responsibility")
        if sanitized.get("total_patient_responsibility") is not None
        else round(sum(it.patient_responsibility for it in line_items), 2)
    )

    bill = ExtractedMedicalBill.model_validate(normalized)
    logger.info(
        "Extracted JSON medical bill claim_reference=%s line_items=%d total_billed=%.2f",
        bill.claim_reference,
        len(bill.line_items),
        bill.total_billed,
    )
    return bill


def _coalesce_pdf_line_items(safe_text: str) -> list[str]:
    """Join wrapped PDF lines into complete itemized records starting with 'Line N |'."""
    records: list[str] = []
    current = ""
    for raw_line in safe_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"(?i)^line\s*\d+\s*\|", line):
            if current:
                records.append(current)
            current = line
        elif current:
            # Stop appending once footer text appears after the last line item
            if re.match(r"(?i)^synthetic\s+test\s+fixture|^page\s+\d+", line):
                records.append(current)
                current = ""
            else:
                current = f"{current} {line}"
    if current:
        records.append(current)
    return records


def extract_bill_from_pdf(pdf_bytes: bytes) -> ExtractedMedicalBill:
    """Parse an itemized medical bill PDF into ExtractedMedicalBill with PII redacted."""
    pages = extract_pdf_pages(pdf_bytes, redact_pii=True)
    full_text = "\n".join(p.text for p in pages)
    safe_text = redact_pii_text(full_text)

    claim_match = re.search(r"(?i)claim\s*(?:reference|id|#)\s*[:\-]\s*([A-Za-z0-9\-]+)", safe_text)
    provider_match = re.search(r"(?i)provider\s*[:\-]\s*([^\n|]+)", safe_text)
    payer_match = re.search(r"(?i)(?:payer|insurer|plan)\s*[:\-]\s*([^\n|]+)", safe_text)
    stmt_match = re.search(
        r"(?i)statement\s*date\s*[:\-]\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})",
        safe_text,
    )

    items: list[BillLineItem] = []
    for line in _coalesce_pdf_line_items(safe_text):
        m = _PIPE_LINE_RE.match(line)
        if not m:
            continue
        dos = _parse_date(m.group("dos")) or date.today()
        mods_raw = (m.group("mods") or "").strip()
        modifiers = (
            [x.strip() for x in re.split(r"[,;\s]+", mods_raw) if x.strip() and x.strip() != "-"]
            if mods_raw
            else []
        )
        icd_raw = (m.group("icd") or "").strip()
        icd_codes = (
            [x.strip() for x in re.split(r"[,;\s]+", icd_raw) if x.strip() and x.strip() != "-"]
            if icd_raw
            else []
        )
        claim_status, denial_reason = _parse_status_and_denial(m.group("status"))
        billed = _parse_money(m.group("billed")) or 0.0
        allowed = _parse_money(m.group("allowed"))
        paid = _parse_money(m.group("paid")) or 0.0
        patient_resp = _parse_money(m.group("patient")) or 0.0
        units = int(m.group("units"))
        unit_charge = round(billed / units, 2) if units > 0 else billed

        items.append(
            BillLineItem(
                line_number=int(m.group("line")),
                service_date=dos,
                cpt_code=m.group("cpt"),
                modifiers=modifiers,
                icd10_codes=icd_codes,
                description=m.group("desc").strip(),
                units=units,
                unit_charge=unit_charge,
                billed_amount=billed,
                allowed_amount=allowed,
                insurance_paid=paid,
                patient_responsibility=patient_resp,
                place_of_service=(m.group("pos") or "").strip() or None,
                network_status=_parse_network(m.group("network")),
                claim_status=claim_status,
                denial_reason=denial_reason,
            )
        )

    if not items:
        raise ValueError(
            "Could not parse structured itemized line items from PDF bill. "
            "Ensure line items include line number, service date, CPT code, description, units, and billed amount."
        )

    allowed_vals = [it.allowed_amount for it in items if it.allowed_amount is not None]
    bill = ExtractedMedicalBill(
        claim_reference=claim_match.group(1).strip() if claim_match else "CLM-PDF-001",
        anonymized_patient_token="ANON-PATIENT",
        provider_name=provider_match.group(1).strip() if provider_match else "Medical Center",
        payer_name=payer_match.group(1).strip() if payer_match else "Health Insurance Plan",
        statement_date=_parse_date(stmt_match.group(1)) if stmt_match else None,
        line_items=items,
        total_billed=round(sum(it.billed_amount for it in items), 2),
        total_allowed=round(sum(allowed_vals), 2) if allowed_vals else None,
        total_insurance_paid=round(sum(it.insurance_paid for it in items), 2),
        total_patient_responsibility=round(sum(it.patient_responsibility for it in items), 2),
        source_format="pdf",
        pii_redacted=True,
    )
    logger.info(
        "Extracted PDF medical bill claim_reference=%s line_items=%d total_billed=%.2f",
        bill.claim_reference,
        len(bill.line_items),
        bill.total_billed,
    )
    return bill


def extract_medical_bill(
    bill_bytes: bytes,
    filename: str,
) -> ExtractedMedicalBill:
    """Route bill extraction by file extension/content with PII redaction."""
    lower = filename.lower()
    if lower.endswith(".json"):
        return extract_bill_from_json(bill_bytes)
    if lower.endswith(".pdf"):
        return extract_bill_from_pdf(bill_bytes)

    # Attempt JSON parse before failing
    try:
        return extract_bill_from_json(bill_bytes)
    except Exception as exc:
        raise ValueError(f"Unsupported bill format for {filename!r}: expected .json or .pdf") from exc


def build_extractor_adk_agent(model: str = "gemini-2.5-flash") -> LlmAgent:
    """Build the Google ADK LlmAgent for medical bill extraction."""
    return LlmAgent(
        name="extractor_agent",
        model=model,
        description="Parses PII-redacted itemized medical bills into structured Pydantic line items.",
        instruction=(
            "You are the Medical Bill Extractor Agent. "
            "Read the PII-redacted medical bill payload from session state (`raw_bill_text`) "
            "and extract every service line item into the ExtractedMedicalBill schema, "
            "including CPT/HCPCS codes, modifiers, ICD-10 codes, units, billed_amount, "
            "allowed_amount, insurance_paid, patient_responsibility, claim_status, and denial_reason. "
            "STRICT PRIVACY: Never output patient names, DOB, SSN, or MRNs."
        ),
        output_schema=ExtractedMedicalBill,
        output_key="extracted_bill",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )


class ExtractorBaseAgent(BaseAgent):
    """Deterministic Google ADK BaseAgent wrapper for medical bill extraction."""

    model_config = {"arbitrary_types_allowed": True}

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        bill_bytes: bytes = ctx.session.state["bill_bytes"]
        bill_filename: str = ctx.session.state["bill_filename"]
        extracted = extract_medical_bill(bill_bytes=bill_bytes, filename=bill_filename)
        payload = extracted.model_dump(mode="json")

        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            f"Extracted {len(extracted.line_items)} line items for claim "
                            f"{extracted.claim_reference} (total billed: ${extracted.total_billed:,.2f})."
                        )
                    )
                ],
            ),
            actions=EventActions(state_delta={"extracted_bill": payload}),
        )
