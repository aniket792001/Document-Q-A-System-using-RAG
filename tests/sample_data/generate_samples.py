"""Generate anonymized synthetic PDF fixtures (insurance policy + itemized medical bill)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

SAMPLE_DIR = Path(__file__).resolve().parent


def _draw_wrapped_lines(
    c: canvas.Canvas,
    lines: Iterable[str],
    x: float,
    y_start: float,
    max_width_chars: int = 92,
    line_height: float = 14.0,
) -> float:
    y = y_start
    for raw in lines:
        if not raw:
            y -= line_height * 0.7
            continue
        words = raw.split(" ")
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            if len(candidate) <= max_width_chars:
                current = candidate
            else:
                c.drawString(x, y, current)
                y -= line_height
                current = word
        if current:
            c.drawString(x, y, current)
            y -= line_height
    return y


def generate_sample_policy_pdf(output_path: Path) -> None:
    """Create a 5-page synthetic health insurance Evidence of Coverage PDF."""
    pages_content = [
        {
            "title": "Aegis Mutual Health Plan - Evidence of Coverage (Synthetic Policy)",
            "page": 1,
            "sections": [
                "Section 1.1: Plan Overview & Definitions",
                "This Evidence of Coverage governs Plan ID AEGIS-PPO-2026 for covered medical services rendered by Participating In-Network Providers and Emergency Facilities.",
                "",
                "Section 1.2: Emergency Services & Prudent Layperson Standard",
                "Emergency department evaluation and management services (including CPT 99281, 99282, 99283, 99284, and 99285) are covered without prior authorization when a prudent layperson possessing an average knowledge of health and medicine would reasonably believe that immediate medical attention is required to prevent serious jeopardy to health.",
                "Claims for emergency services may not be denied solely because prior authorization was not obtained before treatment or stabilization.",
            ],
        },
        {
            "title": "Section 2: Diagnostic Laboratory & Advanced Imaging Benefits",
            "page": 2,
            "sections": [
                "Section 2.1: Clinical Laboratory Services",
                "Medically necessary diagnostic laboratory panels (including CPT 80053 Comprehensive Metabolic Panel and CPT 85025 Complete Blood Count) are covered at 100% of the contracted allowed amount when ordered by an attending clinician.",
                "",
                "Section 2.2: Diagnostic MRI & Outpatient Radiology",
                "Lumbar spine MRI services (CPT 72148) are covered for acute radiculopathy or persistent low back pain (ICD-10 M54.5, M51.26) when ordered by an in-network physician and documented in the clinical record.",
            ],
        },
        {
            "title": "Section 3: Billing Integrity, Duplicate Charges & NCCI Bundling",
            "page": 3,
            "sections": [
                "Section 3.1: Prohibition of Duplicate Charges",
                "Duplicate charges submitted for an identical CPT code on the same date of service without a valid distinct-service modifier (such as Modifier 59, 76, 77, or 91) are non-billable billing errors and the member shall have $0.00 liability for the duplicate line.",
                "",
                "Section 3.2: NCCI Unbundling & Component Services",
                "Routine venipuncture (CPT 36415) is a bundled component of laboratory panels such as CPT 80053 performed on the same date of service and may not be billed separately to the plan or the member.",
            ],
        },
        {
            "title": "Section 4: In-Network Rate Cap & Balance Billing Protection",
            "page": 4,
            "sections": [
                "Section 4.1: Contracted Allowed Amount Limitation",
                "Participating In-Network Providers must accept the Plan Contracted Allowed Amount as payment in full for covered services. In-Network Providers are strictly prohibited from balance-billing the member for any difference between the billed charge and the contracted allowed amount.",
                "",
                "Section 4.2: Out-of-Network Emergency Protection",
                "When an emergency service is rendered at a non-participating facility, member cost-sharing shall not exceed the in-network copayment or coinsurance level.",
            ],
        },
        {
            "title": "Section 5: Member Appeal Rights & External Review",
            "page": 5,
            "sections": [
                "Section 5.1: Internal Appeal Filing Window",
                "Members or authorized representatives may file a formal written appeal within 180 calendar days of receiving an adverse benefit determination or Explanation of Benefits.",
                "",
                "Section 5.2: Written Reconsideration Standard",
                "The Plan shall complete a full and fair review by an independent clinical reviewer and issue a written determination explaining all policy provisions applied within 30 calendar days for post-service claims.",
            ],
        },
    ]

    c = canvas.Canvas(str(output_path), pagesize=LETTER)
    width, height = LETTER
    for page_info in pages_content:
        c.setFont("Helvetica-Bold", 13)
        c.drawString(54, height - 54, page_info["title"])
        c.setFont("Helvetica", 10)
        _draw_wrapped_lines(c, page_info["sections"], x=54, y_start=height - 88, max_width_chars=88)
        c.setFont("Helvetica-Oblique", 9)
        c.drawRightString(width - 54, 36, f"Policy Document - Page {page_info['page']} of {len(pages_content)}")
        c.showPage()
    c.save()


def generate_sample_bill_pdf(output_path: Path) -> None:
    """Create a synthetic itemized hospital bill PDF containing deliberate billing errors and synthetic PII headers."""
    c = canvas.Canvas(str(output_path), pagesize=LETTER)
    width, height = LETTER

    c.setFont("Helvetica-Bold", 13)
    c.drawString(44, height - 48, "Horizon General Medical Center - Itemized Statement (SYNTHETIC)")
    c.setFont("Helvetica", 9.5)
    header_lines = [
        "Claim Reference: CLM-2026-99412",
        "Patient Name: Alex Morgan",  # Synthetic placeholder used to verify PII redaction
        "DOB: 04/12/1984 | MRN: MRN-8841209",
        "Provider: Horizon General Medical Center",
        "Payer: Aegis Mutual Health Plan",
        "Statement Date: 2026-11-22",
        "",
        "Itemized Services:",
        "Line 1 | 2026-11-10 | 99284 | Mod: - | ICD-10: R07.9 | Emergency Dept Visit Level 4 | Units: 1 | Billed: $2,450.00 | Allowed: $0.00 | Paid: $0.00 | Patient: $2,450.00 | Network: In-Network | POS: Emergency Room | Status: DENIED (No Prior Authorization)",
        "Line 2 | 2026-11-10 | 80053 | Mod: - | ICD-10: R07.9 | Comprehensive Metabolic Panel | Units: 1 | Billed: $320.00 | Allowed: $140.00 | Paid: $140.00 | Patient: $0.00 | Network: In-Network | POS: Outpatient | Status: PAID",
        "Line 3 | 2026-11-10 | 80053 | Mod: - | ICD-10: R07.9 | Comprehensive Metabolic Panel | Units: 1 | Billed: $320.00 | Allowed: $0.00 | Paid: $0.00 | Patient: $320.00 | Network: In-Network | POS: Outpatient | Status: PATIENT_BILLED",
        "Line 4 | 2026-11-10 | 36415 | Mod: - | ICD-10: R07.9 | Routine Venipuncture | Units: 1 | Billed: $95.00 | Allowed: $0.00 | Paid: $0.00 | Patient: $95.00 | Network: In-Network | POS: Outpatient | Status: PATIENT_BILLED",
        "Line 5 | 2026-11-12 | 72148 | Mod: - | ICD-10: M54.5 | MRI Lumbar Spine Without Contrast | Units: 1 | Billed: $3,200.00 | Allowed: $950.00 | Paid: $760.00 | Patient: $2,440.00 | Network: In-Network | POS: Outpatient | Status: PARTIALLY_PAID",
        "Line 6 | 2026-11-14 | 99214 | Mod: - | ICD-10: M54.5 | Outpatient Office Follow-up Visit | Units: 1 | Billed: $180.00 | Allowed: $180.00 | Paid: $180.00 | Patient: $0.00 | Network: In-Network | POS: Office | Status: PAID",
    ]
    _draw_wrapped_lines(c, header_lines, x=44, y_start=height - 76, max_width_chars=105, line_height=13.0)
    c.setFont("Helvetica-Oblique", 8.5)
    c.drawRightString(width - 44, 36, "Synthetic Test Fixture - No Real PHI")
    c.showPage()
    c.save()


def generate_sample_bill_json(output_path: Path) -> None:
    """Create a synthetic JSON bill fixture (including synthetic PII keys to verify stripping)."""
    payload = {
        "claim_reference": "CLM-2026-99412",
        "patient_name": "Alex Morgan",
        "dob": "1984-04-12",
        "mrn": "MRN-8841209",
        "anonymized_patient_token": "SYNTH-MEM-4410",
        "provider_name": "Horizon General Medical Center",
        "payer_name": "Aegis Mutual Health Plan",
        "statement_date": "2026-11-22",
        "network_status": "in_network",
        "line_items": [
            {
                "line_number": 1,
                "service_date": "2026-11-10",
                "cpt_code": "99284",
                "modifiers": [],
                "icd10_codes": ["R07.9"],
                "description": "Emergency Dept Visit Level 4",
                "units": 1,
                "unit_charge": 2450.0,
                "billed_amount": 2450.0,
                "allowed_amount": 0.0,
                "insurance_paid": 0.0,
                "patient_responsibility": 2450.0,
                "place_of_service": "Emergency Room",
                "network_status": "in_network",
                "claim_status": "denied",
                "denial_reason": "No Prior Authorization",
            },
            {
                "line_number": 2,
                "service_date": "2026-11-10",
                "cpt_code": "80053",
                "modifiers": [],
                "icd10_codes": ["R07.9"],
                "description": "Comprehensive Metabolic Panel",
                "units": 1,
                "unit_charge": 320.0,
                "billed_amount": 320.0,
                "allowed_amount": 140.0,
                "insurance_paid": 140.0,
                "patient_responsibility": 0.0,
                "place_of_service": "Outpatient",
                "network_status": "in_network",
                "claim_status": "paid",
            },
            {
                "line_number": 3,
                "service_date": "2026-11-10",
                "cpt_code": "80053",
                "modifiers": [],
                "icd10_codes": ["R07.9"],
                "description": "Comprehensive Metabolic Panel",
                "units": 1,
                "unit_charge": 320.0,
                "billed_amount": 320.0,
                "allowed_amount": 0.0,
                "insurance_paid": 0.0,
                "patient_responsibility": 320.0,
                "place_of_service": "Outpatient",
                "network_status": "in_network",
                "claim_status": "patient_billed",
            },
            {
                "line_number": 4,
                "service_date": "2026-11-10",
                "cpt_code": "36415",
                "modifiers": [],
                "icd10_codes": ["R07.9"],
                "description": "Routine Venipuncture",
                "units": 1,
                "unit_charge": 95.0,
                "billed_amount": 95.0,
                "allowed_amount": 0.0,
                "insurance_paid": 0.0,
                "patient_responsibility": 95.0,
                "place_of_service": "Outpatient",
                "network_status": "in_network",
                "claim_status": "patient_billed",
            },
            {
                "line_number": 5,
                "service_date": "2026-11-12",
                "cpt_code": "72148",
                "modifiers": [],
                "icd10_codes": ["M54.5"],
                "description": "MRI Lumbar Spine Without Contrast",
                "units": 1,
                "unit_charge": 3200.0,
                "billed_amount": 3200.0,
                "allowed_amount": 950.0,
                "insurance_paid": 760.0,
                "patient_responsibility": 2440.0,
                "place_of_service": "Outpatient",
                "network_status": "in_network",
                "claim_status": "partially_paid",
            },
            {
                "line_number": 6,
                "service_date": "2026-11-14",
                "cpt_code": "99214",
                "modifiers": [],
                "icd10_codes": ["M54.5"],
                "description": "Outpatient Office Follow-up Visit",
                "units": 1,
                "unit_charge": 180.0,
                "billed_amount": 180.0,
                "allowed_amount": 180.0,
                "insurance_paid": 180.0,
                "patient_responsibility": 0.0,
                "place_of_service": "Office",
                "network_status": "in_network",
                "claim_status": "paid",
            },
        ],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    generate_sample_policy_pdf(SAMPLE_DIR / "sample_policy.pdf")
    generate_sample_bill_pdf(SAMPLE_DIR / "sample_bill.pdf")
    generate_sample_bill_json(SAMPLE_DIR / "sample_bill.json")
    print("Generated synthetic fixtures in", SAMPLE_DIR)
