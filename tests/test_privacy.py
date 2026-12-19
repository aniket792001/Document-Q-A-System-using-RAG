"""Privacy & PII redaction tests (non-negotiable rule compliance)."""

from __future__ import annotations

import logging

from src.agents.extractor import extract_bill_from_json, extract_bill_from_pdf
from src.privacy import PIISafeFilter, redact_pii_dict, redact_pii_text


def test_redact_pii_text_strips_names_dob_mrn_ssn() -> None:
    raw = (
        "Patient Name: Alex Morgan\n"
        "DOB: 04/12/1984 | MRN: MRN-8841209\n"
        "SSN: 123-45-6789 | Phone: (555) 234-5678 | Email: alex@example.com\n"
        "CPT 99284 Emergency Dept Visit Billed: $2450.00"
    )
    scrubbed = redact_pii_text(raw)
    assert "Alex Morgan" not in scrubbed
    assert "04/12/1984" not in scrubbed
    assert "MRN-8841209" not in scrubbed
    assert "123-45-6789" not in scrubbed
    assert "234-5678" not in scrubbed
    assert "alex@example.com" not in scrubbed
    # Clinical and billing details are preserved
    assert "CPT 99284" in scrubbed
    assert "$2450.00" in scrubbed


def test_redact_pii_dict_strips_sensitive_keys() -> None:
    payload = {
        "patient_name": "Alex Morgan",
        "dob": "1984-04-12",
        "mrn": "MRN-8841209",
        "claim_reference": "CLM-2026-99412",
        "line_items": [{"cpt_code": "99284", "billed_amount": 2450.0}],
    }
    clean = redact_pii_dict(payload)
    serialized = str(clean)
    assert "Alex Morgan" not in serialized
    assert "1984-04-12" not in serialized
    assert "MRN-8841209" not in serialized
    assert clean["claim_reference"] == "CLM-2026-99412"


def test_extractor_never_leaks_pii_in_output_or_logs(
    sample_bill_json_bytes: bytes,
    sample_bill_pdf_bytes: bytes,
    caplog,
) -> None:
    logger = logging.getLogger("appeal_engine.extractor")
    logger.addFilter(PIISafeFilter())

    with caplog.at_level(logging.INFO):
        json_bill = extract_bill_from_json(sample_bill_json_bytes)
        pdf_bill = extract_bill_from_pdf(sample_bill_pdf_bytes)

    for output in (json_bill.model_dump_json(), pdf_bill.model_dump_json(), caplog.text):
        assert "Alex Morgan" not in output
        assert "MRN-8841209" not in output
        assert "1984-04-12" not in output
        assert "04/12/1984" not in output
