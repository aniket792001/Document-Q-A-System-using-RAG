"""Strict PII redaction and log-scrubbing utilities.

Non-negotiable privacy rule:
Never log patient PII (names, DOB, medical record numbers, SSNs, contact info).
All incoming text and dictionaries pass through redaction before logging or
downstream agent processing.
"""

from __future__ import annotations

import logging
import re
from typing import Any

# Sensitive dictionary keys whose values must never be retained or logged.
PII_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "patient_name",
        "full_name",
        "first_name",
        "last_name",
        "name",
        "dob",
        "date_of_birth",
        "birth_date",
        "birthdate",
        "mrn",
        "medical_record_number",
        "medical_record_no",
        "ssn",
        "social_security_number",
        "phone",
        "phone_number",
        "email",
        "email_address",
        "address",
        "street_address",
        "subscriber_id",
        "member_id",
    }
)

_LABELED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Patient / Member / Subscriber Name labels
    (
        re.compile(
            r"(?i)\b(patient\s*name|member\s*name|subscriber\s*name|name)\s*[:\-]\s*[A-Za-z][A-Za-z ,.'-]{1,60}"
        ),
        r"\1: [REDACTED_NAME]",
    ),
    # Date of birth labels
    (
        re.compile(
            r"(?i)\b(dob|date\s*of\s*birth|birth\s*date)\s*[:\-]\s*(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"
        ),
        r"\1: [REDACTED_DOB]",
    ),
    # Medical Record Number labels
    (
        re.compile(
            r"(?i)\b(mrn|medical\s*record\s*(?:number|no\.?|#)?)\s*[:\-#]?\s*[A-Za-z0-9\-]{4,24}"
        ),
        r"\1: [REDACTED_MRN]",
    ),
    # Member / Subscriber ID labels
    (
        re.compile(
            r"(?i)\b(member\s*id|subscriber\s*id)\s*[:\-#]?\s*[A-Za-z0-9\-]{4,24}"
        ),
        r"\1: [REDACTED_ID]",
    ),
    # SSN patterns (labeled or standard XXX-XX-XXXX)
    (
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    # Email addresses
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # US Phone numbers
    (
        re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
)


def redact_pii_text(text: str) -> str:
    """Scrub patient PII patterns from raw text while preserving clinical codes and billing data."""
    if not text:
        return text
    cleaned = text
    for pattern, replacement in _LABELED_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def redact_pii_dict(payload: Any) -> Any:
    """Recursively scrub PII keys and string patterns from nested dicts/lists."""
    if isinstance(payload, dict):
        sanitized: dict[str, Any] = {}
        for key, value in payload.items():
            normalized_key = str(key).strip().lower().replace(" ", "_")
            if normalized_key in PII_FIELD_NAMES:
                sanitized[key] = f"[REDACTED_{normalized_key.upper()}]"
            else:
                sanitized[key] = redact_pii_dict(value)
        return sanitized
    if isinstance(payload, list):
        return [redact_pii_dict(item) for item in payload]
    if isinstance(payload, str):
        return redact_pii_text(payload)
    return payload


class PIISafeFilter(logging.Filter):
    """Logging filter that redacts PII from log messages and arguments."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_pii_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_pii_text(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = redact_pii_dict(record.args)
        return True


def configure_pii_safe_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application logger with PII-scrubbing filter attached."""
    logger = logging.getLogger("appeal_engine")
    logger.setLevel(level)
    if not any(isinstance(f, PIISafeFilter) for f in logger.filters):
        logger.addFilter(PIISafeFilter())
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        handler.addFilter(PIISafeFilter())
        logger.addHandler(handler)
    return logger
