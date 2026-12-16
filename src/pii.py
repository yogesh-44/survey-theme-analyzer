"""PII redaction utilities for Responsible AI compliance."""

from __future__ import annotations

import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)"
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_ID_NUMBER_RE = re.compile(
    r"\b(?:student\s*id|emp(?:loyee)?\s*id|roll\s*(?:no|number)?|reg(?:istration)?\s*(?:no|number)?|aadhaar|ssn|id)"
    r"(?:\s*[:#-]\s*|\s+)(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,}\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RedactionResult:
    """Result of scrubbing PII from text."""

    cleaned_text: str
    redaction_count: int


def redact_pii(text: str) -> RedactionResult:
    """Remove common identifying details (emails, phones, URLs, explicit IDs) from text."""
    if not isinstance(text, str) or not text.strip():
        return RedactionResult(cleaned_text="", redaction_count=0)

    count = 0
    cleaned = text

    for pattern, token in (
        (_EMAIL_RE, "[EMAIL_REDACTED]"),
        (_URL_RE, "[URL_REDACTED]"),
        (_PHONE_RE, "[PHONE_REDACTED]"),
        (_ID_NUMBER_RE, "[ID_REDACTED]"),
    ):
        cleaned, hits = pattern.subn(token, cleaned)
        count += hits

    return RedactionResult(cleaned_text=cleaned, redaction_count=count)


def redact_series(values: list[str]) -> tuple[list[str], int]:
    """Scrub PII across a list of response strings and return total redactions."""
    cleaned_list: list[str] = []
    total_hits = 0
    for val in values:
        res = redact_pii(val)
        cleaned_list.append(res.cleaned_text)
        total_hits += res.redaction_count
    return cleaned_list, total_hits
