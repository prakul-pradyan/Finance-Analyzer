"""
PII redaction applied to any text before it leaves the process for an LLM.

This is pattern-based and deliberately conservative: it catches the common
identifiers (emails, phone numbers, card and account numbers, IBANs, SSN-like
numbers). It is not a guarantee. The LLM layer only ever receives merchant-style
descriptions, and never raw CSV rows or user identity fields.
"""
import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ -]?)?(?:\(\d{3}\)|\d{3})[ -]?\d{3}[ -]?\d{4}(?!\w)")),
    ("ACCOUNT", re.compile(r"\b(?:acct|account|a/c)[\s#:.-]*\d{4,}\b", re.IGNORECASE)),
]


def redact(text: str | None) -> str:
    if not text:
        return ""
    out = str(text)
    for label, pattern in _PATTERNS:
        out = pattern.sub(f"[{label}]", out)
    return out
