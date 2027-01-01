"""Find and mask personal data and secrets with patterns. Fast and predictable, but it
can't see names or addresses: for those, add a model such as Microsoft Presidio here."""

from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SECRET", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,180}|AKIA[0-9A-Z]{16}|gh[pos]_\w{30,180})")),
    ("EMAIL", re.compile(r"\b[\w.+-]{1,64}@[\w-]{1,60}(?:\.[\w-]{2,20}){1,3}\b")),
    ("CARD", re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("AADHAAR", re.compile(r"(?<![\d-])(?<!\d )[2-9]\d{3}[ -]\d{4}[ -]\d{4}(?![\d-])(?! \d)")),
    (
        "PHONE",
        re.compile(
            r"(?<![\w-])(?:\+\d{1,3}[ -]?)?(?:\d{10}|\d{5}[ -]\d{5}|"
            r"\(?\d{3}\)?[ -]\d{3}[ -]\d{4})(?![\w-])"
        ),
    ),
]


def _luhn(digits: str) -> bool:
    total = 0
    for i, char in enumerate(reversed(digits)):
        n = int(char) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def redact(text: str, allowed: str = "") -> tuple[str, list[str]]:
    """Mask matches as [EMAIL], [CARD] and so on, and return the kinds that were found.

    `allowed` is text that may be repeated: a support address printed in the documents is
    part of a good answer, not a leak.
    """
    found: list[str] = []
    for kind, pattern in _PATTERNS:

        def mask(match: re.Match[str], kind: str = kind) -> str:
            value = match.group()
            if kind == "CARD" and not _luhn(re.sub(r"\D", "", value)):
                return value
            if kind != "SECRET" and allowed and value in allowed:
                return value
            found.append(kind)
            return f"[{kind}]"

        text = pattern.sub(mask, text)
    return text, found
