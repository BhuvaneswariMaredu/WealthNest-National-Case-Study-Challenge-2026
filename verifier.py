"""Numeric Provenance Verifier: blocks ungrounded numbers before response delivery."""

from __future__ import annotations

import re
from dataclasses import dataclass


# Matches standalone currency amounts, decimals, percentages, and signed integers
NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-)?\s*(?:₹|Rs\.?\s*)?([0-9][0-9,]*(?:\.[0-9]+)?)(%)?(?![A-Za-z0-9_])"
)
CITATION_TAG_RE = re.compile(r"\[[A-Z0-9_]+\]")
ASSET_ID_RE = re.compile(r"\bFD_[A-Z]+_[0-9]+\b")


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    ungrounded_tokens: list[str]
    checked_token_count: int


def _scrub_identifiers(text: str) -> str:
    text = CITATION_TAG_RE.sub(" ", text)
    text = ASSET_ID_RE.sub(" ", text)
    return text


def verify_numeric_grounding(
    response_text: str,
    allowed_numbers: set[str],
    retrieved_texts: list[str],
) -> VerificationResult:
    """Verify every number (including sign) in response_text traces to facts or retrieved chunks."""
    kb_numbers: set[str] = set()
    for text in retrieved_texts:
        for match in NUM_TOKEN_RE.finditer(_scrub_identifiers(text)):
            sign = match.group(1) or ""
            raw = f"{sign}{match.group(2)}"
            kb_numbers.add(raw)
            kb_numbers.add(raw.replace(",", ""))

    normalized_allowed: set[str] = set()
    for item in allowed_numbers | kb_numbers:
        normalized_allowed.add(item)
        normalized_allowed.add(item.replace(",", ""))

    ungrounded: list[str] = []
    checked = 0
    for match in NUM_TOKEN_RE.finditer(_scrub_identifiers(response_text)):
        sign = match.group(1) or ""
        raw_num = f"{sign}{match.group(2)}"
        clean_num = raw_num.replace(",", "")
        checked += 1
        if raw_num not in normalized_allowed and clean_num not in normalized_allowed:
            ungrounded.append(match.group(0).strip())

    return VerificationResult(
        passed=(len(ungrounded) == 0),
        ungrounded_tokens=ungrounded,
        checked_token_count=checked,
    )
