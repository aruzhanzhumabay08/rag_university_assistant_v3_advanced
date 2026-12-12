"""Deterministic domain-aware query normalization and acronym expansion.

Designed for university student queries (abbreviations, terse phrasing, shorthand)
with zero extra LLM latency.
"""
import re

_EXPANSIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\biso\b", re.IGNORECASE), "ISO International Student Office"),
    (re.compile(r"\bdorms?\b", re.IGNORECASE), "dormitory"),
    (re.compile(r"\bprereqs?\b", re.IGNORECASE), "prerequisite"),
    (re.compile(r"\badd\s*/?\s*drop\b", re.IGNORECASE), "Add/Drop course registration window"),
    (re.compile(r"\bfinals\s+week\b", re.IGNORECASE), "final examination period"),
    (re.compile(r"\bmidterms?\b", re.IGNORECASE), "mid-term examination"),
    (re.compile(r"\bhot\s+pot\b", re.IGNORECASE), "electric hotpot"),
    (re.compile(r"\bwi-?fi\b", re.IGNORECASE), "Campus-Edu Wi-Fi"),
    (re.compile(r"\bsick\s+note\b", re.IGNORECASE), "medical absence certified clinic note"),
    (re.compile(r"\bretakes?\b", re.IGNORECASE), "retake make-up examination"),
]


def normalize_query(query: str) -> str:
    """Expand common university shorthand while preserving exact course/policy codes."""
    normalized = " ".join(query.strip().split())
    for pattern, replacement in _EXPANSIONS:
        if pattern.search(normalized):
            normalized = pattern.sub(replacement, normalized)
    return normalized
