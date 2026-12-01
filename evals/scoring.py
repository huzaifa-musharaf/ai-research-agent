"""Scoring for the eval harness.

A fact counts as found when its key phrase appears (case-insensitive) in
the agent's answer or saved brief. Matching is deliberately simple and
documented: it measures whether the retrieved sources contained the fact
and the agent kept it, not whether a model "knew" it.
"""

from __future__ import annotations

import re

URL_RE = re.compile(r"https?://[^\s\"'<>]+")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def score_facts(text: str, expected_facts: list[str]) -> dict:
    """Score how many expected facts appear in ``text``.

    Returns ``{"found": n, "total": n, "missing": [...]}``.
    """
    haystack = _normalize(text)
    missing = [
        fact for fact in expected_facts
        if _normalize(fact) not in haystack
    ]
    return {
        "found": len(expected_facts) - len(missing),
        "total": len(expected_facts),
        "missing": missing,
    }


def has_citation(text: str) -> bool:
    """True when the text contains at least one http(s) URL."""
    return bool(URL_RE.search(text))
