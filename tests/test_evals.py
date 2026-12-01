"""Unit tests for the eval scorer (evals/scoring.py)."""

from evals.scoring import has_citation, score_facts


def test_score_facts_counts_case_insensitive_matches():
    result = score_facts(
        "The Model Context Protocol was built by Anthropic.",
        ["Model Context Protocol", "Anthropic", "November 2024"],
    )
    assert result["found"] == 2
    assert result["total"] == 3
    assert result["missing"] == ["November 2024"]


def test_score_facts_all_found():
    result = score_facts("a b c", ["a", "b", "c"])
    assert result == {"found": 3, "total": 3, "missing": []}


def test_has_citation():
    assert has_citation("see https://example.com/page") is True
    assert has_citation("no links here") is False
