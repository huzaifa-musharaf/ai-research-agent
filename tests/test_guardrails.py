"""Unit tests for the guardrails (agent/guardrails.py)."""

import pytest

from agent.guardrails import GuardrailError, Guardrails


def test_check_tool_call_allows_the_four_tools(tmp_path):
    g = Guardrails(tmp_path, auto=True)
    g.check_tool_call("web_search", {"query": "MCP"})
    g.check_tool_call("fetch_page", {"url": "https://example.com"})
    g.check_tool_call("save_note", {"filename": "brief.md"})
    g.check_tool_call("summarize_text", {"text": "hello."})


def test_check_tool_call_rejects_shell_and_unknown(tmp_path):
    g = Guardrails(tmp_path, auto=True)
    with pytest.raises(GuardrailError):
        g.check_tool_call("run_shell", {"command": "ls"})
    with pytest.raises(GuardrailError):
        g.check_tool_call("send_email", {"to": "x@y.z"})


def test_check_tool_call_rejects_save_note_path_escape(tmp_path):
    g = Guardrails(tmp_path, auto=True)
    with pytest.raises(GuardrailError):
        g.check_tool_call("save_note", {"filename": "../escape.md"})


def test_approve_write_auto_mode_only_inside_output(tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    g = Guardrails(out, auto=True)
    assert g.approve_write(out / "brief.md") is True
    assert g.approve_write(tmp_path / "brief.md") is False


def test_approve_write_interactive_asks_user(tmp_path, monkeypatch):
    out = tmp_path / "output"
    out.mkdir()
    g = Guardrails(out, auto=False)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert g.approve_write(out / "brief.md") is True
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert g.approve_write(out / "brief.md") is False


def test_validate_brief_needs_citation_and_substance():
    good = "Findings here. " * 10 + "Source: https://example.com/page"
    assert Guardrails.validate_brief(good) == []
    assert Guardrails.validate_brief("short https://example.com") != []
    assert Guardrails.validate_brief("Long text. " * 20) != []


def test_extract_citations_dedupes_and_orders():
    text = "a https://a.example/x b https://b.example/y c https://a.example/x"
    assert Guardrails.extract_citations(text) == [
        "https://a.example/x",
        "https://b.example/y",
    ]
