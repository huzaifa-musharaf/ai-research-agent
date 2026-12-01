"""Unit tests for the tool layer (mcp_server/tools.py).

No network: every HTTP call is faked with monkeypatch.
"""

import httpx
import pytest

from mcp_server import tools

DDG_HTML = """
<html><body>
<div class="result">
  <a class="result__a" href="https://example.com/mcp">MCP intro</a>
  <a class="result__snippet" href="https://example.com/mcp">The Model Context Protocol lets models use tools.</a>
</div>
<div class="result">
  <a class="result__a" href="https://example.com/rag">RAG guide</a>
  <a class="result__snippet" href="https://example.com/rag">Retrieval-augmented generation grounds answers.</a>
</div>
</body></html>
"""

PAGE_HTML = """
<html><head><title>T</title><style>.x{color:red}</style></head>
<body><script>var x = 1;</script>
<h1>Hello &amp; welcome</h1><p>First paragraph.</p><p>Second paragraph.</p>
</body></html>
"""


class FakeResponse:
    def __init__(self, text: str, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "error", request=httpx.Request("GET", "https://example.com"),
                response=httpx.Response(self.status_code),
            )


def test_web_search_parses_duckduckgo_html(monkeypatch):
    monkeypatch.setattr(
        tools, "_http_get", lambda *a, **k: FakeResponse(DDG_HTML)
    )
    results = tools.web_search("MCP")
    assert len(results) == 2
    assert results[0]["title"] == "MCP intro"
    assert results[0]["url"] == "https://example.com/mcp"
    assert "Model Context Protocol" in results[0]["snippet"]


def test_web_search_unwraps_duckduckgo_redirect_links(monkeypatch):
    html = """
    <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fmodelcontextprotocol.io%2Fdocs">MCP docs</a>
    <a class="result__snippet" href="x">The official docs.</a>
    """
    monkeypatch.setattr(tools, "_http_get", lambda *a, **k: FakeResponse(html))
    results = tools.web_search("MCP")
    assert results[0]["url"] == "https://modelcontextprotocol.io/docs"


def test_web_search_retries_after_bot_check_page(monkeypatch):
    calls = {"n": 0}

    def _fake(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse("<html><body>anomaly detected</body></html>")
        return FakeResponse(DDG_HTML)

    monkeypatch.setattr(tools, "_http_get", _fake)
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)
    results = tools.web_search("MCP")
    assert len(results) == 2
    assert calls["n"] == 2


def test_web_search_raises_when_no_results_after_retry(monkeypatch):
    monkeypatch.setattr(
        tools, "_http_get",
        lambda *a, **k: FakeResponse("<html><body>anomaly</body></html>"),
    )
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)
    with pytest.raises(tools.ToolError):
        tools.web_search("MCP")


def test_web_search_respects_max_results(monkeypatch):
    monkeypatch.setattr(
        tools, "_http_get", lambda *a, **k: FakeResponse(DDG_HTML)
    )
    assert len(tools.web_search("MCP", max_results=1)) == 1


def test_web_search_empty_query_raises():
    with pytest.raises(tools.ToolError):
        tools.web_search("   ")


def test_web_search_http_error_becomes_tool_error(monkeypatch):
    def _boom(*a, **k):
        raise httpx.ConnectError("no network", request=httpx.Request("GET", "https://x"))

    monkeypatch.setattr(tools, "_http_get", _boom)
    with pytest.raises(tools.ToolError):
        tools.web_search("MCP")


def test_fetch_page_strips_tags_and_scripts(monkeypatch):
    monkeypatch.setattr(
        tools, "_http_get", lambda *a, **k: FakeResponse(PAGE_HTML)
    )
    text = tools.fetch_page("https://example.com/page")
    assert "Hello & welcome" in text
    assert "First paragraph." in text
    assert "<script>" not in text
    assert "var x = 1;" not in text
    assert ".x{color:red}" not in text


def test_fetch_page_rejects_non_http():
    with pytest.raises(tools.ToolError):
        tools.fetch_page("file:///etc/passwd")


def test_summarize_text_picks_representative_sentences():
    text = (
        "Cats sleep most of the day. "
        "Cats are small mammals that sleep a lot. "
        "Dogs bark at strangers. "
        "Cats groom themselves constantly and sleep for hours."
    )
    summary = tools.summarize_text(text, max_sentences=2)
    assert "Cats" in summary
    assert summary.count(".") <= 2


def test_summarize_text_short_text_unchanged():
    assert tools.summarize_text("One sentence only.") == "One sentence only."


def test_summarize_text_empty_raises():
    with pytest.raises(tools.ToolError):
        tools.summarize_text("  ")


def test_save_note_writes_inside_output(tmp_path):
    out = tmp_path / "output"
    path = tools.save_note("my-note", "# Hello\n\nBody.", output_dir=out)
    assert path == str(out / "my-note.md")
    assert (out / "my-note.md").read_text(encoding="utf-8").startswith("# Hello")


def test_save_note_sanitises_path_traversal(tmp_path):
    out = tmp_path / "output"
    path = tools.save_note("../evil", "content here", output_dir=out)
    assert path == str(out / "evil.md")
    assert not (tmp_path / "evil.md").exists()


def test_save_note_empty_content_raises(tmp_path):
    with pytest.raises(tools.ToolError):
        tools.save_note("note", "   ", output_dir=tmp_path)
