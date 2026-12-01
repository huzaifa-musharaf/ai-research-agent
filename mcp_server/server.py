"""Custom MCP server for ai-research-agent (stdio transport).

Exposes the four tools from ``tools.py`` over the Model Context Protocol
using the official Python MCP SDK (FastMCP). The agent connects to this
server as an MCP client; the tools can also be exercised directly in tests
via ``tools.py``.

Run it with:  python -m mcp_server.server
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .tools import fetch_page as _fetch_page
from .tools import save_note as _save_note
from .tools import summarize_text as _summarize_text
from .tools import web_search as _web_search

mcp = FastMCP("ai-research-agent")


@mcp.tool()
def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web with DuckDuckGo (no API key needed).

    Returns up to max_results results, each with title, url and snippet.
    """
    return _web_search(query, max_results)


@mcp.tool()
def fetch_page(url: str) -> str:
    """Fetch a URL and return its visible text, cleaned and truncated."""
    return _fetch_page(url)


@mcp.tool()
def save_note(filename: str, content: str) -> str:
    """Write a markdown note into the output/ directory.

    Returns the path of the file written. Only files inside output/ can be
    created; the filename is sanitised.
    """
    return _save_note(filename, content)


@mcp.tool()
def summarize_text(text: str, max_sentences: int = 3) -> str:
    """Summarise text extractively (most representative sentences, in order)."""
    return _summarize_text(text, max_sentences)


if __name__ == "__main__":
    mcp.run()
