"""Tool implementations for the ai-research-agent MCP server.

Every tool is a plain, testable function. The MCP server in ``server.py`` is
a thin wrapper that exposes these same functions over the Model Context
Protocol. Nothing here sends email, posts to any service, or runs shell
commands.
"""

from __future__ import annotations

import html as html_lib
import os
import re
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import httpx

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
SEARCH_URL = "https://html.duckduckgo.com/html/"
USER_AGENT = (
    "ai-research-agent/0.1 "
    "(+https://github.com/huzaifa-musharaf/ai-research-agent)"
)
MAX_PAGE_CHARS = 8000
MAX_SEARCH_RESULTS = 5


class ToolError(Exception):
    """Raised when a tool cannot complete its work."""


def _http_client(timeout: float = 20.0, use_proxy: bool = True) -> httpx.Client:
    """An httpx client that honours this machine's proxy and CA bundle.

    httpx parses ``NO_PROXY`` from the environment, and bracketed IPv6
    entries such as ``[::1]`` make that parsing raise ``InvalidURL``.
    Reading the proxy URL and CA bundle explicitly (and not trusting the
    environment) avoids the crash while keeping proxied egress working.
    On a machine without those variables set, this is a plain client.
    """
    kwargs: dict = {"trust_env": False, "timeout": timeout,
                    "follow_redirects": True}
    proxy = (
        (os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY"))
        if use_proxy else None
    )
    if proxy:
        kwargs["proxy"] = proxy
    cafile = os.environ.get("SSL_CERT_FILE")
    if cafile and Path(cafile).exists():
        kwargs["verify"] = cafile
    return httpx.Client(**kwargs)


def _http_get(url: str, **kwargs) -> httpx.Response:
    """GET helper (a separate function so tests can fake it)."""
    with _http_client() as client:
        return client.get(url, **kwargs)


def web_search(query: str, max_results: int = MAX_SEARCH_RESULTS) -> list[dict]:
    """Search the web with DuckDuckGo (no API key needed).

    Returns a list of ``{"title": ..., "url": ..., "snippet": ...}`` dicts.
    """
    if not query or not query.strip():
        raise ToolError("web_search needs a non-empty query.")
    if max_results < 1:
        raise ToolError("web_search needs max_results >= 1.")
    for attempt in range(2):
        try:
            resp = _http_get(
                SEARCH_URL,
                params={"q": query.strip()},
                headers={"User-Agent": USER_AGENT},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ToolError(f"web_search request failed: {exc}") from exc
        results = _parse_ddg_html(resp.text, max_results)
        if results:
            return results
        # DuckDuckGo sometimes answers with a bot-check page instead of
        # results; one short retry usually gets the real page.
        if attempt == 0:
            time.sleep(2.0)
    raise ToolError(
        "web_search returned no results (DuckDuckGo may have served a "
        "bot-check page; try again later)."
    )


def _parse_ddg_html(page_html: str, max_results: int) -> list[dict]:
    """Extract (title, url, snippet) triples from DuckDuckGo HTML results."""
    results: list[dict] = []
    # html.duckduckgo.com marks each result link with class "result__a"
    # and its snippet with class "result__snippet".
    pattern = re.compile(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
        r'.*?<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
        re.DOTALL,
    )
    for match in pattern.finditer(page_html):
        url = _unwrap_ddg_url(html_lib.unescape(match.group(1)).strip())
        # Snippets carry <b> markup from DuckDuckGo; strip tags.
        title = _html_to_text(match.group(2))
        snippet = _html_to_text(match.group(3))
        if url and title:
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def _unwrap_ddg_url(url: str) -> str:
    """Turn a DuckDuckGo redirect link into the real destination URL.

    html.duckduckgo.com returns links like
    ``//duckduckgo.com/l/?uddg=<url-encoded target>``. Without unwrapping,
    the agent would fetch (and cite) the redirect instead of the source.
    """
    if url.startswith("//"):
        url = "https:" + url
    parsed = urlparse(url)
    if parsed.netloc in ("duckduckgo.com", "www.duckduckgo.com") and \
            parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [None])[0]
        if target:
            return unquote(target)
    return url


def fetch_page(url: str) -> str:
    """Fetch a URL and return its visible text, cleaned and truncated."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ToolError(f"fetch_page refuses non http(s) URL: {url!r}")
    try:
        resp = _http_get(url, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise ToolError(f"fetch_page request failed: {exc}") from exc
    return _html_to_text(resp.text)[:MAX_PAGE_CHARS]


def _html_to_text(page_html: str) -> str:
    """Strip scripts, styles and tags from HTML, leaving readable text."""
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", page_html)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    return _clean_text(text)


def _clean_text(raw: str) -> str:
    """Unescape entities and collapse whitespace."""
    text = html_lib.unescape(raw)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def summarize_text(text: str, max_sentences: int = 3) -> str:
    """Extractive summary: the most representative sentences, in order.

    Scores sentences by how often their content words appear in the whole
    text. No model call is needed, so this works fully offline.
    """
    if not text or not text.strip():
        raise ToolError("summarize_text needs non-empty text.")
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text.strip())
        if s.strip()
    ]
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    stopwords = {
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
        "were", "it", "its", "for", "on", "with", "as", "by", "at", "from",
        "that", "this", "be", "has", "have", "had", "not", "but", "they",
        "their", "we", "you", "he", "she", "i",
    }
    word_counts: dict[str, int] = {}
    for sentence in sentences:
        for word in re.findall(r"[a-z0-9]+", sentence.lower()):
            if word not in stopwords:
                word_counts[word] = word_counts.get(word, 0) + 1
    scored = []
    for index, sentence in enumerate(sentences):
        words = [
            w for w in re.findall(r"[a-z0-9]+", sentence.lower())
            if w not in stopwords
        ]
        score = sum(word_counts.get(w, 0) for w in words) / max(len(words), 1)
        scored.append((score, index, sentence))
    top = sorted(scored, reverse=True)[:max_sentences]
    top.sort(key=lambda item: item[1])
    return " ".join(sentence for _, _, sentence in top)


def save_note(
    filename: str, content: str, output_dir: Path | None = None
) -> str:
    """Write a markdown note into the output directory and return its path.

    The filename is sanitised and the file always lands inside ``output/``;
    paths escaping that directory are refused.
    """
    if not content or not content.strip():
        raise ToolError("save_note needs non-empty content.")
    directory = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    safe = _safe_filename(filename)
    target = (directory / safe).resolve()
    base = directory.resolve()
    if target.parent != base:
        raise ToolError("save_note refuses paths outside the output directory.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return str(target)


def _safe_filename(filename: str) -> str:
    """Turn an arbitrary filename into a safe ``.md`` name inside output/."""
    name = filename.strip().replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-") or "note"
    if not name.endswith(".md"):
        name = f"{name}.md"
    if name in (".md", "..md"):
        name = "note.md"
    return name
