"""Pluggable LLM clients.

No API key is ever hard-coded. Keys and base URLs come from the environment
or the command line only:

- ``OllamaClient`` — local model via Ollama (default ``qwen3:4b``).
- ``OpenAICompatibleClient`` — any OpenAI-compatible chat API
  (``OPENAI_API_KEY``, ``OPENAI_BASE_URL``, ``OPENAI_MODEL``).
- ``StubClient`` — deterministic, offline stand-in used by the eval harness
  and the ``--provider stub`` demo mode. It drives the agent loop from the
  tool observations it has already seen, so evals run with no model at all.
"""

from __future__ import annotations

import json
import os
import re
from typing import Callable, Protocol

import httpx

from mcp_server.tools import _http_client


class LLMClient(Protocol):
    """A chat model: takes OpenAI-style messages, returns reply text."""

    def chat(self, messages: list[dict]) -> str: ...


class OpenAICompatibleClient:
    """Any OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "OpenAI-compatible provider needs OPENAI_API_KEY "
                "(or pass --model with a key in the environment)."
            )
        self.base_url = (base_url or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )).rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[dict]) -> str:
        with _http_client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.2,
                },
            )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"] or ""


class OllamaClient:
    """Local model served by Ollama (default http://localhost:11434)."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen3:4b")
        self.base_url = (base_url or os.environ.get(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )).rstrip("/")
        # Local 4B models on small GPUs are slow, and the first call also
        # loads the model into VRAM. Default 10 minutes per chat call;
        # override with OLLAMA_TIMEOUT (seconds).
        self.timeout = timeout or float(os.environ.get("OLLAMA_TIMEOUT", "600"))
        # Bound every reply: with stream=False the client waits for the
        # whole generation, so an uncapped ramble on a slow device can
        # outlast any timeout. 1024 tokens is plenty for a tool call or a
        # short final answer; override with OLLAMA_NUM_PREDICT.
        self.num_predict = int(os.environ.get("OLLAMA_NUM_PREDICT", "1024"))
        # Small context: the agent's prompts are short, and a 4096-token
        # KV cache eats VRAM that could hold model layers instead.
        # Override with OLLAMA_NUM_CTX.
        self.num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "2048"))

    def chat(self, messages: list[dict]) -> str:
        # Ollama is local: no proxy, direct connection to localhost.
        with _http_client(timeout=self.timeout, use_proxy=False) as client:
            resp = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    # qwen3 is a thinking model: without this it spends
                    # most of every reply on a long internal monologue.
                    # The agent needs short tool calls, not deliberation.
                    "think": False,
                    "options": {"temperature": 0.2, "num_predict": self.num_predict, "num_ctx": self.num_ctx},
                },
            )
        resp.raise_for_status()
        return resp.json()["message"]["content"] or ""


def _tool_call(name: str, arguments: dict) -> str:
    """Render one tool call the way the agent expects to parse it."""
    return "```json\n" + json.dumps(
        {"tool": name, "arguments": arguments}, indent=2
    ) + "\n```"


class StubClient:
    """Deterministic offline stand-in for the eval harness and demos.

    Policy, driven by how many tool observations it has seen so far:
    0 -> search the web for the original question.
    1 -> fetch the first URL from the search results.
    2 -> save a brief built from the observations so far, then answer.
    3+ -> final answer.

    The brief is composed from the actual observation text, so an eval
    score measures what the tools returned, not what the stub invented.
    """

    def __init__(self, output_filename: str = "brief.md") -> None:
        self.output_filename = output_filename

    def chat(self, messages: list[dict]) -> str:
        observations = [
            m["content"] for m in messages
            if m.get("role") == "user"
            and m.get("content", "").startswith("Observation from")
        ]
        question = next(
            (m["content"] for m in messages if m.get("role") == "user"
             and not m.get("content", "").startswith("Observation from")),
            "research question",
        )
        stage = len(observations)
        if stage == 0:
            return _tool_call("web_search", {"query": question, "max_results": 5})
        if stage == 1:
            urls = re.findall(r"https?://[^\s\"'<>]+", observations[0])
            if urls:
                return _tool_call("fetch_page", {"url": urls[0]})
            return self._save_brief(observations, question)
        if stage == 2:
            return self._save_brief(observations, question)
        return (
            f"Research complete. I searched the web for '{question}', read the "
            "top result and saved a cited brief. See the saved note for the "
            "full findings with sources."
        )

    def _save_brief(self, observations: list[str], question: str) -> str:
        # Sources come from the search results only: the fetched page's
        # text also contains asset/favicon URLs that are not sources.
        search_text = observations[0] if observations else ""
        urls = []
        for url in re.findall(r"https?://[^\s\"'<>]+", search_text):
            if url not in urls:
                urls.append(url)
        # Trim each observation so the brief stays readable; a live model
        # would summarise instead, the stub just keeps the first 2,500 chars.
        body = "\n\n".join(
            obs.split(":\n", 1)[-1].strip()[:2500] for obs in observations
        )
        sources = "\n".join(f"- {url}" for url in urls) or "- (no source URL found)"
        brief = (
            f"# Research brief: {question}\n\n"
            f"{body}\n\n## Sources\n\n{sources}\n"
        )
        return _tool_call(
            "save_note",
            {"filename": self.output_filename, "content": brief},
        )


# Backwards-compatible alias used by older drafts of the eval harness.
ScriptedReply = Callable[[list[dict]], str]
