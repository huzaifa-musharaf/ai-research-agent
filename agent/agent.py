"""The research agent loop: plan -> call tool -> observe -> final answer.

The agent talks to a model through an ``LLMClient`` and to tools through a
``ToolSession`` (normally the MCP server). Hard caps: at most ``max_steps``
tool calls per run and a wall-clock time budget.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .guardrails import Guardrails
from .llm import LLMClient
from .mcp_client import ToolSession

SYSTEM_PROMPT = """You are a research agent. Answer the user's research \
question by using tools, then write a short cited markdown brief.

Available tools (call exactly one per reply):
- web_search(query, max_results): search the web, returns title/url/snippet.
- fetch_page(url): read a page's text.
- save_note(filename, content): save the final brief as markdown in output/.
- summarize_text(text, max_sentences): extractive summary of long text.

To call a tool, reply with ONLY a JSON code block:
```json
{"tool": "web_search", "arguments": {"query": "..."}}
```
When you have what you need, save the brief with save_note, then reply \
with a plain-text final answer (no JSON). The brief must include at \
least one source URL.
"""


@dataclass
class AgentResult:
    """Everything a run produced, for the CLI and the eval harness."""

    question: str
    answer: str
    steps: int
    tool_calls: list[dict] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    brief_path: str | None = None
    success: bool = False
    issues: list[str] = field(default_factory=list)


_TOOL_CALL_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL
)


def parse_tool_call(reply: str) -> dict | None:
    """Extract a ``{"tool": ..., "arguments": ...}`` call from a reply.

    Accepts a fenced JSON block or a bare JSON object. Returns ``None``
    when the reply is a plain-text final answer.
    """
    match = _TOOL_CALL_RE.search(reply)
    candidate = match.group(1) if match else reply.strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and "tool" in parsed:
        return {
            "tool": str(parsed["tool"]),
            "arguments": parsed.get("arguments") or {},
        }
    return None


class ResearchAgent:
    """Runs one research question end to end."""

    def __init__(
        self,
        llm: LLMClient,
        session: ToolSession,
        guardrails: Guardrails,
        output_dir: Path,
        max_steps: int = 8,
        time_budget_s: float = 180.0,
    ) -> None:
        self.llm = llm
        self.session = session
        self.guardrails = guardrails
        self.output_dir = Path(output_dir)
        self.max_steps = max_steps
        self.time_budget_s = time_budget_s

    async def run(self, question: str) -> AgentResult:
        started = time.monotonic()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        tool_calls: list[dict] = []
        brief_path: str | None = None
        brief_text = ""
        answer = ""
        issues: list[str] = []

        for step in range(self.max_steps):
            if time.monotonic() - started > self.time_budget_s:
                issues.append(
                    f"time budget of {self.time_budget_s:.0f}s exceeded."
                )
                break
            reply = self.llm.chat(messages)
            messages.append({"role": "assistant", "content": reply})
            call = parse_tool_call(reply)
            if call is None:
                answer = reply.strip()
                break
            name, arguments = call["tool"], call["arguments"]
            try:
                self.guardrails.check_tool_call(name, arguments)
            except Exception as exc:  # guardrail blocks are terminal
                issues.append(str(exc))
                break
            if name == "save_note":
                target = self.output_dir / str(arguments.get("filename", ""))
                if not self.guardrails.approve_write(target):
                    issues.append(f"write to {target} was not approved.")
                    break
            try:
                observation = await self.session.call_tool(name, arguments)
            except Exception as exc:
                observation = f"Tool {name} failed: {exc}"
                issues.append(observation)
            tool_calls.append({"tool": name, "arguments": arguments})
            if name == "save_note":
                brief_path = observation.strip()
                brief_text = str(arguments.get("content", ""))
            messages.append(
                {
                    "role": "user",
                    "content": f"Observation from {name}:\n{observation}",
                }
            )
        else:
            issues.append(f"step cap of {self.max_steps} tool calls reached.")

        if not answer:
            answer = (
                brief_text[:500]
                if brief_text
                else "No final answer was produced."
            )
        citations = Guardrails.extract_citations(
            answer + "\n" + brief_text
        )
        if brief_text:
            issues.extend(
                f"brief: {problem}"
                for problem in self.guardrails.validate_brief(brief_text)
            )
        success = not issues and bool(citations) and bool(answer.strip())
        return AgentResult(
            question=question,
            answer=answer,
            steps=len(tool_calls),
            tool_calls=tool_calls,
            citations=citations,
            brief_path=brief_path,
            success=success,
            issues=issues,
        )
