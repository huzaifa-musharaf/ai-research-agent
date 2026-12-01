"""Guardrails for the research agent.

Three checks, applied before anything leaves the agent:

1. Tool allowlist — only the four tools in this repo may run. There is no
   shell tool, no email tool and no generic network tool.
2. Write approval — saving a file needs approval. In interactive mode the
   user is asked; in ``--auto`` mode files may only land in ``output/``.
3. Output validation — a brief only counts as a success if it contains at
   least one citation URL and a minimum of substance.
"""

from __future__ import annotations

import re
from pathlib import Path

ALLOWED_TOOLS = {"web_search", "fetch_page", "save_note", "summarize_text"}
MIN_BRIEF_CHARS = 100
URL_RE = re.compile(r"https?://[^\s\"'<>]+")


class GuardrailError(Exception):
    """Raised when a guardrail blocks an action."""


class Guardrails:
    """Enforces the tool allowlist, write approval and brief validation."""

    def __init__(self, output_dir: Path, auto: bool = False) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.auto = auto

    def check_tool_call(self, name: str, arguments: dict) -> None:
        """Reject anything that is not one of the four allowed tools."""
        if name not in ALLOWED_TOOLS:
            raise GuardrailError(
                f"Tool {name!r} is not allowed. "
                f"Allowed tools: {sorted(ALLOWED_TOOLS)}."
            )
        if name == "save_note":
            filename = str(arguments.get("filename", ""))
            if not filename:
                raise GuardrailError("save_note needs a filename.")
            if "/" in filename or "\\" in filename:
                raise GuardrailError(
                    "save_note filenames must be plain names inside output/."
                )
            target = (self.output_dir / filename).resolve()
            if target.parent != self.output_dir:
                raise GuardrailError(
                    "save_note refuses paths outside the output directory."
                )

    def approve_write(self, path: Path) -> bool:
        """Approve writing ``path``.

        In ``--auto`` mode only files inside ``output/`` are approved.
        Otherwise the user is asked on the terminal.
        """
        target = Path(path).resolve()
        inside_output = target.parent == self.output_dir
        if self.auto:
            return inside_output
        if not inside_output:
            return False
        answer = input(f"Write {target}? [y/N] ").strip().lower()
        return answer in ("y", "yes")

    @staticmethod
    def validate_brief(text: str) -> list[str]:
        """Return a list of problems with a brief (empty means it passes)."""
        issues: list[str] = []
        if len(text.strip()) < MIN_BRIEF_CHARS:
            issues.append(
                f"brief is too short ({len(text.strip())} chars, "
                f"minimum {MIN_BRIEF_CHARS})."
            )
        if not URL_RE.search(text):
            issues.append("brief contains no citation URL.")
        return issues

    @staticmethod
    def extract_citations(text: str) -> list[str]:
        """All distinct URLs in a piece of text, in order of appearance."""
        seen: list[str] = []
        for url in URL_RE.findall(text):
            if url not in seen:
                seen.append(url)
        return seen
