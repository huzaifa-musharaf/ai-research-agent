"""Command-line entry point.

Usage:
    python -m agent.cli "What is MCP?" [--auto] [--provider ollama|openai|stub] [--model NAME]

Providers:
- ollama  (default): local model via Ollama, default model qwen3:4b.
- openai: any OpenAI-compatible chat API (needs OPENAI_API_KEY).
- stub:   deterministic offline stand-in (demo / no model available).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.agent import ResearchAgent  # noqa: E402
from agent.guardrails import Guardrails  # noqa: E402
from agent.llm import OllamaClient, OpenAICompatibleClient, StubClient  # noqa: E402
from agent.mcp_client import DirectToolSession, MCPToolSession  # noqa: E402


def build_llm(provider: str, model: str | None):
    """Build the requested LLM client (raises a clear error if misconfigured)."""
    if provider == "ollama":
        return OllamaClient(model=model)
    if provider == "openai":
        return OpenAICompatibleClient(model=model)
    if provider == "stub":
        return StubClient()
    raise ValueError(f"unknown provider: {provider}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local-first AI research agent (MCP tools + evals)."
    )
    parser.add_argument("question", help="Research question to answer.")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Skip interactive write approval; files go to output/ only.",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "openai", "stub"],
        default="ollama",
        help="LLM backend (default: ollama).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (default: qwen3:4b for ollama).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Maximum tool calls per run (default: 8).",
    )
    args = parser.parse_args(argv)

    output_dir = REPO_ROOT / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        llm = build_llm(args.provider, args.model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    guardrails = Guardrails(output_dir, auto=args.auto)

    async def _run() -> int:
        # The stub demo uses the in-process tools so it works with no
        # model and no MCP subprocess; real providers use the MCP server.
        session_cls = (
            DirectToolSession if args.provider == "stub" else MCPToolSession
        )
        session_kwargs = (
            {"output_dir": output_dir}
            if args.provider == "stub"
            else {}
        )
        async with session_cls(**session_kwargs) as session:  # type: ignore[operator]
            agent = ResearchAgent(
                llm, session, guardrails, output_dir,
                max_steps=args.max_steps,
            )
            result = await agent.run(args.question)
        print(f"\nQuestion: {result.question}")
        print(f"Steps used: {result.steps} / {args.max_steps}")
        print(f"Tool calls: {[c['tool'] for c in result.tool_calls]}")
        print(f"Citations: {len(result.citations)}")
        for url in result.citations:
            print(f"  - {url}")
        if result.brief_path:
            print(f"Brief saved: {result.brief_path}")
        print(f"\nAnswer:\n{result.answer}")
        if result.issues:
            print("\nIssues:")
            for issue in result.issues:
                print(f"  - {issue}")
        return 0 if result.success else 1

    try:
        return asyncio.run(_run())
    except (ConnectionError, OSError) as exc:
        print(f"error: could not reach the model or MCP server: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
