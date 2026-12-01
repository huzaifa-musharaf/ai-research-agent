"""Eval harness: run the agent against a golden set of research questions.

Default mode runs fully offline — a stub LLM plus canned tool outputs —
so it works with no API key and no network. It measures the agent loop,
the tools and the guardrails, not a live model's knowledge.

    python -m evals.run            # stub mode (offline)
    python -m evals.run --live --provider ollama --model qwen3:4b
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.agent import ResearchAgent  # noqa: E402
from agent.guardrails import Guardrails  # noqa: E402
from agent.llm import StubClient  # noqa: E402
from agent.mcp_client import DirectToolSession, MCPToolSession  # noqa: E402
from evals.scoring import has_citation, score_facts  # noqa: E402


class FakeToolSession:
    """Canned tool outputs taken from the golden file (offline evals)."""

    def __init__(self, item: dict, output_dir: Path) -> None:
        self.item = item
        self.output_dir = Path(output_dir)

    async def __aenter__(self) -> "FakeToolSession":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def list_tools(self) -> list[str]:
        return ["web_search", "fetch_page", "save_note", "summarize_text"]

    async def call_tool(self, name: str, arguments: dict) -> str:
        if name == "web_search":
            lines = []
            for r in self.item.get("search_results", []):
                lines.append(
                    f"- {r['title']} ({r['url']})\n  {r['snippet']}"
                )
            return "\n".join(lines) or "No results."
        if name == "fetch_page":
            return self.item.get("page_text", "No page text available.")
        if name == "save_note":
            target = self.output_dir / arguments["filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(arguments["content"], encoding="utf-8")
            return str(target)
        if name == "summarize_text":
            return arguments["text"][:500]
        raise ValueError(f"unknown tool: {name}")


def load_golden(path: Path | None = None) -> list[dict]:
    path = path or REPO_ROOT / "evals" / "golden.json"
    return json.loads(path.read_text(encoding="utf-8"))


async def run_item_stub(item: dict, tmp: Path) -> dict:
    """Run one golden item with the stub LLM and canned tools."""
    output_dir = tmp / item["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    guardrails = Guardrails(output_dir, auto=True)
    async with FakeToolSession(item, output_dir) as session:
        agent = ResearchAgent(
            StubClient(output_filename=f"{item['id']}-brief.md"),
            session, guardrails, output_dir,
        )
        result = await agent.run(item["question"])
    brief_text = ""
    if result.brief_path and Path(result.brief_path).exists():
        brief_text = Path(result.brief_path).read_text(encoding="utf-8")
    text = result.answer + "\n" + brief_text
    scored = score_facts(text, item["expected_facts"])
    return {
        "id": item["id"],
        "question": item["question"],
        "facts_found": scored["found"],
        "facts_total": scored["total"],
        "missing": scored["missing"],
        "citations": has_citation(result.answer + "\n" + brief_text),
        "steps": result.steps,
        "success": result.success,
    }


async def run_all_stub(items: list[dict]) -> list[dict]:
    results = []
    with tempfile.TemporaryDirectory(prefix="ai-agent-evals-") as tmp:
        for item in items:
            results.append(await run_item_stub(item, Path(tmp)))
    return results


def print_table(results: list[dict]) -> None:
    print(f"{'id':<28} {'facts':>7}  {'cite':<5} {'steps':>5}  {'ok':<4}")
    print("-" * 60)
    for r in results:
        facts = f"{r['facts_found']}/{r['facts_total']}"
        print(f"{r['id']:<28} {facts:>7}  "
              f"{'yes' if r['citations'] else 'no':<5} {r['steps']:>5}  "
              f"{'yes' if r['success'] else 'no':<4}")
    total_found = sum(r["facts_found"] for r in results)
    total = sum(r["facts_total"] for r in results)
    print("-" * 60)
    print(f"TOTAL facts: {total_found}/{total} "
          f"({100 * total_found // max(total, 1)}%)")
    print(f"Runs with citations: {sum(r['citations'] for r in results)}/"
          f"{len(results)}")
    print(f"Runs fully successful: {sum(r['success'] for r in results)}/"
          f"{len(results)}")
    for r in results:
        if r["missing"]:
            print(f"  {r['id']}: missing facts: {'; '.join(r['missing'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval harness (golden set).")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use a real provider + the real MCP server (needs a model).",
    )
    parser.add_argument("--provider", choices=["ollama", "openai"],
                        default="ollama")
    parser.add_argument("--model", default=None)
    parser.add_argument("--golden", default=None)
    args = parser.parse_args(argv)

    items = load_golden(Path(args.golden) if args.golden else None)
    if not args.live:
        results = asyncio.run(run_all_stub(items))
        print_table(results)
        return 0
    # Live mode: one shared MCP session, real provider.
    from agent.cli import build_llm  # local import to avoid a cycle

    output_dir = REPO_ROOT / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    llm = build_llm(args.provider, args.model)
    guardrails = Guardrails(output_dir, auto=True)

    async def _live() -> list[dict]:
        out = []
        async with MCPToolSession() as session:
            for i, item in enumerate(items, start=1):
                print(f"[{i}/{len(items)}] {item['id']} ...", flush=True)
                try:
                    agent = ResearchAgent(llm, session, guardrails, output_dir)
                    result = await agent.run(item["question"])
                except Exception as exc:  # noqa: BLE001 - one bad item must not kill the run
                    print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                    out.append({
                        "id": item["id"],
                        "question": item["question"],
                        "facts_found": 0,
                        "facts_total": len(item["expected_facts"]),
                        "missing": list(item["expected_facts"]),
                        "citations": False,
                        "steps": 0,
                        "success": False,
                    })
                    continue
                brief_text = ""
                if result.brief_path and Path(result.brief_path).exists():
                    brief_text = Path(result.brief_path).read_text(
                        encoding="utf-8")
                scored = score_facts(
                    result.answer + "\n" + brief_text,
                    item["expected_facts"],
                )
                out.append({
                    "id": item["id"],
                    "question": item["question"],
                    "facts_found": scored["found"],
                    "facts_total": scored["total"],
                    "missing": scored["missing"],
                    "citations": has_citation(
                        result.answer + "\n" + brief_text),
                    "steps": result.steps,
                    "success": result.success,
                })
        return out

    results = asyncio.run(_live())
    print_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
