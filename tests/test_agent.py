"""Tests for the agent loop and the MCP smoke test.

The agent test runs fully offline (stub LLM + canned tools). The smoke test
starts the real MCP server over stdio and lists/calls its tools.
"""

import asyncio
import json

import pytest

from agent.agent import ResearchAgent, parse_tool_call
from agent.guardrails import Guardrails
from agent.llm import StubClient
from agent.mcp_client import MCPToolSession
from evals.run import FakeToolSession, load_golden


def test_parse_tool_call_fenced_json():
    reply = '```json\n{"tool": "web_search", "arguments": {"query": "MCP"}}\n```'
    assert parse_tool_call(reply) == {
        "tool": "web_search",
        "arguments": {"query": "MCP"},
    }


def test_parse_tool_call_plain_text_is_final_answer():
    assert parse_tool_call("Here is the final answer.") is None


def test_parse_tool_call_bare_json():
    assert parse_tool_call('{"tool": "fetch_page", "arguments": {"url": "https://x"}}') == {
        "tool": "fetch_page",
        "arguments": {"url": "https://x"},
    }


def test_agent_loop_offline_with_stub_and_canned_tools(tmp_path):
    item = load_golden()[0]  # mcp-basics
    out = tmp_path / "output"
    out.mkdir()
    guardrails = Guardrails(out, auto=True)

    async def _run():
        async with FakeToolSession(item, out) as session:
            agent = ResearchAgent(
                StubClient(output_filename="mcp-basics-brief.md"),
                session, guardrails, out,
            )
            return await agent.run(item["question"])

    result = asyncio.run(_run())
    assert result.steps == 3
    assert [c["tool"] for c in result.tool_calls] == [
        "web_search", "fetch_page", "save_note",
    ]
    assert result.citations, "brief must contain a citation URL"
    assert result.brief_path is not None
    brief = (out / "mcp-basics-brief.md").read_text(encoding="utf-8")
    assert "Model Context Protocol" in brief
    assert result.success is True


def test_agent_stops_at_step_cap(tmp_path):
    class AlwaysSearch:
        def chat(self, messages):
            return json.dumps({
                "tool": "web_search",
                "arguments": {"query": "loop forever"},
            })

    out = tmp_path / "output"
    out.mkdir()
    guardrails = Guardrails(out, auto=True)

    async def _run():
        async with FakeToolSession(load_golden()[0], out) as session:
            agent = ResearchAgent(
                AlwaysSearch(), session, guardrails, out, max_steps=3
            )
            return await agent.run("loop?")

    result = asyncio.run(_run())
    assert result.steps == 3
    assert any("step cap" in i for i in result.issues)


def test_mcp_server_smoke_lists_four_tools():
    async def _check():
        async with MCPToolSession() as session:
            names = await session.list_tools()
            assert sorted(names) == [
                "fetch_page", "save_note", "summarize_text", "web_search",
            ]
            summary = await session.call_tool(
                "summarize_text",
                {"text": "Cats sleep a lot. Cats groom themselves. Dogs bark.",
                 "max_sentences": 1},
            )
            assert "Cats" in summary

    asyncio.run(_check())
