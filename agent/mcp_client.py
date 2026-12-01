"""Tool sessions: how the agent calls tools.

Two implementations of the same small interface:

- ``MCPToolSession`` — the real path: spawns this repo's own MCP server
  (``python -m mcp_server.server``) and talks to it over stdio using the
  official MCP Python SDK.
- ``DirectToolSession`` — calls the tool functions in-process. Used by the
  unit tests so they run fast and offline.
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Protocol

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_server import tools as tool_impls

REPO_ROOT = Path(__file__).resolve().parent.parent


class ToolSession(Protocol):
    """Minimal interface the agent needs from a tool backend."""

    async def list_tools(self) -> list[str]: ...

    async def call_tool(self, name: str, arguments: dict) -> str: ...

    async def __aenter__(self) -> "ToolSession": ...

    async def __aexit__(self, *exc: object) -> None: ...


class MCPToolSession:
    """Talks to this repo's MCP server over stdio (the real MCP path)."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def __aenter__(self) -> "MCPToolSession":
        self._stack = AsyncExitStack()
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            cwd=str(self.repo_root),
        )
        read, write = await self._stack.enter_async_context(
            stdio_client(params)
        )
        self._session = await self._stack.enter_async_context(
            ClientSession(read, write)
        )
        await self._session.initialize()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._session = None
        self._stack = None

    async def list_tools(self) -> list[str]:
        assert self._session is not None, "session not started"
        result = await self._session.list_tools()
        return [tool.name for tool in result.tools]

    async def call_tool(self, name: str, arguments: dict) -> str:
        assert self._session is not None, "session not started"
        result = await self._session.call_tool(name, arguments)
        parts = []
        for block in result.content:
            if block.type == "text":
                parts.append(block.text)
            else:
                parts.append(json.dumps(block.model_dump(), default=str))
        return "\n".join(parts)


class DirectToolSession:
    """Calls the tool implementations in-process (tests only)."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = output_dir

    async def __aenter__(self) -> "DirectToolSession":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def list_tools(self) -> list[str]:
        return ["web_search", "fetch_page", "save_note", "summarize_text"]

    async def call_tool(self, name: str, arguments: dict) -> str:
        fn = {
            "web_search": tool_impls.web_search,
            "fetch_page": tool_impls.fetch_page,
            "summarize_text": tool_impls.summarize_text,
        }.get(name)
        if name == "save_note":
            return tool_impls.save_note(
                arguments["filename"],
                arguments["content"],
                output_dir=self.output_dir,
            )
        if fn is None:
            raise ValueError(f"unknown tool: {name}")
        result = fn(**arguments)
        if isinstance(result, (list, dict)):
            return json.dumps(result, indent=2, ensure_ascii=False)
        return str(result)
