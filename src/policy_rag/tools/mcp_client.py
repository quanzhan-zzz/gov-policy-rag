"""MCP client：以子进程拉起 `mcp_server`（stdio），列工具并调用。

用法：
    .venv/bin/python -m policy_rag.tools.mcp_client "公租房申请需要哪些材料？"
"""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters


def _server_params() -> StdioServerParameters:
    root = Path(__file__).resolve().parents[3]  # src/policy_rag/tools -> src -> repo root
    env = {"PYTHONPATH": str(root / "src")}
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "policy_rag.tools.mcp_server"],
        env=env,
        cwd=str(root),
    )


def _text(result) -> str:
    parts = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts)


@asynccontextmanager
async def mcp_session():
    """复用同一个 MCP server 进程（写操作的草稿状态在 server 进程内存里，多次调用需同一会话）。"""
    async with Client(_server_params(), raise_exceptions=True) as client:
        yield client


async def list_mcp_tools() -> list[dict]:
    async with Client(_server_params(), raise_exceptions=True) as client:
        result = await client.list_tools()
        return [
            {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in result.tools
        ]


async def call_mcp_tool(name: str, arguments: dict) -> str:
    async with Client(_server_params(), raise_exceptions=True) as client:
        return _text(await client.call_tool(name, arguments))


def list_tools_sync() -> list[dict]:
    return asyncio.run(list_mcp_tools())


def call_tool_sync(name: str, arguments: dict) -> str:
    return asyncio.run(call_mcp_tool(name, arguments))


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "公租房申请需要哪些材料？"
    tools = list_tools_sync()
    print("MCP tools:", [t["name"] for t in tools])
    print("call search_policy ->", call_tool_sync("search_policy", {"query": query})[:400])
    print("call list_materials ->", call_tool_sync("list_materials", {"matter": "getihu"})[:200])
    print("manifest:", json.dumps(tools, ensure_ascii=False)[:300])
