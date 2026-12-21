"""MCP server（stdio）：把 `policy_tools` 暴露为 MCP tools。

启动：
    .venv/bin/python -m policy_rag.tools.mcp_server            # 由 MCP client 以子进程拉起（stdio）
调试（MCP Inspector / 其他 client）：
    npx @modelcontextprotocol/inspector .venv/bin/python -m policy_rag.tools.mcp_server
"""

import json
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

# 允许 `python src/policy_rag/tools/mcp_server.py` 直接运行
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from policy_rag.tools.policy_tools import (
    confirm_checklist_draft,
    create_checklist_draft,
    detect_matter,
    get_service_info,
    list_checklist_drafts,
    list_materials,
    search_policy,
)

mcp = MCPServer("policy-tools", version="0.1.0")


@mcp.tool(name="search_policy", description="检索政务政策知识库，返回命中的政策原文分块（引用号、分节、分数与文本；无结果时明确说明）")
def mcp_search_policy(query: str, matter: str = "") -> str:
    return search_policy(query=query, matter=matter)


@mcp.tool(name="list_materials", description="列出某个事项需要的办理材料；无需材料时返回空数组与说明")
def mcp_list_materials(matter: str) -> str:
    return list_materials(matter=matter)


@mcp.tool(name="get_service_info", description="查询办理地点、办公时间与咨询/监督电话")
def mcp_get_service_info(matter: str) -> str:
    return get_service_info(matter=matter)


@mcp.tool(name="detect_matter", description="从用户输入识别事项 ID（gongzufang / getihu / unknown）")
def mcp_detect_matter(text: str) -> str:
    return detect_matter(text=text)


@mcp.tool(name="create_checklist_draft", description="（写操作·两阶段）生成材料清单草稿：返回待确认预览+confirm_token，确认后才保存（当前进程内存储）；request_id 幂等")
def mcp_create_checklist_draft(matter: str, applicant_type: str = "", note: str = "", request_id: str = "") -> str:
    return create_checklist_draft(matter=matter, applicant_type=applicant_type, note=note, request_id=request_id)


@mcp.tool(name="confirm_checklist_draft", description="（写操作）确认材料清单草稿（凭 confirm_token 保存；当前进程内存储；重复确认幂等）")
def mcp_confirm_checklist_draft(confirm_token: str) -> str:
    return confirm_checklist_draft(confirm_token=confirm_token)


@mcp.tool(name="list_checklist_drafts", description="列出当前进程内保存的材料清单草稿（只读）")
def mcp_list_checklist_drafts() -> str:
    return list_checklist_drafts()


def tool_manifest() -> str:
    """给 MCP 资源/调试用的工具清单（JSON）。"""
    return json.dumps(
        {"server": "policy-tools", "version": "0.1.0", "tools": [t.name for t in mcp._tool_manager.list_tools()]},
        ensure_ascii=False,
    )


if __name__ == "__main__":
    mcp.run("stdio")
