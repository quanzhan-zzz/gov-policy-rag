"""Function Calling / MCP 最小实验：把政策能力封装成工具，供 LLM 通过 tool_calls 调用。

- `policy_tools.py`：工具实现（纯函数，便于单测）
- `specs.py`：OpenAI tools JSON Schema（由函数签名/Pydantic 生成，不手抄）
- `mcp_server.py`：把同一批工具暴露为 MCP server（stdio）
- `mcp_client.py`：MCP client（list_tools / call_tool）
- `tool_loop.py`：OpenAI 兼容 tool loop（模型 → tool_calls → 执行 → 回填 → 最终回答）
"""
