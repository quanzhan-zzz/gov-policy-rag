# Function Calling 最小实验评测

- 用例：5 个（真实 LLM `hy4flash-free`）
- **`tool_choice=auto` 通过 5/5**；**`tool_choice=required`（首轮强制）通过 5/5**
- 判定：是否调用工具 / 工具是否符合预期 / 工具是否报错 / 答案关键事实 / 是否编造（确定性断言，不依赖 LLM 裁判）

| 用例 | auto 调用工具 | auto 结果 | required 调用工具 | required 结果 |
|---|---|---|---|---|
| t01_gz_materials | ['list_materials'] | ✅ | ['list_materials'] | ✅ |
| t02_gh_materials | ['list_materials'] | ✅ | ['list_materials'] | ✅ |
| t03_gz_hotline | ['get_service_info'] | ✅ | ['get_service_info'] | ✅ |
| t04_gh_hotline | ['get_service_info'] | ✅ | ['get_service_info'] | ✅ |
| t05_unknown | （未调用） | ✅ | （未调用） | ✅ |

## 结论

1. **系统提示决定 `auto` 是否可靠**：同一网关、同一批工具，在*没有*“必须调用工具”约束的裸探测中，`auto` 直接凭先验编造（出现知识库没有的户口簿/结婚证/收入证明，`tool_calls=[]`）；加上“必须调用工具获取事实”的 system prompt 后，`auto` 5/5 正确调用。**结论不是“auto 不能用”，而是“auto 依赖提示约束与模型遵循度，必须配评测”。**
2. **`required` 能强制第一步取证**（首轮 `tool_choice=required` → 后续 `auto` 收尾），适合“必须查库”的业务；但它不适合“本就不需要工具”的闲聊/越界场景（会强行调用），生产应按意图路由决定首轮是否 required。
3. **工具参数要校验**：`call_tool` 对未知工具 / 非法 JSON / 参数不匹配都返回结构化 error 回填给模型，让它自我纠正，而不是抛异常打断 loop。
4. **和现有 LangGraph 图编排的取舍**：显式图可控可测（评测 31/31）、可中断；Function Calling 更通用、易接第三方工具/MCP，但依赖模型遵循指令。生产建议：**稳定业务流程用图，开放工具用 tool loop，两者共用同一批工具实现**。

## 与 MCP 的关系

- Function Calling：模型侧“要调哪个函数、参数是什么”的表达；
- MCP：应用与外部工具/资源之间的协议（JSON-RPC over stdio/HTTP），把 MCP tools 映射成 function schema 即可复用；
- 本实验同一批工具实现（`policy_tools.py`）同时暴露为 OpenAI tools 与 MCP tools（`mcp_server.py`），验证“一份实现、两种接入”。
