# Function Calling / MCP 最小实验

> 目标：把「政策检索 / 材料清单 / 办理指引 / 事项识别」封装成**同一批工具**，分别通过
> **OpenAI Function Calling（tool loop）** 与 **MCP server/client** 两条路径调用，量化两者取舍。

## 1. 结构

```
src/policy_rag/tools/
├── policy_tools.py   # 工具实现（纯函数，返回 JSON 字符串；错误也是结构化数据）
├── specs.py          # OpenAI tools schema（Pydantic 自动生成，不手抄）
├── tool_loop.py      # 模型 → tool_calls → 执行 → tool 回填 → 最终答案
├── mcp_server.py     # 同一批工具暴露为 MCP tools（stdio）
└── mcp_client.py     # MCP client：list_tools / call_tool（拉起 server 子进程）
scripts/run_tool_eval.py   # 5 用例 × (auto, required) 对比评测 → data/eval/tool_call_report.md
tests/test_tools_mcp.py    # 12 个单测（工具/schema/tool loop/MCP stdio 往返）
```

工具清单（只读）：

| 工具 | 作用 |
|---|---|
| `search_policy(query, matter="")` | 检索政策，返回材料/条件/时限/地点/电话 |
| `list_materials(matter)` | 某事项的办理材料（个体户返回空数组 + 说明） |
| `get_service_info(matter)` | 办理地点、办公时间、咨询/监督电话 |
| `detect_matter(text)` | 规则识别事项（gongzufang / getihu / unknown） |

## 2. 快速运行

```bash
# 1) MCP 往返（无需 LLM，验证 server/client）
.venv/bin/python -m policy_rag.tools.mcp_client "公租房申请需要哪些材料？"

# 2) Function Calling tool loop（真实 LLM）
.venv/bin/python - <<'PY'
from policy_rag.tools.tool_loop import run_tool_loop
r = run_tool_loop("公租房申请需要哪些材料？")
print(r.answer); print([(c.name, c.arguments, c.ok) for c in r.tool_calls])
PY

# 3) 对比评测（auto vs required，约 30s）
.venv/bin/python scripts/run_tool_eval.py
```

## 3. 关键实现点

1. **schema 自动生成**：`specs.py` 用 Pydantic 模型生成 JSON Schema，避免「文档 schema 与实现不一致」。
2. **参数校验与结构化错误**：`call_tool` 对未知工具 / 非法 JSON / 参数不匹配都返回 `{"error": ...}` 回填给模型，让它自我纠正；不抛异常打断 loop。
3. **首轮强制取证**：`tool_choice="required"`（第 1 轮）→ `"auto"`（后续），防止模型跳过工具直接凭先验作答。
4. **轮次与超时保护**：`max_rounds`（默认 4）防死循环；`ToolLoopResult` 记录每轮 `name/arguments/ok/result/error` 与 `latency_ms`，可观测可评测。
5. **一份实现、两种接入**：`policy_tools.py` 同时被 `specs.py`（OpenAI tools）和 `mcp_server.py`（MCP tools）复用。

## 4. 实测结论（`data/eval/tool_call_report.md`）

5 个用例（公租房材料/个体户材料/两事项电话/越界问题），`auto` 与 `required` 均 **5/5** 通过（真实 LLM `hy4flash-free`）。

但更重要的发现来自**裸探测**：

| 场景 | 结果 |
|---|---|
| 无「必须调用工具」约束 + `tool_choice=auto` | **`tool_calls=[]`，直接编造**「户口簿、结婚证、收入证明」等知识库没有的材料 |
| 有明确 system 约束 + `auto` | 正确调用工具，5/5 |
| `tool_choice=required`（首轮） | 强制取证，5/5；但不适合闲聊/越界（会强行调用） |

**结论**：
- `auto` 不是不能用，而是**依赖提示约束与模型遵循度**，必须配评测与回归；
- 「工具返回结果」≠「模型一定使用」——提示里要明确「必须调用工具、只依据工具结果回答」；
- 稳定业务流程用**显式图**（可控、可测、可中断），开放工具用 **tool loop / MCP**，两者共用同一批工具实现。

## 5. MCP 与 Function Calling 的区别（面试口径）

| 维度 | Function Calling | MCP |
|---|---|---|
| 定义 | 模型侧「调用哪个函数、参数是什么」的表达机制 | 应用与外部工具/资源之间的**协议**（JSON-RPC 2.0，stdio / HTTP） |
| 谁定义 | 应用把 JSON Schema 传给模型 | server 声明 tools / resources / prompts，client 发现并调用 |
| 复用 | 每个应用各自接工具 | 一次实现，多个 host/client 复用 |
| 本实验 | `specs.py` + `tool_loop.py` | `mcp_server.py` + `mcp_client.py` |

MCP 不是替代 Function Calling：client 可以把 MCP tools 映射成 function schema 交给模型，模型仍通过 tool_calls 表达意图。

## 6. 生产化缺口（诚实清单）

- 工具鉴权与租户隔离（当前工具只读、无权限模型）
- 工具级超时 / 重试 / 熔断 / 审计日志
- 写操作类工具的二次确认（human-in-the-loop）与幂等
- MCP 走 HTTP/SSE 的部署形态与认证（当前只跑 stdio）
- 把 `search_policy` 从静态字典换成真实的 `HybridRetriever`（本实验刻意用确定性数据，先验证协议与 loop）
