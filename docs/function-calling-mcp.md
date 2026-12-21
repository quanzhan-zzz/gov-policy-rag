# Function Calling / MCP 最小实验

> 目标：把「政策检索 / 材料清单 / 办理指引 / 事项识别 / 材料清单草稿」封装成**同一批工具**，分别通过 **OpenAI Function Calling（tool loop）** 与 **MCP server/client** 两条路径调用；在最小协议实验上加入**真实混合检索**与**写操作人工确认**。

## 1. 结构

```text
src/policy_rag/tools/
├── policy_tools.py   # 7 个工具（5 只读 + 2 写操作）+ DraftStore（确认/幂等/TTL）
├── specs.py          # Pydantic 自动生成 OpenAI tools JSON Schema，不手抄
├── tool_loop.py      # required → auto tool loop + 写操作 confirm_write 门控
├── mcp_server.py     # 同一批工具暴露为 MCP tools（stdio，MCPServer）
└── mcp_client.py     # MCP client：list_tools / call_tool / 同会话 mcp_session
scripts/run_tool_eval.py   # 6 用例 × (auto, required) + 真实 HybridRetriever 探针
tests/test_tools_mcp.py    # 21 个单测（检索注入/schema/写确认/tool loop/MCP 往返）
```

## 2. 工具清单

### 只读工具

| 工具 | 作用 |
|---|---|
| `search_policy(query, matter="")` | 优先走注入的 `HybridRetriever`（向量 + BM25 + RRF + rerank），返回 `ref/chunk_id/doc_id/title/section/score/text` 与 `engine`；空结果/异常返回结构化说明；未注入时回退静态 `POLICY_DB`（离线单测/最小 MCP 往返） |
| `list_materials(matter)` | 某事项的办理材料；个体工商户返回空数组 + 「无需自备纸质材料」说明 |
| `get_service_info(matter)` | 办理地点、办公时间、咨询/监督电话 |
| `detect_matter(text)` | 规则识别事项（`gongzufang` / `getihu` / `unknown`） |
| `list_checklist_drafts()` | 列出当前进程内保存的材料清单草稿（调试/演示） |

### 写操作工具（两阶段确认 + 幂等）

| 工具 | 语义 |
|---|---|
| `create_checklist_draft(matter, applicant_type="", note="", request_id="")` | 第一次只返回 `status=pending_confirmation` + 预览 + `confirm_token`，**确认前不落库**；相同 `request_id` 重试返回同一草稿，不重复创建；已确认的 `request_id` 返回 `already_confirmed` |
| `confirm_checklist_draft(confirm_token)` | 凭 token 确认草稿；重复确认返回 `already_confirmed`，不重复写入 |
| `list_checklist_drafts()` | 只读查看状态（`pending_confirmation` / `confirmed`）与统计 |

`DraftStore` 当前为线程安全内存存储，带 1 小时 TTL、`request_id → token` 幂等索引；进程重启会丢失（生产化见第 6 节）。

## 3. 快速运行

```bash
# 1) MCP 往返（无需 LLM）
.venv/bin/python -m policy_rag.tools.mcp_client "公租房申请需要哪些材料？"

# 2) Function Calling tool loop（真实 LLM；只读问题）
.venv/bin/python - <<'PY'
from policy_rag.tools.tool_loop import run_tool_loop
r = run_tool_loop("公租房申请法定办结时限是多少个工作日？")
print(r.answer)
print([(c.name, c.arguments, c.ok) for c in r.tool_calls])
PY

# 3) 写操作两阶段确认（无需 LLM 的确定性演示）
.venv/bin/python - <<'PY'
import json
from policy_rag.tools.policy_tools import create_checklist_draft, confirm_checklist_draft
a = json.loads(create_checklist_draft("gongzufang", request_id="demo-001"))
b = json.loads(confirm_checklist_draft(a["confirm_token"]))
c = json.loads(confirm_checklist_draft(a["confirm_token"]))
print(a["status"], a["reused"], a["confirm_token"])
print(b["status"], c["status"])
PY

# 4) 对比评测（auto vs required；真实检索 + 真实 LLM）
.venv/bin/python scripts/run_tool_eval.py
```

Tool loop 的写操作门控：

```python
from policy_rag.tools.tool_loop import run_tool_loop

# 不传 confirm_write：遇到写工具立即停止，不执行，返回 pending_confirmation
blocked = run_tool_loop("帮我生成公租房申请材料清单草稿")

# 传入人工确认回调：返回 True 才执行；返回 False 会把「用户拒绝写操作」回填给模型
approved = run_tool_loop(
    "帮我生成公租房申请材料清单草稿",
    confirm_write=lambda name, args: True,
)
```

## 4. 关键实现点

1. **schema 自动生成**：`specs.py` 用 Pydantic 模型生成 JSON Schema，避免工具实现与 schema 不一致。
2. **参数校验与结构化错误**：`call_tool` 对未知工具 / 非法 JSON / 参数不匹配返回 `{"error": ...}` 回填给模型，不直接打断 loop。
3. **首轮强制取证**：`tool_choice="required"`（第 1 轮）→ `"auto"`（后续），降低模型跳过工具凭先验编造的概率。
4. **轮次保护与 trace**：`max_rounds`（默认 4）防死循环；`ToolLoopResult` / `ToolCallRecord` 记录 `name/arguments/ok/result/error/requires_confirmation/confirmed/latency_ms/pending_confirmation`。
5. **写操作门控**：`TOOL_REGISTRY` 第二项标记只读与否（`False` = 写）。写工具执行前必须通过 `confirm_write`；未传回调时返回 `pending_confirmation` 且**不执行**，拒绝时结构化回填，同意才执行并记录 `confirmed=True`。
6. **业务层二次确认**：`create_checklist_draft` 只生成待确认预览和 token，`confirm_checklist_draft` 才确认；`request_id` 幂等 + token 重复确认幂等，形成「运行时门控 + 业务确认」两层保护。
7. **一份实现、两种接入**：`policy_tools.py` 同时被 `specs.py`（OpenAI tools）与 `mcp_server.py`（MCP tools）复用。
8. **MCP 同会话状态**：草稿状态在 MCP server 子进程内存中，`mcp_client.mcp_session()` 复用同一个子进程，才能在同一次交互里 `create → confirm → list`；新建进程/会话不会保留旧草稿（正常限制，不是静默成功）。

## 5. 实测结论（`data/eval/tool_call_report.md`）

- 6 个用例（两事项材料、两事项电话、越界问题、公租房法定时限），真实 LLM `hy4flash-free`，`search_policy` 注入真实 `HybridRetriever`（27 chunks，探针命中 5 条，`engine=hybrid_bm25_vector_rerank`）。
- **`tool_choice=auto` 通过 6/6；`tool_choice=required`（首轮强制）通过 6/6**。
- 材料/电话题优先调用专用工具；新增时限题调用 `search_policy`，真实检索命中「法定办结 55 个工作日」。
- 写操作确认、幂等、TTL、tool loop 门控和 MCP 同会话往返由 `tests/test_tools_mcp.py` 的 21 个确定性单测覆盖；项目全量 `pytest` 为 **83 passed**。

更重要的发现来自此前的**裸探测**：

| 场景 | 结果 |
|---|---|
| 无「必须调用工具」约束 + `tool_choice=auto` | **`tool_calls=[]`，直接编造**「户口簿、结婚证、收入证明」等知识库没有的材料 |
| 有明确 system 约束 + `auto` | 正确调用工具（本版 6/6） |
| `tool_choice=required`（首轮） | 强制取证（本版 6/6）；但不适合闲聊/越界（会强行调用） |

结论：
- `auto` 不是不能用，而是**依赖提示约束与模型遵循度**，必须配评测与回归；
- 「工具返回结果」≠「模型一定使用」——提示里要明确「必须调用工具、只依据工具结果回答」；
- 稳定业务流程用**显式图**（可控、可测、可中断），开放工具用 **tool loop / MCP**，两者共用工具实现。

## 6. MCP 与 Function Calling 的区别（面试口径）

| 维度 | Function Calling | MCP |
|---|---|---|
| 定义 | 模型侧「调用哪个函数、参数是什么」的表达机制 | 应用与外部工具/资源之间的**协议**（JSON-RPC 2.0，stdio / HTTP） |
| 谁定义 | 应用把 JSON Schema 传给模型 | server 声明 tools / resources / prompts，client 发现并调用 |
| 复用 | 每个应用各自接工具 | 一次实现，多个 host/client 复用 |
| 本实验 | `specs.py` + `tool_loop.py` | `mcp_server.py` + `mcp_client.py`（stdio，同一 server 会话） |

MCP 不是替代 Function Calling：client 可以把 MCP tools 映射成 function schema 交给模型，模型仍通过 `tool_calls` 表达意图。

## 7. 生产化缺口（诚实清单）

- 工具鉴权、租户隔离、最小权限；当前没有用户/角色模型，MCP server 也未认证。
- 写操作状态只在进程内存（1h TTL），重启丢失；生产应落 Postgres/Redis，`request_id` 建唯一约束并配合事务/outbox。
- `confirm_token` 未绑定用户/租户/参数哈希，也未做持久化审计；生产需要签名/不可预测 token、审批人、操作日志与回放保护。
- 工具级超时、重试、熔断、限流、审计日志缺失。
- MCP 仅跑 stdio；HTTP/SSE 部署、认证、跨进程状态与健康检查未做。
- `search_policy` 的真实 `HybridRetriever` 当前由评测脚本注入；MCP 进程默认仍走静态回退（便于无数据库/模型的协议单测），生产 host 应在启动时统一注入运行时检索器。
