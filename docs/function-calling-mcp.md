# Function Calling / MCP 实验与 AI 工具助手

> 目标：把「政策检索 / 材料清单 / 办理指引 / 事项识别 / 材料清单草稿」封装成**同一批工具**，同时完成三件事：
> 1. OpenAI Function Calling tool loop；2. MCP stdio server/client；3. 面向用户的**首页「AI 工具助手」+ 人工审批 + Postgres 持久化**闭环。

## 1. 结构

```text
src/policy_rag/tools/
├── policy_tools.py       # 7 个工具（5 只读 + 2 写操作）+ DraftStore（确认/幂等/TTL）
├── specs.py              # Pydantic 自动生成 OpenAI tools JSON Schema
├── tool_loop.py          # required → auto tool loop + 写操作 confirm_write 门控
├── assistant_store.py    # Postgres tool_approvals / tool_drafts + 内存兜底
├── assistant_service.py  # 工具循环 → 待确认 → 审批执行 → 草稿落库
├── mcp_server.py         # 同一批工具暴露为 MCP tools（stdio，MCPServer）
└── mcp_client.py         # MCP client：list_tools / call_tool / 同会话 mcp_session
scripts/run_tool_eval.py            # 6 用例 × (auto, required) + 真实 HybridRetriever
tests/test_tools_mcp.py             # 21 个单测（检索/schema/写确认/tool loop/MCP）
tests/test_assistant_api.py         # 7 个单测（状态机/API/幂等/拒绝/过期）
tests/test_assistant_store_postgres.py  # 2 个 Postgres 跨实例/原子迁移测试
```

前端入口：首页顶部「工具助手」→ 输入任务 → 展示工具调用轨迹 → 写操作审批卡（确认保存 / 取消）→ 右侧已确认草稿列表。

## 2. 工具清单

### 只读工具（5）

| 工具 | 作用 |
|---|---|
| `search_policy(query, matter="")` | 优先走注入的 `HybridRetriever`（向量 + BM25 + RRF + rerank），返回 `ref/chunk_id/doc_id/title/section/score/text` 与 `engine`；空结果/异常返回结构化说明；未注入时回退静态 `POLICY_DB` |
| `list_materials(matter)` | 某事项的办理材料；个体工商户返回空数组 + 「无需自备纸质材料」说明 |
| `get_service_info(matter)` | 办理地点、办公时间、咨询/监督电话 |
| `detect_matter(text)` | 规则识别事项（`gongzufang` / `getihu` / `unknown`） |
| `list_checklist_drafts()` | 列出当前存储中的材料清单草稿（只读） |

### 写操作工具（2，外部审批 + 内部两阶段确认）

| 工具 | 语义 |
|---|---|
| `create_checklist_draft(matter, applicant_type="", note="", request_id="")` | 第一次返回 `pending_confirmation` + 预览 + `confirm_token`；相同 `request_id` 重试返回同一草稿，不重复创建；已确认的 `request_id` 返回 `already_confirmed` |
| `confirm_checklist_draft(confirm_token)` | 凭 token 确认草稿；重复确认返回 `already_confirmed`，不重复写入 |

独立工具/MCP 默认用线程安全内存 `DraftStore`（1h TTL、`request_id → token` 幂等索引）；Web API 路径由 `PostgresDraftStore` 持久化到 `tool_drafts`，进程重启/多实例可共享。

## 3. 产品闭环：AI 工具助手 + 人工审批

```text
POST /assistant/run
  → 服务端跑 tool loop（真实混合检索 + 只读工具可执行）
  → 若模型请求写工具：不执行，保存 tool_approvals（status=pending），返回 confirmation_id + preview
POST /assistant/confirm { confirmation_id, approve }
  → pending → executing（条件 UPDATE 原子抢占）
  → approve=true：执行工具；create 后自动用内部 token 完成 confirm，落 tool_drafts，再置 approved
  → approve=false：置 rejected，永不执行写操作
GET /assistant/drafts     # 已确认草稿（Postgres tool_drafts）
GET /assistant/approvals  # 审批审计：问题/参数/预览/决策备注/结果/时间
```

关键边界：

- 客户端只能提交 `confirmation_id + approve + note`，**不能提交工具名或参数**；执行使用服务端保存的审批单，防止伪造写操作。
- `POST /assistant/run|confirm` 自动挂入 `observability.py` 的 trace，记录工具轨迹、审批状态和耗时；无 Langfuse Key 时写入本地 `data/traces/traces.jsonl`。
- `tool_approvals.request_id` 与 `tool_drafts.request_id` 都有唯一约束；重复提交/重复确认幂等。
- `pending → executing/approved/rejected/failed/expired` 用条件 UPDATE 迁移，并发重复确认只执行一次。
- 审批结果/轨迹不保存临时 `confirm_token`，只保留确认后的业务草稿和脱敏轨迹。
- 前端展示两层过程：工具调用轨迹 + 待确认预览（材料清单）；刷新后右侧仍能查到已确认草稿。

## 4. 快速运行

```bash
# 1) 启动服务后打开 http://127.0.0.1:8000/，点顶部「工具助手」
# 2) MCP 往返（无需 LLM）
.venv/bin/python -m policy_rag.tools.mcp_client "公租房申请需要哪些材料？"

# 3) Function Calling tool loop（真实 LLM；只读问题）
.venv/bin/python - <<'PY'
from policy_rag.tools.tool_loop import run_tool_loop
r = run_tool_loop("公租房申请法定办结时限是多少个工作日？")
print(r.answer)
print([(c.name, c.arguments, c.ok) for c in r.tool_calls])
PY

# 4) 对比评测（真实 LLM + 真实混合检索）
.venv/bin/python scripts/run_tool_eval.py
```

## 5. 关键实现点

1. **schema 自动生成**：`specs.py` 用 Pydantic 模型生成 JSON Schema，避免工具实现与 schema 不一致。
2. **参数校验与结构化错误**：`call_tool` 对未知工具 / 非法 JSON / 参数不匹配返回 `{"error": ...}` 回填给模型，不直接打断 loop。
3. **首轮强制取证**：`tool_choice="required"`（第 1 轮）→ `"auto"`（后续），降低模型跳过工具凭先验编造的概率。
4. **轮次保护与 trace**：`max_rounds`（默认 4）防死循环；`ToolLoopResult` / `ToolCallRecord` 记录 `name/arguments/ok/result/error/requires_confirmation/confirmed/latency_ms/pending_confirmation`。
5. **写操作门控**：`TOOL_REGISTRY` 第二项标记只读与否（`False` = 写）。写工具执行前必须通过 `confirm_write`；未传回调时返回 `pending_confirmation` 且不执行，拒绝时结构化回填，同意才执行。
6. **业务层二次确认**：`create_checklist_draft` 只生成待确认预览和 token，`confirm_checklist_draft` 才确认；`request_id` 幂等 + token 重复确认幂等，形成「API 人工审批 + 工具业务确认」两层保护。
7. **一份实现、多种接入**：`policy_tools.py` 同时被 `specs.py`（OpenAI tools）、`mcp_server.py`（MCP tools）和 `assistant_service.py`（Web API）复用。
8. **MCP 同会话状态**：独立 MCP stdio 草稿状态在子进程内存中，`mcp_client.mcp_session()` 复用同一个子进程才能 `create → confirm → list`；API 路径改为 Postgres，不受此限制。

## 6. 实测结论（`data/eval/tool_call_report.md`）

- 6 个用例（两事项材料、两事项电话、越界问题、公租房法定时限），真实 LLM `hy4flash-free`，`search_policy` 注入真实 `HybridRetriever`（27 chunks，探针命中 5 条，`engine=hybrid_bm25_vector_rerank`）。
- **`tool_choice=auto` 通过 6/6；`tool_choice=required`（首轮强制）通过 6/6**。
- 材料/电话题优先调用专用工具；新增时限题调用 `search_policy`，真实检索命中「法定办结 55 个工作日」。
- 写操作审批、幂等、拒绝、过期、Postgres 跨实例共享由 `test_tools_mcp.py`（21）+ `test_assistant_api.py`（7）+ `test_assistant_store_postgres.py`（2）覆盖；项目全量 `pytest` 为 **92 passed**（本机 Postgres 已启动）。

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

## 7. MCP 与 Function Calling 的区别（面试口径）

| 维度 | Function Calling | MCP |
|---|---|---|
| 定义 | 模型侧「调用哪个函数、参数是什么」的表达机制 | 应用与外部工具/资源之间的**协议**（JSON-RPC 2.0，stdio / HTTP） |
| 谁定义 | 应用把 JSON Schema 传给模型 | server 声明 tools / resources / prompts，client 发现并调用 |
| 复用 | 每个应用各自接工具 | 一次实现，多个 host/client 复用 |
| 本实验 | `specs.py` + `tool_loop.py` | `mcp_server.py` + `mcp_client.py`（stdio，同一 server 会话） |

MCP 不是替代 Function Calling：client 可以把 MCP tools 映射成 function schema 交给模型，模型仍通过 `tool_calls` 表达意图。

## 8. 生产化缺口（诚实清单）

- 工具鉴权、租户隔离、最小权限、审批人身份绑定；当前为单用户演示，没有登录体系。
- `confirm_token` 未绑定用户/租户/参数哈希；生产需要签名 token、审批人、权限校验与操作审计查询接口。
- 工具级超时、重试、熔断、限流、监控告警未做；当前只有 `max_rounds` 和结构化错误。
- MCP 仅跑 stdio；HTTP/SSE 部署、认证、跨进程状态与健康检查未做。
- 独立 MCP server 进程仍使用内存 `DraftStore`；Web API 路径已是 Postgres，两者统一需要把运行时可注入存储接到 MCP server。
- `search_policy` 的真实 `HybridRetriever` 当前由评测脚本/API 注入；MCP 进程默认走静态回退，生产 host 应在启动时统一注入运行时检索器。
