# Langfuse Tracing 与可观测性

> 目标：每条问答/办事/工具调用都能回答四个问题——**做了什么、哪一步慢、花了多少 token、结果好不好**；同时不把 Langfuse 变成项目启动的硬依赖。

## 1. 两种运行模式

| 模式 | 配置 | 行为 |
|---|---|---|
| 真实 Langfuse（推荐生产） | `LANGFUSE_ENABLED=true` + `LANGFUSE_PUBLIC_KEY/SECRET_KEY`（可选 `LANGFUSE_HOST`） | 通过 Langfuse Python SDK v5 / OTel 上报 trace、observation、generation、score |
| 本地 JSONL 兜底（默认可用） | `TRACE_JSONL_ENABLED=true`，不配 Key | 每次 trace 写一行 JSON 到 `data/traces/traces.jsonl`，可离线 grep/聚合/评测 |
| 关闭 | `TRACE_JSONL_ENABLED=false` 且 `LANGFUSE_ENABLED=false` | 所有 tracing 为 no-op，不影响业务 |

配置见 `.env.example`；`data/traces/` 已加入 `.gitignore`，不会把运行 trace 提交到仓库。

```bash
# 最小本地验证（无需 Langfuse 账号）
.venv/bin/python scripts/run_eval.py --limit 1 \
  --out /tmp/eval-smoke.md --results /tmp/eval-smoke-results.jsonl \
  --session-id trace-smoke

# 看本地 trace（每行一个 trace JSON，含 observations/scores）
tail -n 1 data/traces/traces.jsonl | .venv/bin/python -m json.tool
```

## 2. 接入点与 span 结构

```text
api.chat / api.chat.stream / api.chat.regenerate
├── rag.normalize                  # 意图 + 过滤条件
├── rag.rewrite                    # 查询改写
│   └── llm.chat_json              # generation: prompt/answer/usage
├── rag.retrieve                   # 向量 + BM25 + RRF
│   ├── llm.embed_query            # embedding observation
│   ├── llm.embed_query            # 多条改写查询
│   └── …
├── rag.grade                      # rerank + 阈值
├── rag.generate
│   └── llm.chat / llm.chat_stream
├── rag.verify
│   └── llm.chat_json
└── rag.finalize / rag.refuse

api.assistant.run
├── llm.chat_with_tools
└── tool_execution（工具轨迹写入 approval/result）

api.precheck.start / api.precheck.review
├── precheck.supervisor
├── precheck.material_agent
├── precheck.policy_agent
├── precheck.consistency_agent
├── precheck.report_agent
└── precheck.human_review

eval.item（run_eval.py）
├── 上面的 RAG 图节点
├── judge.llm → llm.chat_json
└── scores: eval.recall_at_k / eval.mrr / eval.passed / eval.latency_ms / judge.score / judge.verdict
```

实现位置：`src/policy_rag/observability.py`；业务代码统一通过 `get_tracer().trace()/span()/score()`，不直接耦合 Langfuse SDK。

## 3. Trace 字段

本地 JSONL 每行示例：

```json
{
  "trace_id": "…",
  "name": "eval.item",
  "session_id": "eval-20261222-0150",
  "user_id": null,
  "tags": ["eval", "fact_single", "easy"],
  "input": {"id": "q001", "question": "…"},
  "output": {"verdict": "correct", "passed": true},
  "observations": [
    {"name": "rag.retrieve", "type": "chain", "latency_ms": 5874.2},
    {"name": "llm.embed_query", "type": "embedding", "parent_id": "…"}
  ],
  "scores": [
    {"name": "eval.recall_at_k", "value": 1.0},
    {"name": "judge.verdict", "value": "correct", "data_type": "CATEGORICAL"}
  ],
  "status": "ok",
  "latency_ms": 13775.4
}
```

脱敏规则：`api_key`、`secret_key`、`authorization`、`password`、`confirm_token`、`token` 等 key 自动替换为 `[REDACTED]`；字符串/列表/嵌套对象有长度上限，防止 trace 膨胀。

问答接口返回的 payload 会携带 `trace_id`；用户点击 👍/👎 时，`/feedback` 会给对应 trace 追加 `user.feedback`（1/0）score，便于在 Langfuse 中直接关联答案质量与反馈。

## 4. 评测 trace 与人工校准

- `scripts/run_eval.py` 每题创建一个 `eval.item` trace：`session_id` 默认 `eval-时间戳`，并把 Recall@K、MRR、通过率、延迟、judge score 写成 trace scores。
- `scripts/run_judge_calibration.py` 每条校准样本创建 `judge_calibration.item` trace，写 `judge.agreement`、`judge.score`、`judge.verdict`。
- 用户反馈通过 `Tracer.score_trace(trace_id, "user.feedback", 1.0/0.0)` 回写；无 Langfuse 时追加本地 `kind=score` JSONL 行。
- 人工复核流程：
  1. `--prepare-review` 从 `data/eval/results_120.jsonl` 抽 30 条生成 CSV（按 verdict 分层抽样）；
  2. 人工填 `human_verdict` / `human_reason` / `reviewer`；
  3. `--from-review-csv` 复算一致率、Cohen's kappa、混淆矩阵和逐类 F1。
- 种子校准集：`data/eval/judge_calibration_cases.jsonl`，15 条，覆盖 correct/partial/wrong；当前基线报告 `data/eval/judge_calibration_report.md`。

## 5. 当前边界（诚实清单）

- 已有 **trace / span / generation / score / 本地 JSONL**；未做告警规则、Grafana 看板、采样成本预算、自动异常归因。
- 已完成 **LLM judge 与人工种子标注的一致性校准**；真实线上回答仍需项目维护者定期抽检，不能把种子集 100% 一致当作泛化保证。
- 本地 JSONL 是单机文件；生产建议直接接 Langfuse 或 OTel Collector，并增加 trace 轮转/保留策略。
- `STREAM` 请求可能因浏览器断开而提前结束，trace 会以未完整输出/异常状态结束；这是观测事实，不作为业务成功依据。
