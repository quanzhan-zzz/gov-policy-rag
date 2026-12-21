# Bad Case 回流工作台

> 目标：把线上失败样本从「用户点踩/拒答」变成可回归的评测题，而不是直接改 Prompt 赌效果。

## 1. 闭环流程

```mermaid
flowchart LR
    A[用户点踩 feedback] --> D[Bad Case 聚合]
    B[拒答 refused] --> D
    C[grounded=false] --> D
    J[judge 人工校准不一致] --> D
    D --> E[人工复核工作台]
    E -->|补齐 gold_answer / key_points| F[promote]
    E -->|范围外/重复| G[ignore]
    G -->|重新打开| E
    F --> H[data/eval/promoted_questions.jsonl]
    H --> I[run_eval.py --include-promoted]
    I --> K[回归结果 / 新 Bad Case]
    K --> D
```

核心原则：**基础 120 题评测集不直接被线上反馈污染**。回流题单独落盘，评测时按 `id` 合并；重复 promote 幂等，不会反复追加同一题。

## 2. 样本来源

`BadCaseService` 聚合四类来源：

| source | 触发条件 | 说明 |
|---|---|---|
| `feedback` | `GET /feedback` 中 `vote=down` | 关联会话轮次，带上点踩原因和备注 |
| `refusal` | 会话消息 `refused=true` | 本应拒答或错误拒答都值得人工看 |
| `ungrounded` | 会话消息 `grounded=false` | 有回答但依据校验不通过 |
| `judge_mismatch` | `judge_calibration_results.jsonl` 中人工/LLM 判定不一致 | 用于校准 judge 或补评测题 |

同一会话同一轮会按稳定 `case_id` 去重；`case_id` 由 `conversation_id + turn_index` 哈希得到，judge 样本使用 `bc-judge-*`。

## 3. 状态机与人工动作

```text
pending ──promote──> promoted（写入评测集，幂等）
   │
   └──ignore──> ignored ──reopen──> pending
```

- **promote**：必须填写 `gold_answer`；`answer/direct` 至少 1 个 `key_point`；支持 `expected_behavior` = `answer/direct/refuse/clarify`、`must_not`、分类、难度和审核备注。
- **ignore**：记录原因，不进入评测集；已 promoted 的题不允许直接忽略。
- **reopen**：只允许把 ignored 重新打开，避免误操作丢样本。

## 4. 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/bad-cases?status=&source=&limit=` | 聚合列表，返回 `cases / total / pending / by_source / backend` |
| POST | `/bad-cases/{case_id}/promote` | 人工补标准答案并写入 `promoted_questions.jsonl` |
| POST | `/bad-cases/{case_id}/ignore` | 忽略样本并记录备注 |
| POST | `/bad-cases/{case_id}/reopen` | 重新打开已忽略样本 |

前端入口：左侧栏「问题回流」→ 状态/来源筛选 → 点击卡片打开审核弹窗 → 回流评测集 / 忽略 / 重新打开。

## 5. 持久化与评测回归

| 文件 | 作用 | Git |
|---|---|---|
| `data/eval/bad_case_decisions.json` | 本地单机决策存储（原子替换写），记录状态、人工答案、快照 | 已忽略 |
| `data/eval/promoted_questions.jsonl` | 回流评测题，一行一题 | 已忽略 |
| `data/eval/questions.jsonl` | 120 题基础评测集，不因线上反馈直接改动 | 跟踪 |

运行回归：

```bash
# 只跑 120 题基础集
.venv/bin/python scripts/run_eval.py

# 基线 + 已回流题
.venv/bin/python scripts/run_eval.py --include-promoted \
  --out data/eval/report-with-promoted.md

# 只验证合并逻辑（不调用模型）
.venv/bin/python -m pytest tests/test_bad_cases.py -q
```

`run_eval.py` 按 `id` 合并：回流题如果与基线 `id` 相同会覆盖基线题，新 `id` 追加到末尾；基础文件本身保持不变。

## 6. 面试怎么讲

**问题：线上答错了，为什么不能直接改 Prompt？**

> 直接改 Prompt 只验证了一个样本，可能把原来 120 题里的其他题改坏，而且无法回滚。我的做法是把失败样本先进入 Bad Case 工作台：聚合点踩/拒答/grounded=false/judge 不一致 → 人工补 gold answer 和要点 → 写入单独的 promoted 评测集 → 用 `--include-promoted` 做回归；通过后再考虑改 Prompt、检索或模型配置。这样每次改动都有对照集和失败样本依据。

**问题：为什么用 JSON 文件而不是直接上数据库？**

> 当前是本地学习/演示项目，工作台需要单机可运行、零中间件依赖；`DecisionStore` 抽象成接口，内存用于测试，JSON 用于本地持久化，生产可以替换成 Postgres，不影响服务层和前端。并发写入用进程内锁 + 临时文件原子替换，单机够用，但不宣称多实例生产级。

## 7. 当前边界

- 决策存储是单机 JSON，未做多实例并发、登录鉴权、审核人绑定和操作审计表。
- 未做自动聚类/去重（目前按会话轮次稳定 id 去重）、优先级评分、审核 SLA。
- `promoted_questions.jsonl` 是评测资产，不是线上训练数据；不会自动改 Prompt 或模型。
- 新增回流题后仍需人工跑回归并看逐题结果，系统不会自动宣布“修复”。
