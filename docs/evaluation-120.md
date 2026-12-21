# 120 题评测集、人工复核模板与新版报告

> 目标：把原来的 50 题小样本扩成可复现的 120 题评测集，并把 LLM-as-judge 的人工复核流程固定下来。

## 1. 评测集构成

`data/eval/questions.jsonl` 当前共 **120 题**：

- **50 题历史基线**：原 `questions.jsonl`，归档在 `data/eval/questions_50_baseline.jsonl`
- **70 题扩容**：全部基于知识库内 27 个政策分块人工编写，答案类题均带 `gold_doc_ids / gold_chunk_ids / key_points`

| 类别 | 题数 | 类别 | 题数 |
|---|---:|---|---:|
| fact_single 事实/数字 | 46 | followup 多轮追问 | 8 |
| materials 办理材料 | 7 | unanswerable 应拒答 | 10 |
| condition 申请条件 | 11 | ambiguous 模糊需澄清 | 5 |
| procedure 办理流程 | 15 | out_of_scope 越界 | 4 |
| cross_doc 跨文档 | 10 | chitchat 闲聊 | 4 |

判定类型：答案类 **97**、直接回复 **8**、应拒答 **10**、应澄清 **5**；难度：easy **54**、medium **60**、hard **6**。带金标分块的检索题 **97** 道。

## 2. 新版评测报告

运行：

```bash
.venv/bin/python scripts/run_eval.py \
  --questions data/eval/questions.jsonl \
  --concurrency 3 \
  --session-id eval-120-final \
  --out data/eval/report_120.md \
  --results data/eval/results_120.jsonl
```

报告与逐题明细：

- `data/eval/report_120.md`
- `data/eval/results_120.jsonl`（含每题 `trace_id`、回答、引用、grounded、judge 结果）

### 本轮结果

| 指标 | 结果 | 口径 |
|---|---:|---|
| 检索 Recall@5 | **99.5%** | 97 道有金标分块的题 |
| 检索 MRR | **0.922** | 97 道有金标分块的题 |
| 答案正确率（correct） | **98.1%** | 105 道需判分题（答案类 + 直接回复） |
| 答案正确+部分 | **99.0%** | 105 道需判分题 |
| 应拒答正确率 | **100.0%** | 10/10 |
| 答案类误拒率 | **1.0%** | 1/97 |
| 模糊题澄清正确率 | **40.0%** | 2/5 |
| 总通过率 | **95.8%** | 115/120 |
| 单题延迟 P50 / P95 | **4.1s / 8.1s** | 并发 3；外部网关抖动时 P95 会明显放大 |

> 延迟说明：本轮有 5 个请求出现网关长尾（最大约 163.5s），但 P50/P95 仍按全部 120 题统计；因此延迟数字只用于同配置回归，不应和单线程历史数字直接比较。

## 3. 未通过样本（5 条）

| 题号 | 类型 | 现象 | 下一步 |
|---|---|---|---|
| q096 | cross_doc | 公租房办理时间只召回到 1/2 金标块，误称无法回答 | 进 Bad Case 工作台；检查「办理时间」与「办理时限」的查询改写/检索 |
| q112 | ambiguous | 「办这个要多久？」直接答了个体户，没有先澄清 | 进 Bad Case 工作台；加强无主语追问的 `ambiguous` 路由 |
| q113 | ambiguous | 「在哪里办理？」直接答了个体户，没有先澄清 | 同上 |
| q114 | ambiguous | 「这个收费吗？」直接答「不收费」，没有澄清指代 | 同上 |
| q118 | chitchat | 「谢谢」回复通用自我介绍，未回应感谢 | 优化闲聊模板/判分要点，保持轻量 |

这 5 条没有从报告中隐藏；它们就是下一轮 Bad Case 回流和优化的输入。

## 4. 人工复核模板

从 `results_120.jsonl` 按 LLM verdict 分层抽样 30 条，生成：

```bash
.venv/bin/python scripts/run_judge_calibration.py --prepare-review \
  --results data/eval/results_120.jsonl \
  --questions data/eval/questions.jsonl \
  --review-out data/eval/manual_review_template.csv \
  --sample 30 --seed 42
```

`manual_review_template.csv` 字段：

- 题目与标准：`id / question / gold_answer / key_points / must_not`
- 候选回答与 judge：`candidate_answer / llm_verdict / llm_reason`
- 切片信息：`slice / expected_behavior / difficulty / trace_id`
- 人工填写：`human_verdict`（`correct | partial | wrong`）、`human_reason`、`reviewer`、`reviewed_at`

填完后复算一致率、Cohen's kappa、混淆矩阵和逐类 F1：

```bash
.venv/bin/python scripts/run_judge_calibration.py \
  --from-review-csv data/eval/manual_review_template.csv \
  --out data/eval/manual_review_report.md \
  --out-results data/eval/manual_review_results.jsonl
```

本轮抽样分布为 **29 条 correct + 1 条 partial**，反映当前 judge 在 120 题上的高通过率；人工复核完成后才能把「LLM judge 一致率」当作当前数据集的校准结果，而不是只引用 15 条种子集。

## 5. 兼容与边界

- 历史 50 题基线未丢失：`questions_50_baseline.jsonl`、`report.md`、`manual_review_template_50.csv` 均保留。
- 120 题仍只有 **2 篇政策文档**，指标不能外推到其他城市/事项；下一步应增加文档与真实线上抽样。
- 当前 30 条模板是**待人工填写**，不是已完成的人工标注；不要把未填写的模板当作人工校准结果。
- 评测是离线回归，不替代线上监控；线上点踩/拒答仍通过 Bad Case 工作台回流到 `promoted_questions.jsonl`。
