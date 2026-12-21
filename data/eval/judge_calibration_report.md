# LLM-as-judge 人工校准报告

- 数据来源：种子校准集 `data/eval/judge_calibration_cases.jsonl`
- 样本数：15
- 人工/LLM 完全一致率：100.0%
- Cohen's kappa：1.0
- 追踪：backend=`jsonl` ｜ session_id=`judge-cal-demo` ｜ 本地 JSONL=`data/traces/traces.jsonl`

## 混淆矩阵（行=人工，列=LLM judge）

| 人工 \ LLM | correct | partial | wrong |
|---|---:|---:|---:|
| correct | 6 | 0 | 0 |
| partial | 0 | 6 | 0 |
| wrong | 0 | 0 | 3 |

## 逐类指标

| 类别 | Precision | Recall | F1 | 人工样本数 |
|---|---:|---:|---:|---:|
| correct | 1.00 | 1.00 | 1.00 | 6 |
| partial | 1.00 | 1.00 | 1.00 | 6 |
| wrong | 1.00 | 1.00 | 1.00 | 3 |

## 不一致样本（0 条）

（无）

## 说明

- `human_verdict` 为人工复核标签；种子校准集用于验证 judge 流程与标注口径，真实上线应定期从 `results.jsonl` 抽样本人工复核。
- Cohen's kappa 越低，说明 LLM judge 与人工口径偏差越大；此时应优先修订 `JUDGE_SYSTEM`/要点定义，再重新跑校准，而不是只改提示词追求高分。
