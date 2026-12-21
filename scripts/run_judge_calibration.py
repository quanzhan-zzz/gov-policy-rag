"""LLM-as-judge 人工校准：种子校准集 / 真实评测人工复核 CSV → 一致率 + Cohen's kappa。

用法：
  # 1) 从真实评测结果生成待人工复核 CSV
  python scripts/run_judge_calibration.py --prepare-review \
    --results data/eval/results.jsonl --questions data/eval/questions.jsonl \
    --review-out data/eval/manual_review.csv --sample 30

  # 2) 运行 LLM judge，对比 human_verdict，生成报告
  python scripts/run_judge_calibration.py \
    --cases data/eval/judge_calibration_cases.jsonl \
    --out data/eval/judge_calibration_report.md

  # 3) 人工填完 CSV 后，直接复算一致性
  python scripts/run_judge_calibration.py \
    --from-review-csv data/eval/manual_review.csv \
    --out data/eval/manual_review_report.md
"""

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_rag.config import get_settings
from policy_rag.evaluation import VALID_VERDICTS, calibration_metrics, judge_answer
from policy_rag.llm.client import LLMClient
from policy_rag.observability import get_tracer


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _clean_text(value) -> str:
    """CSV 多行字段去掉行尾空白，避免 diff 检查把模型回答中的空格当成尾随空格。"""
    return "\n".join(line.rstrip() for line in str(value or "").strip().splitlines())


def _parse_list(value) -> list:
    if isinstance(value, list):
        return value
    if not value:
        return []
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return [x.strip() for x in str(value).split("|") if x.strip()]


def _load_review_csv(path: Path) -> tuple[list[dict], int]:
    rows: list[dict] = []
    blank = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            human = (raw.get("human_verdict") or "").strip().lower()
            if human not in VALID_VERDICTS:
                blank += 1
                continue
            item = {
                "id": raw.get("id") or "",
                "trace_id": raw.get("trace_id") or "",
                "question": raw.get("question") or "",
                "gold_answer": raw.get("gold_answer") or "",
                "key_points": _parse_list(raw.get("key_points")),
                "must_not": _parse_list(raw.get("must_not")),
                "candidate_answer": raw.get("candidate_answer") or raw.get("answer") or "",
                "human_verdict": human,
                "human_reason": raw.get("human_reason") or "",
                "slice": raw.get("slice") or raw.get("category") or "",
                "llm_verdict": raw.get("llm_verdict") or "",
                "llm_reason": raw.get("llm_reason") or "",
            }
            rows.append(item)
    return rows, blank


def _prepare_review(
    results_path: Path,
    questions_path: Path,
    review_out: Path,
    sample: int,
    seed: int,
) -> None:
    results = _load_jsonl(results_path)
    qs = {x["id"]: x for x in _load_jsonl(questions_path)}
    judged = [r for r in results if r.get("verdict") in VALID_VERDICTS]
    rng = random.Random(seed)
    by_verdict: dict[str, list[dict]] = defaultdict(list)
    for row in judged:
        by_verdict[row["verdict"]].append(row)
    for rows in by_verdict.values():
        rng.shuffle(rows)

    selected: list[dict] = []
    while len(selected) < min(sample, len(judged)):
        added = False
        for verdict in VALID_VERDICTS:
            bucket = by_verdict.get(verdict) or []
            if bucket and len(selected) < sample:
                selected.append(bucket.pop())
                added = True
        if not added:
            break

    review_out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id",
        "question",
        "gold_answer",
        "key_points",
        "must_not",
        "candidate_answer",
        "llm_verdict",
        "llm_reason",
        "slice",
        "expected_behavior",
        "difficulty",
        "trace_id",
        "human_verdict",
        "human_reason",
        "reviewer",
        "reviewed_at",
    ]
    with review_out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in selected:
            q = qs.get(row["id"], {})
            writer.writerow(
                {
                    "id": row["id"],
                    "question": _clean_text(row.get("question") or q.get("question", "")),
                    "gold_answer": _clean_text(q.get("gold_answer", "")),
                    "key_points": json.dumps(q.get("key_points") or [], ensure_ascii=False),
                    "must_not": json.dumps(q.get("must_not") or [], ensure_ascii=False),
                    "candidate_answer": _clean_text(row.get("answer", "")),
                    "llm_verdict": row.get("verdict", ""),
                    "llm_reason": _clean_text(row.get("judge_reason", "")),
                    "slice": row.get("category") or q.get("category", ""),
                    "expected_behavior": q.get("expected_behavior", ""),
                    "difficulty": q.get("difficulty", ""),
                    "trace_id": row.get("trace_id", ""),
                    "human_verdict": "",
                    "human_reason": "",
                    "reviewer": "",
                    "reviewed_at": "",
                }
            )
    print(f"人工复核表已写入 {review_out}（{len(selected)} 条；填 human_verdict=correct/partial/wrong 后运行 --from-review-csv）")


def _write_report(
    rows: list[dict],
    out_path: Path,
    results_path: Path,
    source_desc: str,
    session_id: str,
) -> None:
    metrics = calibration_metrics(rows)
    tracer = get_tracer()
    lines = [
        "# LLM-as-judge 人工校准报告",
        "",
        f"- 数据来源：{source_desc}",
        f"- 样本数：{metrics['n']}",
        f"- 人工/LLM 完全一致率：{metrics['agreement'] * 100:.1f}%" if metrics["agreement"] is not None else "- 人工/LLM 完全一致率：-",
        f"- Cohen's kappa：{metrics['kappa']}" if metrics["kappa"] is not None else "- Cohen's kappa：无法计算（期望一致率为 1 或样本不足）",
        f"- 追踪：backend=`{tracer.backend}` ｜ session_id=`{session_id}` ｜ 本地 JSONL=`{tracer.local_path}`",
        "",
        "## 混淆矩阵（行=人工，列=LLM judge）",
        "",
        "| 人工 \\ LLM | correct | partial | wrong |",
        "|---|---:|---:|---:|",
    ]
    matrix = metrics["matrix"]
    for human in VALID_VERDICTS:
        row = matrix[human]
        lines.append(f"| {human} | {row['correct']} | {row['partial']} | {row['wrong']} |")
    lines += [
        "",
        "## 逐类指标",
        "",
        "| 类别 | Precision | Recall | F1 | 人工样本数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, values in metrics["per_class"].items():
        lines.append(
            f"| {label} | {values['precision']:.2f} | {values['recall']:.2f} | {values['f1']:.2f} | {values['support']} |"
        )
    mismatches = [r for r in rows if r.get("human_verdict") != r.get("llm_verdict")]
    lines += ["", f"## 不一致样本（{len(mismatches)} 条）", ""]
    if not mismatches:
        lines.append("（无）")
    for r in mismatches:
        lines += [
            f"- **{r['id']}**（人工 `{r.get('human_verdict')}` / LLM `{r.get('llm_verdict')}`）{r.get('question', '')}",
            f"  - 人工理由：{r.get('human_reason', '')}",
            f"  - LLM 理由：{r.get('llm_reason', '')}",
            f"  - 候选回答：{str(r.get('candidate_answer', ''))[:260]}",
        ]
    lines += [
        "",
        "## 说明",
        "",
        "- `human_verdict` 为人工复核标签；种子校准集用于验证 judge 流程与标注口径，真实上线应定期从 `results.jsonl` 抽样本人工复核。",
        "- Cohen's kappa 越低，说明 LLM judge 与人工口径偏差越大；此时应优先修订 `JUDGE_SYSTEM`/要点定义，再重新跑校准，而不是只改提示词追求高分。",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with results_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"校准报告已写入 {out_path} ｜ 逐条结果 {results_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="data/eval/judge_calibration_cases.jsonl")
    parser.add_argument("--from-review-csv", default="")
    parser.add_argument("--out", default="data/eval/judge_calibration_report.md")
    parser.add_argument("--out-results", default="data/eval/judge_calibration_results.jsonl")
    parser.add_argument("--session-id", default="")
    parser.add_argument("--prepare-review", action="store_true")
    parser.add_argument("--results", default="data/eval/results.jsonl")
    parser.add_argument("--questions", default="data/eval/questions.jsonl")
    parser.add_argument("--review-out", default="data/eval/manual_review.csv")
    parser.add_argument("--sample", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.prepare_review:
        _prepare_review(
            Path(args.results), Path(args.questions), Path(args.review_out), args.sample, args.seed
        )
        return

    blank_skipped = 0
    if args.from_review_csv:
        items, blank_skipped = _load_review_csv(Path(args.from_review_csv))
        source_desc = f"人工复核 CSV `{args.from_review_csv}`（跳过未填标签 {blank_skipped} 条）"
        if not items:
            raise SystemExit("CSV 中没有已填写 human_verdict 的样本")
    else:
        items = _load_jsonl(Path(args.cases))
        source_desc = f"种子校准集 `{args.cases}`"

    llm = LLMClient(get_settings())
    session_id = args.session_id.strip() or ("judge-cal-" + time.strftime("%Y%m%d-%H%M%S"))
    tracer = get_tracer()
    rows: list[dict] = []
    for idx, item in enumerate(items, start=1):
        candidate = str(item.get("candidate_answer") or "")
        with tracer.trace(
            "judge_calibration.item",
            input={"id": item.get("id"), "question": item.get("question"), "candidate_answer": candidate},
            session_id=session_id,
            metadata={
                "eval_id": item.get("id"),
                "human_verdict": item.get("human_verdict"),
                "slice": item.get("slice") or item.get("category", ""),
            },
            tags=["eval", "judge-calibration", item.get("slice") or item.get("category", "unknown")],
        ) as trace:
            judged = judge_answer(llm, item, candidate)
            match = judged["verdict"] == item.get("human_verdict")
            trace.score("judge.agreement", 1.0 if match else 0.0)
            trace.score("judge.score", float(judged["score"]))
            trace.score("judge.verdict", judged["verdict"], data_type="CATEGORICAL")
            trace.set_output(
                {
                    "human_verdict": item.get("human_verdict"),
                    "llm_verdict": judged["verdict"],
                    "match": match,
                    "llm_reason": judged["reason"],
                }
            )
            row = {
                "id": item.get("id"),
                "trace_id": trace.trace_id,
                "source_question_id": item.get("source_question_id", ""),
                "question": item.get("question", ""),
                "gold_answer": item.get("gold_answer", ""),
                "candidate_answer": candidate,
                "human_verdict": item.get("human_verdict"),
                "human_reason": item.get("human_reason", ""),
                "llm_verdict": judged["verdict"],
                "llm_score": judged["score"],
                "llm_reason": judged["reason"],
                "attempts": judged.get("attempts", 1),
                "match": match,
                "slice": item.get("slice") or item.get("category", ""),
            }
            rows.append(row)
        print(
            f"[{idx:02d}/{len(items)}] {row['id']} human={row['human_verdict']} "
            f"llm={row['llm_verdict']} {'✓' if match else '✗'}"
        )

    _write_report(rows, Path(args.out), Path(args.out_results), source_desc, session_id)
    tracer.flush()


if __name__ == "__main__":
    main()
