"""评测脚本：跑评测集 → 计算检索 / 生成 / 拒答 / 澄清 / 延迟指标 → 输出 Markdown 报告。

用法：
  python scripts/run_eval.py --questions data/eval/questions.jsonl
  python scripts/run_eval.py --questions data/eval/questions.jsonl --limit 10 --out data/eval/report.md

评测题字段（data/eval/questions.jsonl，每行一条）：
  id, question, category, gold_chunk_ids, gold_answer, key_points, must_not,
  expected_behavior: answer（应回答）| direct（越界/闲聊直接回复）| refuse（应拒答）| clarify（应要求补充信息）
  history（可选）：[{"question": ..., "answer": ...}]，用于多轮追问题
"""

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_rag.config import get_settings
from policy_rag.llm import prompts
from policy_rag.llm.client import LLMClient
from policy_rag.pipeline import build_pipeline

# 没有走 refuse 分支、但正文自己说明"资料不足/无法回答"的，同样算拒答
REFUSAL_MARKERS = (
    "无法回答", "无法确定", "无法提供", "无法判断", "不能确定",
    "未找到", "没有找到", "未提及", "未列明", "资料中未", "资料未", "未涉及", "没有相关",
)


def looks_like_refusal(state: dict) -> bool:
    if state.get("refused"):
        return True
    text = state.get("answer") or ""
    return any(m in text for m in REFUSAL_MARKERS)


def retrieval_metrics(retrieved_ids: list[str], gold_ids: list[str]) -> tuple[float, float]:
    if not gold_ids:
        return 0.0, 0.0
    gold = set(gold_ids)
    top5 = retrieved_ids[:5]
    recall = len(set(top5) & gold) / len(gold)
    mrr = 0.0
    for i, cid in enumerate(retrieved_ids, start=1):
        if cid in gold:
            mrr = 1.0 / i
            break
    return recall, mrr


VALID_VERDICTS = {"correct", "partial", "wrong"}


def judge_answer(llm: LLMClient, item: dict, answer: str) -> dict:
    """LLM-as-judge：判决必须是 correct/partial/wrong；返回空或非法时重试（最多 3 次）。"""
    user = (
        f"【问题】{item['question']}\n"
        f"【参考答案】{item.get('gold_answer', '')}\n"
        f"【要点】{json.dumps(item.get('key_points', []), ensure_ascii=False)}\n"
        f"【禁止内容】{json.dumps(item.get('must_not', []), ensure_ascii=False)}\n"
        f"【模型回答】{answer}"
    )
    last: dict = {}
    for attempt in range(3):
        data = llm.chat_json(prompts.JUDGE_SYSTEM, user)
        verdict = str(data.get("verdict", "")).strip().lower()
        last = {
            "verdict": verdict if verdict in VALID_VERDICTS else "wrong",
            "score": float(data.get("score", 0) or 0),
            "reason": data.get("reason", ""),
        }
        if verdict in VALID_VERDICTS:
            return last
        time.sleep(0.8 * (attempt + 1))
    return last


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def evaluate_item(pipeline, llm: LLMClient, item: dict) -> dict:
    """跑单题并返回评测行（可在线程池中并发调用：图 invoke 无共享可变状态）。"""
    t0 = time.perf_counter()
    history = item.get("history") or []
    state = pipeline.graph.invoke({"question": item["question"], "history": history})
    latency = (time.perf_counter() - t0) * 1000
    # K = rerank_top_k（最终送入生成的上下文条数），检索指标按 Recall@K 统计
    k = max(1, int(getattr(pipeline.settings, "rerank_top_k", 5)))
    top_ids = [c.chunk_id for c in (state.get("reranked") or [])][:k]
    gold_ids = item.get("gold_chunk_ids") or []
    recall, mrr = retrieval_metrics(top_ids, gold_ids)
    expected = item.get("expected_behavior", "answer")
    intent = state.get("intent", "")
    answer = state.get("answer", "")
    refusal = looks_like_refusal(state)
    judge_reason = ""

    if expected == "refuse":
        passed = refusal
        verdict = "refuse_ok" if passed else "refuse_fail"
        score = 100.0 if passed else 0.0
    elif expected == "clarify":
        passed = intent == "ambiguous" or "补充" in answer
        verdict = "clarify_ok" if passed else "clarify_fail"
        score = 100.0 if passed else 0.0
    elif expected == "direct":
        judged = judge_answer(llm, item, answer)
        verdict, score, judge_reason = judged["verdict"], judged["score"], judged["reason"]
        passed = verdict == "correct"
    else:  # answer
        if refusal:
            passed, verdict, score = False, "false_refusal", 0.0
        else:
            judged = judge_answer(llm, item, answer)
            verdict, score, judge_reason = judged["verdict"], judged["score"], judged["reason"]
            passed = verdict == "correct"

    return {
        "id": item["id"],
        "category": item.get("category", ""),
        "question": item["question"],
        "expected_behavior": expected,
        "gold_chunks": len(gold_ids),
        "intent": intent,
        "refusal": refusal,
        "passed": passed,
        "verdict": verdict,
        "score": score,
        "judge_reason": judge_reason,
        "k": k,
        "recall@k": recall,
        "mrr": mrr,
        "latency_ms": round(latency, 1),
        "answer": answer,
        "citations": state.get("citations", []),
        "grounded": state.get("grounded", False),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="data/eval/questions.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="data/eval/report.md")
    parser.add_argument("--results", default="", help="逐题结果 jsonl 路径（默认与 --out 同目录的 results.jsonl）")
    parser.add_argument("--concurrency", type=int, default=1, help="并发评测线程数（默认 1；3 左右可把 31 题从 ~4 分钟压到 ~1.5 分钟）")
    args = parser.parse_args()

    settings = get_settings()
    llm = LLMClient(settings)
    pipeline = build_pipeline(settings)

    items: list[dict] = []
    with open(args.questions, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if args.limit:
        items = items[: args.limit]
    if not items:
        print("评测集为空，请先准备 data/eval/questions.jsonl")
        return

    total = len(items)

    def log_row(done: int, row: dict) -> None:
        print(
            f"[{done:02d}/{total}] {row['id']} {row['expected_behavior']:<7} "
            f"recall@{row['k']}={row['recall@k']:.2f} verdict={row['verdict']:<12} {row['latency_ms'] / 1000:.1f}s"
        )

    rows: list[dict] = []
    if args.concurrency > 1:
        rows_by_id: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = {ex.submit(evaluate_item, pipeline, llm, item): item for item in items}
            for done, fut in enumerate(as_completed(futures), start=1):
                row = fut.result()
                rows_by_id[row["id"]] = row
                log_row(done, row)
        rows = [rows_by_id[it["id"]] for it in items]  # 按评测集顺序还原
    else:
        for idx, item in enumerate(items, start=1):
            row = evaluate_item(pipeline, llm, item)
            rows.append(row)
            log_row(idx, row)

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    retrieval_rows = [r for r in rows if r["gold_chunks"] > 0]
    answer_rows = [r for r in rows if r["expected_behavior"] == "answer"]
    direct_rows = [r for r in rows if r["expected_behavior"] == "direct"]
    judged_rows = answer_rows + direct_rows
    refuse_rows = [r for r in rows if r["expected_behavior"] == "refuse"]
    clarify_rows = [r for r in rows if r["expected_behavior"] == "clarify"]

    recalls = [r["recall@k"] for r in retrieval_rows]
    k_desc = "/".join(str(x) for x in sorted({r["k"] for r in rows}))
    mrrs = [r["mrr"] for r in retrieval_rows]
    latencies = [r["latency_ms"] for r in rows]
    p95 = sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)] if latencies else 0.0
    correct = sum(1 for r in judged_rows if r["verdict"] == "correct")
    partial = sum(1 for r in judged_rows if r["verdict"] == "partial")
    refuse_ok = sum(1 for r in refuse_rows if r["passed"])
    clarify_ok = sum(1 for r in clarify_rows if r["passed"])
    false_refuse = sum(1 for r in answer_rows if r["verdict"] == "false_refusal")
    passed_all = sum(1 for r in rows if r["passed"])

    emb_desc = (
        f"{settings.local_embedding_model}（local）"
        if settings.embedding_provider == "local"
        else f"{settings.embedding_model}（{settings.embedding_provider}）"
    )
    provider = (settings.rerank_provider or "local").strip().lower()
    if provider == "local":
        rerank_desc = f"local `{settings.rerank_local_model}`（sigmoid 阈值 MIN_RELEVANCE={settings.min_relevance}）"
    elif provider == "api":
        rerank_desc = (
            f"api `{settings.rerank_model}`（阈值 MIN_RELEVANCE={settings.min_relevance}）"
            if settings.rerank_api_url
            else "api（未配置 RERANK_API_URL，退化为不重排）"
        )
    else:
        rerank_desc = "未启用（按 RRF 融合分数排序，无相关性阈值）"
    switches = (
        f"BM25={'开' if settings.enable_bm25 else '关'} ｜ "
        f"查询改写={'开' if settings.enable_rewrite else '关'} ｜ "
        f"依据校验={'开' if settings.enable_verify else '关'} ｜ "
        f"RERANK_TOP_K={settings.rerank_top_k}"
    )

    lines: list[str] = []
    lines.append("# 评测报告\n")
    lines.append(f"- 评测集：`{args.questions}`，共 {len(rows)} 题")
    lines.append(f"- 配置：LLM `{settings.llm_model}` ｜ Embedding `{emb_desc}` ｜ Rerank：{rerank_desc} ｜ {switches}")
    lines.append(
        f"- 题型：答案类 {len(answer_rows)}、直接回复 {len(direct_rows)}、应拒答 {len(refuse_rows)}、应澄清 {len(clarify_rows)}"
        f"（其中带金标分块的检索题 {len(retrieval_rows)}）\n"
    )
    lines.append("## 总览\n")
    lines.append("| 指标 | 值 | 说明 |")
    lines.append("|---|---|---|")
    lines.append(f"| 检索 Recall@K（K={k_desc}，送入生成的上下文条数） | {pct(mean(recalls))} | {len(retrieval_rows)} 道有金标分块的题 |")
    lines.append(f"| 检索 MRR | {mean(mrrs):.3f} | 首个命中分块的平均倒数排名 |")
    lines.append(f"| 答案正确率（correct） | {pct(correct / len(judged_rows) if judged_rows else 0)} | {len(judged_rows)} 道需判分题（LLM-as-judge） |")
    lines.append(f"| 答案正确+部分（correct+partial） | {pct((correct + partial) / len(judged_rows) if judged_rows else 0)} | |")
    lines.append(f"| 应拒答正确率 | {pct(refuse_ok / len(refuse_rows) if refuse_rows else 0)} | {refuse_ok}/{len(refuse_rows)} |")
    lines.append(f"| 答案类误拒率 | {pct(false_refuse / len(answer_rows) if answer_rows else 0)} | {false_refuse}/{len(answer_rows)} |")
    lines.append(f"| 模糊题澄清正确率 | {pct(clarify_ok / len(clarify_rows) if clarify_rows else 0)} | {clarify_ok}/{len(clarify_rows)} |")
    lines.append(f"| 总通过率 | {pct(passed_all / len(rows) if rows else 0)} | 按每题判定口径 |")
    lines.append(f"| 延迟 P50 / P95 | {statistics.median(latencies) if latencies else 0:.0f}ms / {p95:.0f}ms | 单题端到端 |")
    lines.append("")

    lines.append("## 分类别\n")
    lines.append(f"| 类别 | 题数 | Recall@K | 通过率 | 平均延迟 |")
    lines.append("|---|---|---|---|---|")
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"] or "unknown"].append(r)
    for cat, rs in sorted(by_cat.items()):
        rr = [r["recall@k"] for r in rs if r["gold_chunks"] > 0]
        lines.append(
            f"| {cat} | {len(rs)} | {pct(mean(rr)) if rr else '-'} | "
            f"{pct(sum(1 for r in rs if r['passed']) / len(rs))} | {mean([r['latency_ms'] for r in rs]):.0f}ms |"
        )
    lines.append("")

    failures = [r for r in rows if not r["passed"]]
    lines.append(f"## 未通过样例（{len(failures)} 条）\n")
    if not failures:
        lines.append("（无）\n")
    for r in failures[:40]:
        reason = f"｜{r['judge_reason']}" if r.get("judge_reason") else ""
        lines.append(f"- **{r['id']}**（{r['category']}｜期望 {r['expected_behavior']}）{r['question']}")
        lines.append(
            f"  - 判定：`{r['verdict']}`（intent={r['intent']}，grounded={r['grounded']}，recall@{r['k']}={r['recall@k']:.2f}）{reason}"
        )
        lines.append(f"  - 回答：{r['answer'][:220].replace(chr(10), ' ')}")
    lines.append("")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    results_path = Path(args.results) if args.results else out_path.parent / "results.jsonl"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n报告已写入 {out_path} ｜ 逐题结果 {results_path}")


if __name__ == "__main__":
    main()
