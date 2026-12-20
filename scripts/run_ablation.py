"""消融实验：依次用不同环境变量组合跑全量评测（scripts/run_eval.py），汇总成 summary.md。

用法：
  python scripts/run_ablation.py                 # 跑全部 5 组配置
  python scripts/run_ablation.py --only rerank   # 只重跑某一组（其余组复用已有 jsonl）
  python scripts/run_ablation.py --concurrency 3 # 每组评测并发 3

产物（data/eval/ablation/）：
  <config>.md / <config>.jsonl  每组报告与逐题结果
  summary.md                    汇总表（Recall@5 / 答案正确率 / 总通过率 / P50 / P95）
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "scripts" / "run_eval.py"

# (名称, 描述, 环境变量覆盖)
CONFIGS = [
    ("baseline", "基线：向量 + BM25(RRF) + 改写 + 校验，无 rerank（K=5）", {"RERANK_PROVIDER": "none", "RERANK_TOP_K": "5"}),
    ("vector_only", "纯向量检索（无 BM25，无 rerank，K=5）", {"RERANK_PROVIDER": "none", "ENABLE_BM25": "false", "RERANK_TOP_K": "5"}),
    ("rerank_k5", "+ 本地 rerank bge-reranker-base（K=5）", {"RERANK_PROVIDER": "local", "RERANK_TOP_K": "5"}),
    ("rerank_k8", "+ 本地 rerank，上下文条数 5 → 8（K=8）", {"RERANK_PROVIDER": "local", "RERANK_TOP_K": "8"}),
    ("no_rewrite", "- 查询改写（在 rerank K=8 基础上）", {"RERANK_PROVIDER": "local", "RERANK_TOP_K": "8", "ENABLE_REWRITE": "false"}),
    ("no_verify", "- 依据校验（在 rerank K=8 基础上）", {"RERANK_PROVIDER": "local", "RERANK_TOP_K": "8", "ENABLE_VERIFY": "false"}),
]


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def summarize(results_path: Path) -> dict:
    rows = [json.loads(l) for l in results_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    retrieval = [r for r in rows if r["gold_chunks"] > 0]
    judged = [r for r in rows if r["expected_behavior"] in ("answer", "direct")]
    lat = sorted(r["latency_ms"] for r in rows)
    p95 = lat[max(0, int(len(lat) * 0.95) - 1)] if lat else 0.0
    p50 = statistics.median(lat) if lat else 0.0
    return {
        "n": len(rows),
        "k": "/".join(str(x) for x in sorted({r["k"] for r in rows})),
        "recall": _mean([r["recall@k"] for r in retrieval]),
        "mrr": _mean([r["mrr"] for r in retrieval]),
        "correct": (sum(1 for r in judged if r["verdict"] == "correct") / len(judged)) if judged else 0.0,
        "pass": (sum(1 for r in rows if r["passed"]) / len(rows)) if rows else 0.0,
        "p50": p50 / 1000.0,
        "p95": p95 / 1000.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(ROOT / "data/eval/questions.jsonl"))
    parser.add_argument("--out-dir", default=str(ROOT / "data/eval/ablation"))
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--only", default="", help="逗号分隔，只重跑指定配置名（其余复用已有结果）")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    metrics: dict[str, dict] = {}

    for name, desc, env_over in CONFIGS:
        report = out_dir / f"{name}.md"
        results_jsonl = out_dir / f"{name}.jsonl"
        if only and name not in only:
            if results_jsonl.exists():
                metrics[name] = summarize(results_jsonl)
                print(f"[skip] {name} 复用已有结果：{results_jsonl.name}")
            continue

        env = os.environ.copy()
        env.update(env_over)
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [
            sys.executable, "-u", str(EVAL),
            "--questions", args.questions,
            "--out", str(report),
            "--results", str(results_jsonl),
            "--concurrency", str(args.concurrency),
        ]
        print(f"\n===== [{name}] {desc} | env={env_over}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if proc.returncode != 0 or not results_jsonl.exists():
            print(f"  !! {name} 失败（exit {proc.returncode}）")
            continue
        m = summarize(results_jsonl)
        metrics[name] = m
        print(
            f"  [{name}] {time.time() - t0:.0f}s → Recall@K(K={m['k']})={m['recall'] * 100:.1f}% "
            f"正确率={m['correct'] * 100:.1f}% 通过率={m['pass'] * 100:.1f}% P95={m['p95']:.1f}s",
            flush=True,
        )

    lines = [
        "# 消融实验（31 题）\n",
        "> Recall@K：K = 送入生成的上下文分块数（= RERANK_TOP_K）；每行 K 见括号。\n",
        "| 配置 | K | Recall@K | MRR | 答案正确率 | 总通过率 | P50 | P95 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, desc, _ in CONFIGS:
        if name not in metrics:
            lines.append(f"| {desc} | - | - | - | - | - | - | - |")
            continue
        m = metrics[name]
        lines.append(
            f"| {desc} | {m['k']} | {m['recall'] * 100:.1f}% | {m['mrr']:.3f} | {m['correct'] * 100:.1f}% | {m['pass'] * 100:.1f}% | {m['p50']:.1f}s | {m['p95']:.1f}s |"
        )
    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\n汇总已写入 {summary_path}")


if __name__ == "__main__":
    main()
