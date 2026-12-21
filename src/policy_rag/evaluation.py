"""评测公共能力：LLM-as-judge + 人工/LLM 一致性校准指标。"""

from __future__ import annotations

import json
import time
from typing import Any

from policy_rag.llm import prompts
from policy_rag.observability import get_tracer

VALID_VERDICTS = ("correct", "partial", "wrong")
VALID_VERDICTS_SET = set(VALID_VERDICTS)


def judge_answer(llm, item: dict, answer: str) -> dict:
    """LLM-as-judge：判决必须是 correct/partial/wrong；非法输出重试，最多 3 次。"""
    user = (
        f"【问题】{item['question']}\n"
        f"【参考答案】{item.get('gold_answer', '')}\n"
        f"【要点】{json.dumps(item.get('key_points', []), ensure_ascii=False)}\n"
        f"【禁止内容】{json.dumps(item.get('must_not', []), ensure_ascii=False)}\n"
        f"【模型回答】{answer}"
    )
    last: dict[str, Any] = {"verdict": "wrong", "score": 0.0, "reason": "judge 未返回合法 verdict"}
    for attempt in range(1, 4):
        with get_tracer().span(
            "judge.llm",
            as_type="evaluator",
            input={"item_id": item.get("id", ""), "answer": answer[:1000]},
            metadata={"attempt": attempt},
        ) as span:
            data = llm.chat_json(prompts.JUDGE_SYSTEM, user)
            verdict = str(data.get("verdict", "")).strip().lower()
            last = {
                "verdict": verdict if verdict in VALID_VERDICTS_SET else "wrong",
                "raw_verdict": verdict,
                "score": float(data.get("score", 0) or 0),
                "reason": data.get("reason", ""),
                "attempts": attempt,
            }
            span.update(
                output={
                    "verdict": last["verdict"],
                    "raw_verdict": verdict,
                    "score": last["score"],
                    "reason": last["reason"],
                },
                level="DEFAULT" if verdict in VALID_VERDICTS_SET else "WARNING",
            )
            if verdict in VALID_VERDICTS_SET:
                return last
        time.sleep(0.8 * attempt)
    return last


def cohen_kappa(human: list[str], llm: list[str], labels: tuple[str, ...] = VALID_VERDICTS) -> float | None:
    """计算无序多分类 Cohen's kappa；样本为空或期望一致率=1 时返回 None。"""
    if not human or len(human) != len(llm):
        return None
    n = len(human)
    labels = tuple(labels)
    idx = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for h, j in zip(human, llm):
        if h in idx and j in idx:
            matrix[idx[h]][idx[j]] += 1
    observed = sum(matrix[i][i] for i in range(len(labels))) / n
    row_totals = [sum(row) for row in matrix]
    col_totals = [sum(matrix[r][c] for r in range(len(labels))) for c in range(len(labels))]
    expected = sum(row_totals[i] * col_totals[i] for i in range(len(labels))) / (n * n)
    if expected >= 1.0:
        return None
    return round((observed - expected) / (1.0 - expected), 4)


def confusion_matrix(human: list[str], llm: list[str], labels: tuple[str, ...] = VALID_VERDICTS) -> dict:
    labels = tuple(labels)
    idx = {label: i for i, label in enumerate(labels)}
    matrix = {h: {l: 0 for l in labels} for h in labels}
    for h, j in zip(human, llm):
        if h in idx and j in idx:
            matrix[h][j] += 1
    return matrix


def calibration_metrics(pairs: list[dict]) -> dict:
    """pairs: [{human_verdict, llm_verdict, ...}]；返回一致率、kappa、混淆矩阵与逐类 F1。"""
    human = [str(x.get("human_verdict") or "") for x in pairs]
    llm = [str(x.get("llm_verdict") or "") for x in pairs]
    valid = [(h, l) for h, l in zip(human, llm) if h in VALID_VERDICTS_SET and l in VALID_VERDICTS_SET]
    n = len(valid)
    if not n:
        return {
            "n": 0,
            "agreement": None,
            "kappa": None,
            "matrix": confusion_matrix([], []),
            "per_class": {},
        }
    h_valid = [h for h, _ in valid]
    l_valid = [l for _, l in valid]
    agreement = sum(1 for h, l in valid if h == l) / n
    matrix = confusion_matrix(h_valid, l_valid)
    per_class: dict[str, dict] = {}
    for label in VALID_VERDICTS:
        tp = sum(1 for h, l in valid if h == label and l == label)
        fp = sum(1 for h, l in valid if h != label and l == label)
        fn = sum(1 for h, l in valid if h == label and l != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for h in h_valid if h == label),
        }
    return {
        "n": n,
        "agreement": round(agreement, 4),
        "kappa": cohen_kappa(h_valid, l_valid),
        "matrix": matrix,
        "per_class": per_class,
    }
