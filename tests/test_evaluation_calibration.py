import csv
import json
from pathlib import Path

from policy_rag.evaluation import (
    VALID_VERDICTS,
    calibration_metrics,
    cohen_kappa,
    judge_answer,
)


def test_questions_dataset_120_items_and_valid_structure():
    rows = [
        json.loads(line)
        for line in Path("data/eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 120
    assert len({r["id"] for r in rows}) == 120
    assert len({r["question"] for r in rows}) == 120
    assert {f"q{i:03d}" for i in range(1, 121)} == {r["id"] for r in rows}
    allowed = {"answer", "direct", "refuse", "clarify"}
    for r in rows:
        assert r["question"] and r["category"] and r["difficulty"]
        assert r["expected_behavior"] in allowed
        assert isinstance(r["key_points"], list) and isinstance(r["must_not"], list)
        assert isinstance(r["gold_doc_ids"], list) and isinstance(r["gold_chunk_ids"], list)
        if r["gold_chunk_ids"]:
            assert "#chunk_" in r["gold_chunk_ids"][0]
            for chunk_id in r["gold_chunk_ids"]:
                assert chunk_id.split("#", 1)[0] in r["gold_doc_ids"]
        if r.get("history"):
            assert all(h.get("question") and h.get("answer") for h in r["history"])


def test_calibration_seed_cases_have_all_labels():
    rows = [
        json.loads(line)
        for line in Path("data/eval/judge_calibration_cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 15
    assert {r["human_verdict"] for r in rows} == set(VALID_VERDICTS)


def test_cohen_kappa_and_confusion_matrix_metrics():
    human = ["correct", "correct", "partial", "wrong"]
    llm = ["correct", "partial", "partial", "wrong"]
    assert cohen_kappa(human, human) == 1.0
    assert cohen_kappa(human, llm) is not None
    rows = [
        {"human_verdict": h, "llm_verdict": l}
        for h, l in zip(human, llm)
    ]
    metrics = calibration_metrics(rows)
    assert metrics["n"] == 4
    assert metrics["agreement"] == 0.75
    assert metrics["matrix"]["correct"]["partial"] == 1
    assert metrics["per_class"]["partial"]["support"] == 1


def test_judge_answer_retries_invalid_verdict(monkeypatch):
    class RetryLLM:
        def __init__(self):
            self.n = 0

        def chat_json(self, system, user):
            self.n += 1
            if self.n == 1:
                return {"verdict": "maybe", "score": 0, "reason": "invalid"}
            return {"verdict": "correct", "score": 95, "reason": "matches key points"}

    monkeypatch.setattr("policy_rag.evaluation.time.sleep", lambda _: None)
    result = judge_answer(
        RetryLLM(),
        {"id": "q1", "question": "q", "gold_answer": "a", "key_points": ["a"], "must_not": []},
        "a",
    )
    assert result["verdict"] == "correct"
    assert result["attempts"] == 2 and result["score"] == 95


def test_prepare_review_csv_includes_behavior_and_difficulty(tmp_path):
    from scripts.run_judge_calibration import _prepare_review

    questions = tmp_path / "questions.jsonl"
    results = tmp_path / "results.jsonl"
    review = tmp_path / "manual_review.csv"
    questions.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "question": "问题 1",
                        "gold_answer": "答案 1",
                        "key_points": ["要点 1"],
                        "must_not": [],
                        "category": "fact_single",
                        "expected_behavior": "answer",
                        "difficulty": "easy",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "question": "问题 2",
                        "gold_answer": "答案 2",
                        "key_points": ["要点 2"],
                        "must_not": [],
                        "category": "procedure",
                        "expected_behavior": "answer",
                        "difficulty": "hard",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    results.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "category": "fact_single",
                        "question": "问题 1",
                        "answer": "候选 1",
                        "verdict": "correct",
                        "judge_reason": "ok",
                        "trace_id": "t1",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "category": "procedure",
                        "question": "问题 2",
                        "answer": "候选 2",
                        "verdict": "partial",
                        "judge_reason": "缺一点",
                        "trace_id": "t2",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _prepare_review(results, questions, review, sample=2, seed=42)

    with review.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert {r["id"] for r in rows} == {"q1", "q2"}
    assert {r["expected_behavior"] for r in rows} == {"answer"}
    assert {r["difficulty"] for r in rows} == {"easy", "hard"}
    assert all(not r["human_verdict"] for r in rows)
