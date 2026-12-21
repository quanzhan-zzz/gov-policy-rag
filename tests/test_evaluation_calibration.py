import json
from pathlib import Path

from policy_rag.evaluation import (
    VALID_VERDICTS,
    calibration_metrics,
    cohen_kappa,
    judge_answer,
)


def test_questions_dataset_50_items_and_valid_structure():
    rows = [
        json.loads(line)
        for line in Path("data/eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 50
    assert len({r["id"] for r in rows}) == 50
    assert {f"q{i:03d}" for i in range(1, 51)} == {r["id"] for r in rows}
    allowed = {"answer", "direct", "refuse", "clarify"}
    for r in rows:
        assert r["question"] and r["category"] and r["difficulty"]
        assert r["expected_behavior"] in allowed
        assert isinstance(r["key_points"], list) and isinstance(r["must_not"], list)
        if r["gold_chunk_ids"]:
            assert "#chunk_" in r["gold_chunk_ids"][0]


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
