import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from policy_rag.api import main
from policy_rag.bad_cases import BadCaseService, MemoryDecisionStore
from policy_rag.conversation import ConversationStore
from policy_rag.feedback import FeedbackStore


def _service(tmp_path):
    conversations = ConversationStore(None)
    feedback = FeedbackStore(None)
    conversations.append(
        "conv-fb",
        "公租房申请需要哪些材料？",
        "只需要身份证",
        {"refused": False, "grounded": True, "trace_id": "trace-fb"},
    )
    conversations.append(
        "conv-ref",
        "上海人才购房补贴标准是多少？",
        "根据资料无法回答",
        {"refused": True, "grounded": False, "trace_id": "trace-ref", "intent": "out_of_scope"},
    )
    feedback.add("conv-fb", 0, "down", "wrong_answer", "漏了承诺书", "qa")
    return BadCaseService(
        SimpleNamespace(eval_dir=tmp_path),
        feedback,
        conversations,
        decisions=MemoryDecisionStore(),
        promoted_path=tmp_path / "promoted_questions.jsonl",
    )


def test_list_bad_cases_aggregates_feedback_refusal_and_deduplicates(tmp_path):
    svc = _service(tmp_path)
    out = svc.list_cases()
    assert out["total"] == 2 and out["pending"] == 2
    by_source = {c["source"]: c for c in out["cases"]}
    assert set(by_source) == {"feedback", "refusal"}
    fb = by_source["feedback"]
    assert fb["question"] == "公租房申请需要哪些材料？"
    assert fb["answer"] == "只需要身份证"
    assert fb["reason"] == "wrong_answer" and fb["comment"] == "漏了承诺书"
    assert fb["trace_id"] == "trace-fb"
    assert fb["status"] == "pending"
    assert by_source["refusal"]["trace_id"] == "trace-ref"


def test_list_bad_cases_includes_ungrounded_and_judge_mismatch(tmp_path):
    conversations = ConversationStore(None)
    feedback = FeedbackStore(None)
    conversations.append(
        "conv-ungrounded",
        "公租房申请条件是什么？",
        "可能符合条件。",
        {"refused": False, "grounded": False, "trace_id": "trace-ungrounded"},
    )
    (tmp_path / "judge_calibration_results.jsonl").write_text(
        json.dumps(
            {
                "id": "cal-001",
                "question": "个体工商户信息确认需要收费吗？",
                "candidate_answer": "需要收费。",
                "human_verdict": "wrong",
                "llm_verdict": "correct",
                "llm_reason": "judge 误判",
                "trace_id": "trace-judge",
                "slice": "calibration",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    svc = BadCaseService(
        SimpleNamespace(eval_dir=tmp_path),
        feedback,
        conversations,
        decisions=MemoryDecisionStore(),
        promoted_path=tmp_path / "promoted_questions.jsonl",
    )

    by_source = {case["source"]: case for case in svc.list_cases()["cases"]}

    assert set(by_source) == {"ungrounded", "judge_mismatch"}
    assert by_source["ungrounded"]["reason"] == "grounded=false"
    assert by_source["judge_mismatch"]["case_id"].startswith("bc-judge-")
    assert by_source["judge_mismatch"]["trace_id"] == "trace-judge"


def test_promote_bad_case_writes_eval_question_idempotently(tmp_path):
    svc = _service(tmp_path)
    case = next(c for c in svc.list_cases()["cases"] if c["source"] == "feedback")
    out = svc.promote(
        case["case_id"],
        {
            "gold_answer": "需要承诺书和身份证。",
            "key_points": ["承诺书", "身份证"],
            "expected_behavior": "answer",
            "category": "materials",
            "difficulty": "easy",
            "must_not": ["只需身份证"],
            "note": "人工复核：原回答漏承诺书",
        },
    )
    assert out["reused"] is False and out["case"]["status"] == "promoted"
    question = out["question"]
    assert question["id"].startswith("bc-") and question["category"] == "materials"
    assert question["metadata"]["bad_case_id"] == case["case_id"]
    assert question["metadata"]["trace_id"] == "trace-fb"
    path = tmp_path / "promoted_questions.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["gold_answer"] == "需要承诺书和身份证。"
    again = svc.promote(case["case_id"], {"gold_answer": "x", "key_points": ["x"]})
    assert again["reused"] is True
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
    assert svc.list_cases(status="promoted")["total"] == 1
    promoted_case = svc.get_case(case["case_id"])
    assert promoted_case["must_not"] == ["只需身份证"]
    assert promoted_case["category"] == "materials"


def test_ignore_reopen_and_validation(tmp_path):
    svc = _service(tmp_path)
    case = next(c for c in svc.list_cases()["cases"] if c["source"] == "refusal")
    ignored = svc.ignore(case["case_id"], "不属于知识库范围")
    assert ignored["case"]["status"] == "ignored"
    assert svc.list_cases(status="ignored")["total"] == 1
    with pytest.raises(ValueError, match="重新打开"):
        svc.promote(case["case_id"], {"gold_answer": "x", "key_points": ["x"]})
    reopened = svc.reopen(case["case_id"])
    assert reopened["case"]["status"] == "pending"
    with pytest.raises(ValueError, match="gold_answer"):
        svc.promote(case["case_id"], {"gold_answer": ""})
    with pytest.raises(ValueError, match="key_point"):
        svc.promote(case["case_id"], {"gold_answer": "x", "key_points": []})
    with pytest.raises(ValueError, match="expected_behavior"):
        svc.promote(case["case_id"], {"gold_answer": "x", "key_points": ["x"], "expected_behavior": "bad"})
    assert svc.get_case("bc-missing") is None


@pytest.fixture
def client(tmp_path, monkeypatch):
    svc = _service(tmp_path)
    monkeypatch.setattr(main, "_bad_case_service", svc)
    return TestClient(main.app), svc


def test_bad_case_api_promote_ignore_reopen(client):
    http, _svc = client
    listing = http.get("/bad-cases").json()
    assert listing["total"] == 2 and listing["pending"] == 2
    case = next(c for c in listing["cases"] if c["source"] == "feedback")
    promoted = http.post(
        f"/bad-cases/{case['case_id']}/promote",
        json={
            "gold_answer": "承诺书和身份证。",
            "key_points": ["承诺书", "身份证"],
            "category": "materials",
            "note": "API 回流",
        },
    )
    assert promoted.status_code == 200
    assert promoted.json()["case"]["status"] == "promoted"
    repeated = http.post(
        f"/bad-cases/{case['case_id']}/promote", json={"gold_answer": "x", "key_points": ["x"]}
    )
    assert repeated.status_code == 200 and repeated.json()["reused"] is True
    other = next(c for c in listing["cases"] if c["source"] == "refusal")
    ignored = http.post(
        f"/bad-cases/{other['case_id']}/ignore",
        json={"note": "不属于知识库范围"},
    )
    assert ignored.status_code == 200
    assert ignored.json()["case"]["status"] == "ignored"

    reopened = http.post(f"/bad-cases/{other['case_id']}/reopen")
    assert reopened.status_code == 200
    assert reopened.json()["case"]["status"] == "pending"

    missing = http.post(
        "/bad-cases/bc-missing/promote",
        json={"gold_answer": "x", "key_points": ["x"]},
    )
    assert missing.status_code == 404

    bad = http.post(
        f"/bad-cases/{other['case_id']}/promote",
        json={"gold_answer": "", "key_points": ["x"]},
    )
    assert bad.status_code == 400


def test_load_eval_items_merges_promoted_without_changing_base(tmp_path):
    from scripts.run_eval import load_eval_items

    base = tmp_path / "questions.jsonl"
    promoted = tmp_path / "promoted_questions.jsonl"
    base.write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "question": "基础题 1"}),
                json.dumps({"id": "q2", "question": "基础题 2", "gold_answer": "旧答案"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    promoted.write_text(
        "\n".join(
            [
                json.dumps({"id": "q2", "question": "基础题 2", "gold_answer": "新答案"}),
                json.dumps({"id": "bc-new", "question": "回流题", "gold_answer": "标准答案"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    items = load_eval_items(base, include_promoted=True, promoted_path=promoted)

    assert [item["id"] for item in items] == ["q1", "q2", "bc-new"]
    assert items[1]["gold_answer"] == "新答案"
    assert "bc-new" not in base.read_text(encoding="utf-8")
