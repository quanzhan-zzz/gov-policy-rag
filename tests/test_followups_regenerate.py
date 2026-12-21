"""P1：猜你想问（suggestions）+ 重答（/chat/regenerate 原地替换）+ 停止生成的服务端配套。"""

import json
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from policy_rag.api import main
from policy_rag.config import get_settings
from policy_rag.conversation import ConversationStore
from policy_rag.feedback import FeedbackStore
from policy_rag.suggestions import suggest_followups


# ---------------- 猜你想问 ----------------
def test_suggest_followups_by_topic_and_dedup():
    s = suggest_followups("公租房申请需要哪些材料？", "procedure")
    assert len(s) == 3
    assert all("公租房" in q for q in s)
    assert "公租房申请需要哪些材料？" not in s  # 不与原问题重复

    g = suggest_followups("个体工商户信息确认怎么办理？", "procedure")
    assert len(g) == 3 and all(("个体工商户" in q or "两证整合" in q) for q in g)
    assert "个体工商户信息确认怎么办理？" not in g

    d = suggest_followups("你好", "chitchat")
    assert len(d) == 3
    assert suggest_followups("上海灵活就业补贴是多少？", "out_of_scope") == []


# ---------------- ConversationStore：exclude_last / replace_last ----------------
def test_conversation_replace_last_and_exclude_last_memory():
    store = ConversationStore(None)
    cid = "conv-regen-mem"
    store.append(cid, "q1", "a1", {"answer": "a1"})
    store.append(cid, "q2", "a2", {"answer": "a2"})
    assert [t["question"] for t in store.get_history(cid)] == ["q1", "q2"]
    assert store.get_history(cid, exclude_last=True) == [{"question": "q1", "answer": "a1"}]

    ok = store.replace_last(cid, "q2", "a2-new", {"answer": "a2-new", "citations": [], "custom": 1})
    assert ok is True
    conv = store.get_conversation(cid)
    assert len(conv["messages"]) == 2
    assert conv["messages"][0]["answer"] == "a1"
    assert conv["messages"][1]["answer"] == "a2-new" and conv["messages"][1]["custom"] == 1
    assert conv["messages"][1]["question"] == "q2"
    assert store.get_history(cid)[-1]["answer"] == "a2-new"
    assert store.replace_last("nope", "q", "a", {}) is False


def test_conversation_replace_last_redis_roundtrip():
    s = get_settings()
    store = ConversationStore(s.redis_url, ttl_seconds=120)
    if store.backend != "redis":
        pytest.skip("Redis 不可用")
    cid = "test-regen-" + uuid.uuid4().hex[:8]
    try:
        store.append(cid, "q1", "a1", {"answer": "a1"})
        store.append(cid, "q2", "a2", {"answer": "a2"})
        assert store.get_history(cid, exclude_last=True) == [{"question": "q1", "answer": "a1"}]
        assert store.replace_last(cid, "q2", "a2-new", {"answer": "a2-new", "regenerated": True}) is True
        conv = store.get_conversation(cid)
        assert len(conv["messages"]) == 2
        assert conv["messages"][-1]["answer"] == "a2-new" and conv["messages"][-1]["regenerated"] is True
        assert store.get_history(cid)[-1]["answer"] == "a2-new"
        assert store.replace_last(cid, "q2", "a2-new2", {"answer": "a2-new2"}) is True
        assert store.get_conversation(cid)["messages"][-1]["answer"] == "a2-new2"
    finally:
        store.delete_conversation(cid)


def test_feedback_clear_turn():
    store = FeedbackStore(None)
    store.add("c1", 1, "down", "wrong_answer", "x", "qa")
    assert store.get_turn("c1", 1)["vote"] == "down"
    assert store.clear_turn("c1", 1) is True
    assert store.get_turn("c1", 1) is None
    assert store.clear_turn("c1", 1) is False


# ---------------- /chat/regenerate 接口级 ----------------
class FakeGraph:
    def __init__(self):
        self.calls = []
        self.counter = 0
        self.force_refuse = False
        self.force_intent = "procedure"

    def _state(self, initial, answer):
        return {
            "question": initial.get("question", ""),
            "answer": answer,
            "citations": [
                {
                    "index": 1,
                    "chunk_id": "公租房申请_详版#chunk_003",
                    "doc_id": "公租房申请_详版",
                    "title": "公租房申请_详版",
                    "section": "办理材料",
                    "snippet": "承诺书 身份证",
                }
            ],
            "reranked": [],
            "grounded": True,
            "confidence": 0.9,
            "intent": self.force_intent,
            "filters": {},
            "rewritten_queries": ["公租房申请需要哪些材料"],
            "refused": self.force_refuse,
        }

    def invoke(self, initial):
        self.calls.append(initial)
        return self._state(initial, "首次回答：承诺书、身份证 [1]")

    def stream(self, initial, stream_mode=None):
        self.calls.append(initial)
        self.counter += 1
        ans = f"重答后的答案 v{self.counter} [1]"
        yield ("updates", {"retrieve": {"rewritten_queries": ["q"], "candidates": []}})
        yield ("custom", {"type": "token", "delta": ans})
        yield ("updates", {"finalize": self._state(initial, ans)})


class FakeApplyService:
    def route(self, cid, msg):
        return "qa"


@pytest.fixture
def env(monkeypatch):
    graph = FakeGraph()

    class FakePipeline:
        pass

    p = FakePipeline()
    p.graph = graph
    monkeypatch.setattr(main, "_pipeline", p)
    monkeypatch.setattr(main, "_apply_service", FakeApplyService())
    monkeypatch.setattr(main, "_conversations", ConversationStore(None))
    monkeypatch.setattr(main, "_feedback", FeedbackStore(None))
    return TestClient(main.app), graph


def _sse_events(text: str) -> list[dict]:
    return [json.loads(line[5:].strip()) for line in text.splitlines() if line.startswith("data:")]


def test_chat_returns_suggestions_and_refused_has_none(env):
    client, graph = env
    d = client.post("/chat", json={"question": "公租房申请需要哪些材料？"}).json()
    assert isinstance(d.get("suggestions"), list) and len(d["suggestions"]) == 3
    assert "公租房申请需要哪些材料？" not in d["suggestions"]

    graph.force_refuse = True
    refused = client.post("/chat", json={"question": "公租房申请需要哪些材料？"}).json()
    assert refused["refused"] is True and refused["suggestions"] == []

    graph.force_refuse = False
    graph.force_intent = "out_of_scope"
    oos = client.post("/chat", json={"question": "今天天气怎么样"}).json()
    assert oos["suggestions"] == []


def test_regenerate_replaces_last_turn_and_clears_feedback(env):
    client, graph = env
    cid = client.post("/chat", json={"question": "公租房申请需要哪些材料？"}).json()["conversation_id"]
    client.post("/chat", json={"question": "公租房申请的受理条件是什么？", "conversation_id": cid})
    # 给最后一轮点踩
    assert client.post(
        "/feedback",
        json={"conversation_id": cid, "turn_index": 1, "vote": "down", "reason": "wrong_answer"},
    ).status_code == 200

    r = client.post("/chat/regenerate", json={"conversation_id": cid})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(r.text)
    kinds = [e["type"] for e in events]
    assert "step" in kinds and "token" in kinds and kinds[-1] == "done"
    done = events[-1]
    assert done["regenerated"] is True and done["turn_index"] == 1
    assert done["answer"].startswith("重答后的答案")
    assert isinstance(done.get("suggestions"), list)

    # 重答时上下文排除被重答的那一轮（history 只有第 1 轮）
    last_call = graph.calls[-1]
    assert [h["question"] for h in last_call["history"]] == ["公租房申请需要哪些材料？"]

    # 会话仍是 2 轮（不新增），最后一轮回答被原地替换，旧反馈被清除
    conv = client.get(f"/conversations/{cid}").json()
    assert len(conv["messages"]) == 2
    assert conv["messages"][0]["answer"].startswith("首次回答")
    assert conv["messages"][1]["question"] == "公租房申请的受理条件是什么？"
    assert conv["messages"][1]["answer"] == done["answer"]
    assert conv["messages"][1].get("feedback") is None
    assert client.get("/feedback/stats").json()["total"] == 0


def test_regenerate_rejects_non_last_apply_and_missing(env):
    client, _ = env
    cid = client.post("/chat", json={"question": "公租房申请需要哪些材料？"}).json()["conversation_id"]
    client.post("/chat", json={"question": "公租房申请的受理条件是什么？", "conversation_id": cid})
    r = client.post("/chat/regenerate", json={"conversation_id": cid, "turn_index": 0})
    assert r.status_code == 400 and "最后一轮" in r.json()["detail"]

    # 办事轮次不可重答
    main._conversations.append(cid, "我想申请公租房", "好的，我来帮您办理", {"mode": "apply", "answer": "好的，我来帮您办理"})
    r2 = client.post("/chat/regenerate", json={"conversation_id": cid})
    assert r2.status_code == 400 and "办事任务" in r2.json()["detail"]

    assert client.post("/chat/regenerate", json={"conversation_id": "nope"}).status_code == 404
