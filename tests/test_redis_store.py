import uuid

import pytest

from policy_rag.config import get_settings
from policy_rag.conversation import ConversationStore
from policy_rag.job_store import JobStore


def _redis_alive() -> bool:
    try:
        import redis

        c = redis.Redis.from_url(get_settings().redis_url, socket_connect_timeout=0.5, socket_timeout=1.0)
        return bool(c.ping())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _redis_alive(), reason="Redis 未启动：docker compose up -d redis")


def test_conversation_store_redis_shared_across_instances():
    url = get_settings().redis_url
    store = ConversationStore(url)
    assert store.backend == "redis"
    cid = store.new_id()
    store.append(cid, "如何申请公租房", "……")
    store.append(cid, "那需要什么材料？", "……")
    # 新实例（模拟另一个 worker / 重启后）仍能读到同一会话
    other = ConversationStore(url)
    assert [h["question"] for h in other.get_history(cid)] == ["如何申请公租房", "那需要什么材料？"]
    store.clear(cid)
    assert other.get_history(cid) == []


def test_job_store_redis_roundtrip():
    url = get_settings().redis_url
    store = JobStore(url)
    assert store.backend == "redis"
    jid = "test-" + uuid.uuid4().hex[:10]
    store.create(jid, {"filename": "a.txt", "doc_id": "a", "status": "queued", "progress": 0, "message": "排队中…"})
    store.update(jid, status="running", progress=55, message="向量化…")
    job = JobStore(url).get(jid)  # 不同实例读取
    assert job["progress"] == 55 and job["status"] == "running" and job["message"] == "向量化…"
    store.update(jid, status="done", progress=100, result={"doc_id": "a", "chunks": 3})
    job = store.get(jid)
    assert job["status"] == "done" and job["result"] == {"doc_id": "a", "chunks": 3}


def test_conversation_history_list_detail_delete_redis():
    url = get_settings().redis_url
    store = ConversationStore(url)
    assert store.backend == "redis"
    cid = store.new_id()
    store.append(cid, "公租房申请需要什么材料？", "承诺书 + 身份证", {"citations": [{"index": 1, "chunk_id": "a#chunk_001"}], "intent": "procedure", "confidence": 0.9})
    store.append(cid, "那需要什么条件？", "符合条件", {"grounded": True})

    # 另一个实例（模拟另一个 worker / 重启后）也能看到列表和详情
    other = ConversationStore(url)
    convs = other.list_conversations()
    assert any(c["conversation_id"] == cid and c["turns"] == 2 for c in convs)
    msgs = other.get_conversation(cid)["messages"]
    assert len(msgs) == 2 and msgs[0]["citations"][0]["chunk_id"] == "a#chunk_001"
    assert other.get_history(cid)[0]["question"] == "公租房申请需要什么材料？"

    assert store.delete_conversation(cid) is True
    assert other.get_conversation(cid) is None
    assert all(c["conversation_id"] != cid for c in other.list_conversations())
