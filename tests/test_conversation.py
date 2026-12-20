from policy_rag.conversation import MAX_TURNS, ConversationStore


def test_conversation_history_roundtrip_and_trim_in_memory():
    store = ConversationStore(use_redis=False)
    assert store.backend == "memory"
    cid = store.new_id()
    store.append(cid, "如何申请公租房", "公租房申请办理流程……")
    hist = store.get_history(cid)
    assert len(hist) == 1 and hist[0]["question"] == "如何申请公租房"
    for i in range(MAX_TURNS + 3):
        store.append(cid, f"追问{i}", f"回答{i}")
    hist = store.get_history(cid)
    assert len(hist) == MAX_TURNS
    assert hist[-1]["question"] == f"追问{MAX_TURNS + 2}"
    store.clear(cid)
    assert store.get_history(cid) == []


def test_conversation_history_list_detail_delete_in_memory():
    store = ConversationStore(use_redis=False)
    cid = store.new_id()
    payload = {
        "answer": "承诺书 + 身份证",
        "citations": [{"index": 1, "chunk_id": "a#chunk_001", "title": "示例", "snippet": "…"}],
        "grounded": True,
        "confidence": 0.9,
        "intent": "procedure",
        "latency_ms": 1234.5,
    }
    store.append(cid, "公租房申请需要什么材料？", payload["answer"], payload)
    store.append(cid, "那需要什么条件？", "符合住房、收入、财产条件", {"grounded": True, "confidence": 0.8})

    convs = store.list_conversations()
    assert convs and convs[0]["conversation_id"] == cid
    assert convs[0]["title"] == "公租房申请需要什么材料？" and convs[0]["turns"] == 2

    detail = store.get_conversation(cid)
    msgs = detail["messages"]
    assert len(msgs) == 2 and msgs[0]["question"] == "公租房申请需要什么材料？"
    # 完整 payload 被保留（引用/意图/延迟等），不只是截断答案
    assert msgs[0]["citations"][0]["chunk_id"] == "a#chunk_001" and msgs[0]["intent"] == "procedure"
    assert msgs[0]["confidence"] == 0.9

    # 短历史（供追问改写）仍然是截短的 question + answer
    hist = store.get_history(cid)
    assert len(hist) == 2 and set(hist[0].keys()) == {"question", "answer"}

    assert store.delete_conversation(cid) is True
    assert store.get_conversation(cid) is None
    assert store.list_conversations() == []
    assert store.delete_conversation(cid) is False
