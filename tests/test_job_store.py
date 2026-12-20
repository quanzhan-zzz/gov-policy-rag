from policy_rag.job_store import JobStore


def test_job_store_memory_create_update_get():
    store = JobStore(use_redis=False)
    assert store.backend == "memory"
    assert store.get("nope") is None
    store.create("j1", {"filename": "a.txt", "doc_id": "a", "status": "queued", "progress": 0, "message": "排队中…"})
    store.update("j1", status="running", progress=55, message="向量化…")
    job = store.get("j1")
    assert job["status"] == "running" and job["progress"] == 55 and job["message"] == "向量化…"
    store.update("j1", status="done", progress=100, result={"doc_id": "a", "chunks": 3}, error=None)
    job = store.get("j1")
    assert job["status"] == "done" and job["progress"] == 100
    assert job["result"] == {"doc_id": "a", "chunks": 3} and job["error"] is None
    store.update("j2", status="running")  # 不存在的任务不报错
    assert store.get("j2") is None
