"""真实 Postgres 存储测试（本机未启动 pgvector 容器时跳过）。"""

import uuid

import psycopg
import pytest

from policy_rag.config import get_settings
from policy_rag.tools.assistant_store import (
    MemoryApprovalStore,
    PostgresApprovalStore,
    PostgresDraftStore,
    make_approval_store,
    make_draft_store,
)


def _pg_alive() -> bool:
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=1) as conn:
            conn.execute("SELECT 1").fetchone()
        return True
    except psycopg.Error:
        return False


pytestmark = pytest.mark.skipif(not _pg_alive(), reason="Postgres 未启动：docker compose up -d pgvector")


def _cleanup(request_id: str) -> None:
    with psycopg.connect(get_settings().database_url) as conn:
        for table in ("tool_drafts", "tool_approvals"):
            try:
                conn.execute(f"DELETE FROM {table} WHERE request_id = %s", (request_id,))
            except psycopg.errors.UndefinedTable:
                pass


def test_postgres_draft_store_shared_and_idempotent():
    rid = "test-pg-" + uuid.uuid4().hex[:10]
    url = get_settings().database_url
    try:
        store = make_draft_store(url)
        assert isinstance(store, PostgresDraftStore) and store.backend == "postgres"
        first = store.create("gongzufang", "新就业人员", "测试", rid)
        assert first["reused"] is False
        other = PostgresDraftStore(url)
        retry = other.create("gongzufang", "新就业人员", "测试", rid)
        assert retry["reused"] is True and retry["confirm_token"] == first["confirm_token"]
        confirmed = other.confirm(first["confirm_token"])
        assert confirmed["status"] == "confirmed"
        again = store.confirm(first["confirm_token"])
        assert again["status"] == "already_confirmed"
        drafts = other.list_drafts(limit=200)
        hit = next(d for d in drafts if d["request_id"] == rid)
        assert hit["status"] == "confirmed" and hit["materials"] == ["承诺书", "身份证"]
    finally:
        _cleanup(rid)


def test_postgres_approval_store_atomic_decide_and_audit():
    rid = "test-apr-" + uuid.uuid4().hex[:10]
    url = get_settings().database_url
    try:
        store = make_approval_store(url)
        assert isinstance(store, PostgresApprovalStore) and store.backend == "postgres"
        created = store.create(
            question="帮我生成公租房材料清单草稿",
            tool_name="create_checklist_draft",
            arguments={"matter": "gongzufang", "request_id": rid},
            preview={"materials": ["承诺书", "身份证"]},
            tool_trace=[{"name": "create_checklist_draft", "ok": False}],
            answer="需要确认",
            request_id=rid,
        )
        assert created["reused"] is False
        approval_id = created["approval"]["approval_id"]
        other = PostgresApprovalStore(url)
        assert other.get_by_request(rid)["approval_id"] == approval_id
        first = other.decide(approval_id, True, note="同意")
        assert first["status"] == "executing" and first["_transitioned"] is True
        second = store.decide(approval_id, True, note="并发重复")
        assert second["_transitioned"] is False and second["status"] == "executing"
        finished = other.finish(approval_id, "approved", {"draft_id": "d1"}, "已保存")
        assert finished["status"] == "approved" and finished["result"]["draft_id"] == "d1"
        assert finished["decision_note"] == "同意"
        assert MemoryApprovalStore().backend == "memory"
    finally:
        _cleanup(rid)
