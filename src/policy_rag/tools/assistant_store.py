"""工具助手的持久化存储：人工审批记录（tool_approvals）+ 确认落库草稿（tool_drafts）。

设计：
- `Postgres*Store` 是生产路径，先用 `CREATE TABLE IF NOT EXISTS` 初始化表；
- `MemoryApprovalStore` / 现有 `DraftStore` 用于本地测试和无 Postgres 兜底；
- 审批通过 `status=pending → executing/approved/rejected/failed` 做原子状态迁移，
  防止同一个确认请求被并发执行两次；
- `request_id` 在两张表上都有唯一约束，重试返回已有记录而不是重复写。
"""

import threading
import time
import uuid
from collections import OrderedDict
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from policy_rag.tools.policy_tools import POLICY_DB, DraftStore

DRAFT_DDL = [
    """
    CREATE TABLE IF NOT EXISTS tool_drafts (
        draft_id TEXT PRIMARY KEY,
        request_id TEXT NOT NULL UNIQUE,
        confirm_token TEXT NOT NULL UNIQUE,
        matter TEXT NOT NULL,
        matter_name TEXT NOT NULL,
        materials JSONB NOT NULL DEFAULT '[]'::jsonb,
        materials_note TEXT NOT NULL DEFAULT '',
        applicant_type TEXT NOT NULL DEFAULT '',
        note TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        confirmed_at DOUBLE PRECISION
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_tool_drafts_created_at ON tool_drafts (created_at DESC)",
]

APPROVAL_DDL = [
    """
    CREATE TABLE IF NOT EXISTS tool_approvals (
        approval_id TEXT PRIMARY KEY,
        request_id TEXT NOT NULL UNIQUE,
        question TEXT NOT NULL,
        tool_name TEXT NOT NULL,
        arguments JSONB NOT NULL DEFAULT '{}'::jsonb,
        preview JSONB NOT NULL DEFAULT '{}'::jsonb,
        tool_trace JSONB NOT NULL DEFAULT '[]'::jsonb,
        status TEXT NOT NULL DEFAULT 'pending',
        answer TEXT NOT NULL DEFAULT '',
        decision_note TEXT NOT NULL DEFAULT '',
        result JSONB,
        created_at DOUBLE PRECISION NOT NULL,
        decided_at DOUBLE PRECISION,
        finished_at DOUBLE PRECISION,
        expires_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_tool_approvals_created_at ON tool_approvals (created_at DESC)",
]


def _draft_from_row(row: dict[str, Any]) -> dict[str, Any]:
    materials = row.get("materials")
    if isinstance(materials, str):
        import json

        materials = json.loads(materials)
    draft = {
        "draft_id": row["draft_id"],
        "request_id": row["request_id"],
        "matter": row["matter"],
        "matter_name": row["matter_name"],
        "materials": list(materials or []),
        "materials_note": row.get("materials_note") or "",
        "applicant_type": row.get("applicant_type") or "",
        "note": row.get("note") or "",
        "status": row["status"],
        "created_at": row["created_at"],
    }
    if row.get("confirmed_at") is not None:
        draft["confirmed_at"] = row["confirmed_at"]
    return draft


class PostgresDraftStore:
    """`tool_drafts` 的 Postgres 实现，接口与 `policy_tools.DraftStore` 对齐。"""

    backend = "postgres"

    def __init__(self, database_url: str, ttl_seconds: float = 3600.0):
        self.database_url = database_url
        self.ttl = float(ttl_seconds)
        self._init_schema()

    def _connect(self):
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            for sql in DRAFT_DDL:
                conn.execute(sql)

    def _purge(self, conn, now: float) -> None:
        conn.execute("DELETE FROM tool_drafts WHERE created_at < %s", (now - self.ttl,))

    def create(self, matter: str, applicant_type: str, note: str, request_id: str) -> dict:
        now = time.time()
        token = uuid.uuid4().hex[:16]
        draft_id = "draft-" + uuid.uuid4().hex[:8]
        data = POLICY_DB[matter]
        with self._connect() as conn:
            self._purge(conn, now)
            inserted = conn.execute(
                """
                INSERT INTO tool_drafts (
                    draft_id, request_id, confirm_token, matter, matter_name, materials,
                    materials_note, applicant_type, note, status, created_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending_confirmation',%s)
                ON CONFLICT (request_id) DO NOTHING
                RETURNING *
                """,
                (
                    draft_id,
                    request_id,
                    token,
                    matter,
                    data["name"],
                    Jsonb(list(data["materials"])),
                    data["materials_note"],
                    (applicant_type or "")[:40],
                    (note or "")[:200],
                    now,
                ),
            ).fetchone()
            if inserted is not None:
                return {"reused": False, "draft": _draft_from_row(inserted), "confirm_token": token}
            existing = conn.execute(
                "SELECT * FROM tool_drafts WHERE request_id = %s", (request_id,)
            ).fetchone()
            if existing is None:  # 极少数竞争窗口，重试插入
                return self.create(matter, applicant_type, note, request_id)
            return {
                "reused": True,
                "draft": _draft_from_row(existing),
                "confirm_token": existing["confirm_token"],
            }

    def confirm(self, token: str) -> dict | None:
        now = time.time()
        with self._connect() as conn:
            self._purge(conn, now)
            updated = conn.execute(
                """
                UPDATE tool_drafts
                   SET status = 'confirmed', confirmed_at = %s
                 WHERE confirm_token = %s AND status = 'pending_confirmation'
                RETURNING *
                """,
                (now, token),
            ).fetchone()
            if updated is not None:
                return {"status": "confirmed", "draft": _draft_from_row(updated)}
            existing = conn.execute(
                "SELECT * FROM tool_drafts WHERE confirm_token = %s", (token,)
            ).fetchone()
            if existing is None:
                return None
            return {"status": "already_confirmed", "draft": _draft_from_row(existing)}

    def list_drafts(self, limit: int = 50) -> list[dict]:
        now = time.time()
        with self._connect() as conn:
            self._purge(conn, now)
            rows = conn.execute(
                "SELECT * FROM tool_drafts ORDER BY created_at DESC LIMIT %s",
                (max(1, min(int(limit or 50), 200)),),
            ).fetchall()
            return [_draft_from_row(row) for row in rows]

    def reset(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM tool_drafts")


def _approval_from_row(row: dict[str, Any]) -> dict[str, Any]:
    def _plain(value: Any, default: Any):
        if value is None:
            return default
        if isinstance(value, str):
            import json

            try:
                return json.loads(value)
            except (TypeError, ValueError):
                return default
        return value

    return {
        "approval_id": row["approval_id"],
        "request_id": row["request_id"],
        "question": row["question"],
        "tool_name": row["tool_name"],
        "arguments": _plain(row.get("arguments"), {}),
        "preview": _plain(row.get("preview"), {}),
        "tool_trace": _plain(row.get("tool_trace"), []),
        "status": row["status"],
        "answer": row.get("answer") or "",
        "decision_note": row.get("decision_note") or "",
        "result": _plain(row.get("result"), None),
        "created_at": row["created_at"],
        "decided_at": row.get("decided_at"),
        "finished_at": row.get("finished_at"),
        "expires_at": row["expires_at"],
    }


class MemoryApprovalStore:
    """线程安全内存审批存储（测试 / Postgres 不可用兜底）。"""

    backend = "memory"

    def __init__(self, ttl_seconds: float = 1800.0):
        self.ttl = float(ttl_seconds)
        self._lock = threading.Lock()
        self._by_id: OrderedDict[str, dict] = OrderedDict()

    def get(self, approval_id: str) -> dict | None:
        with self._lock:
            row = self._by_id.get(approval_id)
            return dict(row) if row else None

    def get_by_request(self, request_id: str) -> dict | None:
        with self._lock:
            for row in self._by_id.values():
                if row.get("request_id") == request_id:
                    return dict(row)
            return None

    def create(
        self,
        question: str,
        tool_name: str,
        arguments: dict,
        preview: dict,
        tool_trace: list[dict],
        answer: str,
        request_id: str | None = None,
        ttl_seconds: float | None = None,
    ) -> dict:
        now = time.time()
        rid = (request_id or "").strip() or ("apr-req-" + uuid.uuid4().hex[:10])
        with self._lock:
            for row in self._by_id.values():
                if row.get("request_id") == rid:
                    return {"approval": dict(row), "reused": True}
            approval_id = "apr-" + uuid.uuid4().hex[:12]
            row = {
                "approval_id": approval_id,
                "request_id": rid,
                "question": question,
                "tool_name": tool_name,
                "arguments": dict(arguments),
                "preview": dict(preview),
                "tool_trace": list(tool_trace),
                "status": "pending",
                "answer": answer,
                "decision_note": "",
                "result": None,
                "created_at": now,
                "decided_at": None,
                "finished_at": None,
                "expires_at": now + float(ttl_seconds if ttl_seconds is not None else self.ttl),
            }
            self._by_id[approval_id] = row
            return {"approval": dict(row), "reused": False}

    def decide(self, approval_id: str, approve: bool, note: str = "") -> dict | None:
        now = time.time()
        with self._lock:
            row = self._by_id.get(approval_id)
            if row is None:
                return None
            if row["status"] != "pending":
                return {**row, "_transitioned": False}
            if row["expires_at"] <= now:
                row["status"] = "expired"
                row["decided_at"] = now
                return {**row, "_transitioned": False}
            row["decided_at"] = now
            row["decision_note"] = (note or "")[:200]
            if approve:
                row["status"] = "executing"
            else:
                row["status"] = "rejected"
                row["result"] = {"cancelled": True}
                row["answer"] = "已取消，本次未保存任何草稿。"
            return {**row, "_transitioned": True}

    def finish(
        self,
        approval_id: str,
        status: str,
        result: dict | None,
        answer: str = "",
        tool_trace: list[dict] | None = None,
    ) -> dict | None:
        with self._lock:
            row = self._by_id.get(approval_id)
            if row is None:
                return None
            row["status"] = status
            row["result"] = result
            row["finished_at"] = time.time()
            if answer:
                row["answer"] = answer
            if tool_trace is not None:
                row["tool_trace"] = list(tool_trace)
            return dict(row)

    def list(self, limit: int = 30) -> list[dict]:
        with self._lock:
            rows = sorted(self._by_id.values(), key=lambda r: r["created_at"], reverse=True)
            return [dict(r) for r in rows[: max(1, min(int(limit or 30), 200))]]


class PostgresApprovalStore:
    """`tool_approvals` 的 Postgres 实现；状态迁移使用条件 UPDATE 防并发重复执行。"""

    backend = "postgres"

    def __init__(self, database_url: str, ttl_seconds: float = 1800.0):
        self.database_url = database_url
        self.ttl = float(ttl_seconds)
        self._init_schema()

    def _connect(self):
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            for sql in APPROVAL_DDL:
                conn.execute(sql)

    def get(self, approval_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tool_approvals WHERE approval_id = %s", (approval_id,)
            ).fetchone()
            return _approval_from_row(row) if row else None

    def get_by_request(self, request_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tool_approvals WHERE request_id = %s", (request_id,)
            ).fetchone()
            return _approval_from_row(row) if row else None

    def create(
        self,
        question: str,
        tool_name: str,
        arguments: dict,
        preview: dict,
        tool_trace: list[dict],
        answer: str,
        request_id: str | None = None,
        ttl_seconds: float | None = None,
    ) -> dict:
        now = time.time()
        rid = (request_id or "").strip() or ("apr-req-" + uuid.uuid4().hex[:10])
        approval_id = "apr-" + uuid.uuid4().hex[:12]
        expires_at = now + float(ttl_seconds if ttl_seconds is not None else self.ttl)
        with self._connect() as conn:
            inserted = conn.execute(
                """
                INSERT INTO tool_approvals (
                    approval_id, request_id, question, tool_name, arguments, preview,
                    tool_trace, status, answer, created_at, expires_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,'pending',%s,%s,%s)
                ON CONFLICT (request_id) DO NOTHING
                RETURNING *
                """,
                (
                    approval_id,
                    rid,
                    question,
                    tool_name,
                    Jsonb(arguments),
                    Jsonb(preview),
                    Jsonb(tool_trace),
                    answer,
                    now,
                    expires_at,
                ),
            ).fetchone()
            if inserted is not None:
                return {"approval": _approval_from_row(inserted), "reused": False}
            existing = conn.execute(
                "SELECT * FROM tool_approvals WHERE request_id = %s", (rid,)
            ).fetchone()
            if existing is None:
                return self.create(question, tool_name, arguments, preview, tool_trace, answer, rid, ttl_seconds)
            return {"approval": _approval_from_row(existing), "reused": True}

    def decide(self, approval_id: str, approve: bool, note: str = "") -> dict | None:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tool_approvals WHERE approval_id = %s", (approval_id,)
            ).fetchone()
            if row is None:
                return None
            if row["status"] != "pending":
                return {**_approval_from_row(row), "_transitioned": False}
            if row["expires_at"] <= now:
                updated = conn.execute(
                    """
                    UPDATE tool_approvals SET status='expired', decided_at=%s
                     WHERE approval_id=%s AND status='pending' RETURNING *
                    """,
                    (now, approval_id),
                ).fetchone()
                current = updated or conn.execute(
                    "SELECT * FROM tool_approvals WHERE approval_id = %s", (approval_id,)
                ).fetchone()
                return {**_approval_from_row(current), "_transitioned": False}
            new_status = "executing" if approve else "rejected"
            result = None if approve else Jsonb({"cancelled": True})
            answer = "" if approve else "已取消，本次未保存任何草稿。"
            updated = conn.execute(
                """
                UPDATE tool_approvals
                   SET status=%s, decided_at=%s, decision_note=%s,
                       result=COALESCE(%s, result),
                       answer=CASE WHEN %s <> '' THEN %s ELSE answer END
                 WHERE approval_id=%s AND status='pending'
                RETURNING *
                """,
                (new_status, now, (note or "")[:200], result, answer, answer, approval_id),
            ).fetchone()
            if updated is None:
                current = conn.execute(
                    "SELECT * FROM tool_approvals WHERE approval_id = %s", (approval_id,)
                ).fetchone()
                return {**_approval_from_row(current), "_transitioned": False}
            return {**_approval_from_row(updated), "_transitioned": True}

    def finish(
        self,
        approval_id: str,
        status: str,
        result: dict | None,
        answer: str = "",
        tool_trace: list[dict] | None = None,
    ) -> dict | None:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                """
                UPDATE tool_approvals
                   SET status=%s, result=%s, finished_at=%s,
                       answer=CASE WHEN %s <> '' THEN %s ELSE answer END,
                       tool_trace=COALESCE(%s, tool_trace)
                 WHERE approval_id=%s
                RETURNING *
                """,
                (
                    status,
                    Jsonb(result) if result is not None else None,
                    now,
                    answer,
                    answer,
                    Jsonb(tool_trace) if tool_trace is not None else None,
                    approval_id,
                ),
            ).fetchone()
            return _approval_from_row(row) if row else None

    def list(self, limit: int = 30) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tool_approvals ORDER BY created_at DESC LIMIT %s",
                (max(1, min(int(limit or 30), 200)),),
            ).fetchall()
            return [_approval_from_row(row) for row in rows]


def make_draft_store(database_url: str, ttl_seconds: float = 3600.0):
    """优先 Postgres；连接/初始化失败时回退内存 DraftStore（开发环境可用）。"""
    try:
        return PostgresDraftStore(database_url, ttl_seconds=ttl_seconds)
    except Exception:  # noqa: BLE001 - DB 初始化失败时回退内存
        return DraftStore(ttl_seconds=ttl_seconds)


def make_approval_store(database_url: str, ttl_seconds: float = 1800.0):
    try:
        return PostgresApprovalStore(database_url, ttl_seconds=ttl_seconds)
    except Exception:  # noqa: BLE001 - DB 初始化失败时回退内存
        return MemoryApprovalStore(ttl_seconds=ttl_seconds)
