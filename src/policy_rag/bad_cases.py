"""Bad Case 回流工作台：聚合线上失败样本 → 人工复核 → 追加评测题。

数据流：
- 输入：用户点踩反馈、拒答（refused）、grounded=false、judge 校准不一致；
- 工作台：人工补 gold_answer / key_points / expected_behavior 后 promote；
- 输出：`data/eval/promoted_questions.jsonl`（不污染 50 题基线，可用
  `scripts/run_eval.py --include-promoted` 纳入回归）；
- 决策：`bad_case_decisions.json` 持久化 pending/promoted/ignored 与快照。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from policy_rag.conversation import ConversationStore
from policy_rag.feedback import FeedbackStore

VALID_EXPECTED = {"answer", "direct", "refuse", "clarify"}


class MemoryDecisionStore:
    backend = "memory"

    def __init__(self):
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}

    def get(self, case_id: str) -> dict | None:
        with self._lock:
            row = self._data.get(case_id)
            return dict(row) if row else None

    def save(self, case_id: str, record: dict) -> dict:
        with self._lock:
            self._data[case_id] = dict(record)
            return dict(record)

    def list(self, limit: int = 500) -> list[dict]:
        with self._lock:
            rows = sorted(
                self._data.values(),
                key=lambda row: float(row.get("updated_at") or 0),
                reverse=True,
            )
            return [dict(row) for row in rows[: max(1, min(int(limit or 500), 2000))]]


class JsonDecisionStore:
    """单机文件存储：原子替换 JSON，适合本地工作台；生产可替换为 Postgres。"""

    backend = "json"

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
            except (OSError, ValueError):
                self._data = {}

    def get(self, case_id: str) -> dict | None:
        with self._lock:
            row = self._data.get(case_id)
            return dict(row) if row else None

    def save(self, case_id: str, record: dict) -> dict:
        with self._lock:
            self._data[case_id] = dict(record)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
            return dict(record)

    def list(self, limit: int = 500) -> list[dict]:
        with self._lock:
            rows = sorted(
                self._data.values(),
                key=lambda row: float(row.get("updated_at") or 0),
                reverse=True,
            )
            return [dict(row) for row in rows[: max(1, min(int(limit or 500), 2000))]]


class BadCaseService:
    def __init__(
        self,
        settings,
        feedback: FeedbackStore,
        conversations: ConversationStore,
        decisions=None,
        promoted_path: Path | str | None = None,
    ):
        self.settings = settings
        self.feedback = feedback
        self.conversations = conversations
        self.eval_dir = Path(getattr(settings, "eval_dir", Path("data/eval")))
        self.promoted_path = (
            Path(promoted_path) if promoted_path else self.eval_dir / "promoted_questions.jsonl"
        )
        self.decisions = decisions if decisions is not None else JsonDecisionStore(
            self.eval_dir / "bad_case_decisions.json"
        )
        self._write_lock = threading.Lock()

    @property
    def backend(self) -> str:
        return getattr(self.decisions, "backend", "memory")

    @staticmethod
    def _case_id(source: str, conversation_id: str | None, turn_index: int | None) -> str:
        cid = str(conversation_id or "")
        key = f"{cid}:{turn_index if turn_index is not None else -1}" if cid else f"{source}:{time.time_ns()}"
        return "bc-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]

    def _make_case(
        self,
        *,
        source: str,
        conversation_id: str | None,
        turn_index: int | None,
        question: str,
        answer: str,
        message: dict | None = None,
        feedback: dict | None = None,
        reason: str = "",
        comment: str = "",
        trace_id: str = "",
        category: str = "",
        created_at: float | None = None,
        extra: dict | None = None,
    ) -> dict:
        message = message or {}
        feedback = feedback or {}
        return {
            "case_id": self._case_id(source, conversation_id, turn_index),
            "source": source,
            "conversation_id": str(conversation_id or ""),
            "turn_index": int(turn_index) if turn_index is not None else -1,
            "question": (question or "").strip(),
            "answer": (answer or "").strip(),
            "reason": reason or feedback.get("reason") or source,
            "comment": comment or feedback.get("comment") or "",
            "mode": message.get("mode") or ("apply" if "apply" in message else "qa"),
            "intent": message.get("intent") or "",
            "grounded": message.get("grounded"),
            "citations": message.get("citations") or [],
            "trace_id": trace_id or message.get("trace_id") or "",
            "category": category or message.get("intent") or source,
            "difficulty": "medium",
            "created_at": float(created_at or message.get("created_at") or feedback.get("created_at") or time.time()),
            "status": "pending",
            "extra": extra or {},
        }

    def _feedback_cases(self) -> dict[str, dict]:
        cases: dict[str, dict] = {}
        for fb in self.feedback.list_records(limit=500, vote="down"):
            cid = str(fb.get("conversation_id") or "")
            idx = int(fb.get("turn_index") if fb.get("turn_index") is not None else -1)
            conv = self.conversations.get_conversation(cid)
            msgs = (conv or {}).get("messages") or []
            if idx < 0 or idx >= len(msgs):
                continue
            msg = msgs[idx]
            case = self._make_case(
                source="feedback",
                conversation_id=cid,
                turn_index=idx,
                question=str(msg.get("question") or ""),
                answer=str(msg.get("answer") or ""),
                message=msg,
                feedback=fb,
                reason=str(fb.get("reason") or "wrong_answer"),
                comment=str(fb.get("comment") or ""),
            )
            cases[case["case_id"]] = case
        return cases

    def _conversation_cases(self, existing: dict[str, dict]) -> dict[str, dict]:
        cases = dict(existing)
        for summary in self.conversations.list_conversations(limit=100):
            cid = str(summary.get("conversation_id") or "")
            conv = self.conversations.get_conversation(cid)
            for idx, msg in enumerate((conv or {}).get("messages") or []):
                key = self._case_id("", cid, idx)
                if key in cases:
                    continue
                if msg.get("refused"):
                    source, reason = "refusal", "refused"
                elif msg.get("grounded") is False:
                    source, reason = "ungrounded", "grounded=false"
                else:
                    continue
                case = self._make_case(
                    source=source,
                    conversation_id=cid,
                    turn_index=idx,
                    question=str(msg.get("question") or ""),
                    answer=str(msg.get("answer") or ""),
                    message=msg,
                    reason=reason,
                )
                if case["question"]:
                    cases[key] = case
        return cases

    def _judge_mismatch_cases(self) -> dict[str, dict]:
        cases: dict[str, dict] = {}
        path = self.eval_dir / "judge_calibration_results.jsonl"
        if not path.exists():
            return cases
        try:
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError):
            return cases
        for row in rows:
            if row.get("human_verdict") == row.get("llm_verdict"):
                continue
            eval_id = str(row.get("id") or "")
            if not eval_id:
                continue
            case = self._make_case(
                source="judge_mismatch",
                conversation_id=None,
                turn_index=None,
                question=str(row.get("question") or ""),
                answer=str(row.get("candidate_answer") or ""),
                reason=f"human={row.get('human_verdict')} / llm={row.get('llm_verdict')}",
                comment=str(row.get("llm_reason") or ""),
                trace_id=str(row.get("trace_id") or ""),
                category=str(row.get("slice") or "judge_calibration"),
                extra={"eval_id": eval_id},
            )
            case["case_id"] = "bc-judge-" + hashlib.sha1(eval_id.encode("utf-8")).hexdigest()[:10]
            cases[case["case_id"]] = case
        return cases

    def _all_cases(self) -> dict[str, dict]:
        cases = self._feedback_cases()
        cases = self._conversation_cases(cases)
        cases.update(self._judge_mismatch_cases())
        for decision in self.decisions.list(limit=2000):
            case_id = str(decision.get("case_id") or "")
            if not case_id:
                continue
            base = dict(decision.get("snapshot") or cases.get(case_id) or {})
            if not base:
                continue
            base["case_id"] = case_id
            base["status"] = decision.get("status") or "pending"
            for key in (
                "question_id",
                "review_note",
                "gold_answer",
                "key_points",
                "expected_behavior",
                "must_not",
                "category",
                "difficulty",
                "updated_at",
            ):
                if key in decision:
                    base[key] = decision[key]
            cases[case_id] = base
        return cases

    def list_cases(self, *, status: str = "", source: str = "", limit: int = 50) -> dict:
        cases = list(self._all_cases().values())
        pending = sum(1 for case in cases if case.get("status") == "pending")
        by_source: dict[str, int] = {}
        for case in cases:
            src = str(case.get("source") or "unknown")
            by_source[src] = by_source.get(src, 0) + 1
        if status:
            cases = [case for case in cases if case.get("status") == status]
        if source:
            cases = [case for case in cases if case.get("source") == source]
        cases.sort(key=lambda case: (case.get("status") != "pending", -float(case.get("created_at") or 0)))
        limit = max(1, min(int(limit or 50), 200))
        return {
            "cases": cases[:limit],
            "total": len(cases),
            "pending": pending,
            "by_source": by_source,
            "backend": {"decisions": self.backend, "promoted_path": str(self.promoted_path)},
        }

    def get_case(self, case_id: str) -> dict | None:
        return self._all_cases().get(case_id)

    def _append_promoted(self, question: dict) -> None:
        with self._write_lock:
            self.promoted_path.parent.mkdir(parents=True, exist_ok=True)
            with self.promoted_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(question, ensure_ascii=False) + "\n")

    def promote(self, case_id: str, payload: dict) -> dict | None:
        case = self.get_case(case_id)
        if case is None:
            return None
        if case.get("status") == "promoted":
            return {"case": case, "question": None, "reused": True}
        if case.get("status") == "ignored":
            raise ValueError("已忽略的 Bad Case 请先重新打开再回流")
        gold = str(payload.get("gold_answer") or "").strip()
        if not gold:
            raise ValueError("gold_answer 不能为空")
        expected = str(payload.get("expected_behavior") or "answer").strip()
        if expected not in VALID_EXPECTED:
            raise ValueError("expected_behavior 不合法")
        key_points = [str(x).strip() for x in (payload.get("key_points") or []) if str(x).strip()]
        if expected in {"answer", "direct"} and not key_points:
            raise ValueError("answer/direct 题至少填写 1 个 key_point")
        must_not = [str(x).strip() for x in (payload.get("must_not") or []) if str(x).strip()]
        category = str(payload.get("category") or case.get("category") or "bad_case").strip()[:40]
        difficulty = str(payload.get("difficulty") or "medium").strip() or "medium"
        note = str(payload.get("note") or "").strip()[:500]
        qid = "bc-" + hashlib.sha1(case_id.encode("utf-8")).hexdigest()[:10]
        question = {
            "id": qid,
            "question": case.get("question", ""),
            "category": category,
            "difficulty": difficulty,
            "gold_doc_ids": list(payload.get("gold_doc_ids") or []),
            "gold_chunk_ids": list(payload.get("gold_chunk_ids") or []),
            "gold_answer": gold,
            "expected_behavior": expected,
            "key_points": key_points,
            "must_not": must_not,
            "metadata": {
                "source": "bad_case",
                "bad_case_id": case_id,
                "conversation_id": case.get("conversation_id", ""),
                "turn_index": case.get("turn_index"),
                "trace_id": case.get("trace_id", ""),
                "review_note": note,
                "source_kind": case.get("source", ""),
            },
        }
        self._append_promoted(question)
        now = time.time()
        snapshot = {k: v for k, v in case.items() if k not in {"status", "question_id", "review_note", "updated_at"}}
        decision = {
            "case_id": case_id,
            "status": "promoted",
            "question_id": qid,
            "review_note": note,
            "gold_answer": gold,
            "key_points": key_points,
            "expected_behavior": expected,
            "category": category,
            "difficulty": difficulty,
            "must_not": must_not,
            "promoted_at": now,
            "updated_at": now,
            "snapshot": snapshot,
        }
        saved = self.decisions.save(case_id, decision)
        merged = dict(case)
        merged.update(
            {
                "status": "promoted",
                "question_id": qid,
                "review_note": note,
                "gold_answer": gold,
                "key_points": key_points,
                "expected_behavior": expected,
                "updated_at": saved.get("updated_at"),
            }
        )
        return {"case": merged, "question": question, "reused": False}

    def ignore(self, case_id: str, note: str = "") -> dict | None:
        case = self.get_case(case_id)
        if case is None:
            return None
        if case.get("status") == "promoted":
            raise ValueError("已回流评测集的 Bad Case 不能忽略")
        if case.get("status") == "ignored":
            return {"case": case, "reused": True}
        now = time.time()
        snapshot = {k: v for k, v in case.items() if k not in {"status", "question_id", "review_note", "updated_at"}}
        decision = {
            "case_id": case_id,
            "status": "ignored",
            "review_note": str(note or "").strip()[:500],
            "updated_at": now,
            "snapshot": snapshot,
        }
        saved = self.decisions.save(case_id, decision)
        merged = dict(case)
        merged.update({"status": "ignored", "review_note": decision["review_note"], "updated_at": saved.get("updated_at")})
        return {"case": merged, "reused": False}

    def reopen(self, case_id: str) -> dict | None:
        case = self.get_case(case_id)
        if case is None:
            return None
        if case.get("status") == "promoted":
            raise ValueError("已回流评测集，不能重新打开")
        if case.get("status") == "pending":
            return {"case": case, "reused": True}
        if case.get("status") != "ignored":
            raise ValueError("只有已忽略的 Bad Case 可以重新打开")
        now = time.time()
        old = self.decisions.get(case_id) or {}
        decision = {
            **old,
            "case_id": case_id,
            "status": "pending",
            "updated_at": now,
            "snapshot": {k: v for k, v in case.items() if k not in {"status", "question_id", "review_note", "updated_at"}},
        }
        saved = self.decisions.save(case_id, decision)
        merged = dict(case)
        merged.update({"status": "pending", "updated_at": saved.get("updated_at")})
        return {"case": merged, "reused": False}

