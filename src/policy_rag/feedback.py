"""答案反馈存储（👍/👎 + 原因）：Redis HASH 优先，不可用退回进程内存。

- `policyrag:feedback:records` HASH：field = `{conversation_id}:{turn_index}` → 反馈 JSON
  （同一轮再次提交会覆盖，天然幂等）
- 供 `GET /conversations/{id}` 把 `feedback` 合并进对应轮次（刷新后回显）
- `GET /feedback/stats` 做简单聚合（up/down、原因分布、模式分布、最近 10 条）
"""

import json
import threading
import time

try:  # redis-py 未安装/未启动时退回内存
    import redis as redis_lib
except Exception:  # pragma: no cover
    redis_lib = None

Records_KEY = "policyrag:feedback:records"
MAX_RECORDS = 2000
ALLOWED_VOTES = {"up", "down"}
ALLOWED_REASONS = {"", "wrong_answer", "bad_citation", "outdated", "other"}


class FeedbackStore:
    def __init__(self, redis_url: str | None = None, ttl_seconds: int = 7 * 24 * 3600):
        self.ttl = int(ttl_seconds)
        self._lock = threading.Lock()
        self._mem: dict[str, dict] = {}
        self._client = None
        if redis_lib is not None and redis_url:
            try:
                c = redis_lib.Redis.from_url(
                    redis_url, decode_responses=True, socket_connect_timeout=1.0, socket_timeout=2.0
                )
                c.ping()
                self._client = c
            except Exception:
                self._client = None

    @property
    def backend(self) -> str:
        return "redis" if self._client is not None else "memory"

    @staticmethod
    def field(conversation_id: str, turn_index: int) -> str:
        return f"{conversation_id}:{int(turn_index)}"

    def add(
        self,
        conversation_id: str,
        turn_index: int,
        vote: str,
        reason: str = "",
        comment: str = "",
        mode: str = "qa",
    ) -> dict:
        vote = (vote or "").strip().lower()
        if vote not in ALLOWED_VOTES:
            raise ValueError("vote 只能是 up / down")
        reason = (reason or "").strip()
        if reason not in ALLOWED_REASONS:
            raise ValueError("reason 不在允许的枚举内")
        comment = (comment or "").strip()[:300]
        record = {
            "conversation_id": conversation_id,
            "turn_index": int(turn_index),
            "vote": vote,
            "reason": reason,
            "comment": comment,
            "mode": mode or "qa",
            "created_at": time.time(),
        }
        key = self.field(conversation_id, turn_index)
        if self._client is not None:
            try:
                pipe = self._client.pipeline()
                pipe.hset(Records_KEY, key, json.dumps(record, ensure_ascii=False))
                pipe.expire(Records_KEY, self.ttl)
                pipe.execute()
                return record
            except Exception:
                pass
        with self._lock:
            self._mem[key] = record
            while len(self._mem) > MAX_RECORDS:
                self._mem.pop(next(iter(self._mem)))
        return record

    def get_turn(self, conversation_id: str, turn_index: int) -> dict | None:
        key = self.field(conversation_id, turn_index)
        if self._client is not None:
            try:
                raw = self._client.hget(Records_KEY, key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        with self._lock:
            rec = self._mem.get(key)
            return dict(rec) if rec else None

    def clear_turn(self, conversation_id: str | None, turn_index: int) -> bool:
        """清除某轮反馈（重答后旧反馈作废）。"""
        if not conversation_id:
            return False
        key = self.field(conversation_id, turn_index)
        removed = False
        if self._client is not None:
            try:
                removed = bool(self._client.hdel(Records_KEY, key))
            except Exception:
                pass
        with self._lock:
            had = self._mem.pop(key, None) is not None
        return removed or had

    def clear_conversation(self, conversation_id: str | None) -> int:
        if not conversation_id:
            return 0
        removed = 0
        if self._client is not None:
            try:
                all_recs = self._client.hgetall(Records_KEY)
                fields = [f for f in all_recs if f.startswith(conversation_id + ":")]
                if fields:
                    removed = int(self._client.hdel(Records_KEY, *fields))
            except Exception:
                pass
        with self._lock:
            keys = [k for k in self._mem if k.startswith(conversation_id + ":")]
            for k in keys:
                self._mem.pop(k, None)
            removed = max(removed, len(keys))
        return removed

    def _all(self) -> list[dict]:
        records: list[dict] = []
        if self._client is not None:
            try:
                raw = self._client.hgetall(Records_KEY)
                for v in raw.values():
                    try:
                        records.append(json.loads(v))
                    except Exception:
                        continue
            except Exception:
                records = []
        if not records:
            with self._lock:
                records = [dict(v) for v in self._mem.values()]
        return records

    def list_records(self, limit: int = 200, vote: str = "") -> list[dict]:
        """最近的反馈记录（供 Bad Case 工作台按需聚合）。"""
        records = self._all()
        want = (vote or "").strip().lower()
        if want:
            records = [r for r in records if r.get("vote") == want]
        records.sort(key=lambda r: float(r.get("created_at") or 0), reverse=True)
        return records[: max(1, min(int(limit or 200), 1000))]

    def stats(self) -> dict:
        records = self._all()
        up = sum(1 for r in records if r.get("vote") == "up")
        down = sum(1 for r in records if r.get("vote") == "down")
        by_reason: dict[str, int] = {}
        by_mode: dict[str, int] = {}
        for r in records:
            if r.get("vote") == "down" and r.get("reason"):
                by_reason[r["reason"]] = by_reason.get(r["reason"], 0) + 1
            mode = r.get("mode") or "qa"
            by_mode[mode] = by_mode.get(mode, 0) + 1
        recent = sorted(records, key=lambda r: float(r.get("created_at") or 0), reverse=True)[:10]
        return {
            "total": len(records),
            "up": up,
            "down": down,
            "positive_rate": round(up / (up + down), 3) if (up + down) else None,
            "by_reason": by_reason,
            "by_mode": by_mode,
            "recent": recent,
            "backend": self.backend,
        }
