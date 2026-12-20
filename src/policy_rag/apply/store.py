"""边聊边办任务快照存储：Redis 优先（重启不丢、多 worker 共享），不可用退回进程内存。

- `policyrag:apply:{conversation_id}` STRING(JSON)：快照（status / matter_id / task / slots / plan / precheck_case_id）
- `policyrag:apply:idx` ZSET：score=updated_at → conversation_id（「我的办事」列表用，懒清理过期成员）
"""

import json
import threading
import time
from collections import OrderedDict

try:  # redis-py 未安装/未启动时退回内存
    import redis as redis_lib
except Exception:  # pragma: no cover
    redis_lib = None

KEY_PREFIX = "policyrag:apply:"
IDX_KEY = "policyrag:apply:idx"
MAX_MEMORY = 500


class ApplyStore:
    """按 conversation_id 保存任务快照；TTL 与对话历史一致（默认 7 天）。"""

    def __init__(self, redis_url: str | None = None, ttl_seconds: int = 7 * 24 * 3600):
        self.ttl = int(ttl_seconds)
        self._lock = threading.Lock()
        self._mem: OrderedDict[str, dict] = OrderedDict()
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

    def get(self, conversation_id: str | None) -> dict | None:
        if not conversation_id:
            return None
        if self._client is not None:
            try:
                raw = self._client.get(KEY_PREFIX + conversation_id)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        with self._lock:
            snap = self._mem.get(conversation_id)
            return json.loads(json.dumps(snap)) if snap else None

    def save(self, conversation_id: str | None, snapshot: dict) -> None:
        if not conversation_id:
            return
        data = dict(snapshot)
        data["updated_at"] = time.time()
        if self._client is not None:
            try:
                pipe = self._client.pipeline()
                pipe.set(KEY_PREFIX + conversation_id, json.dumps(data, ensure_ascii=False), ex=self.ttl)
                pipe.zadd(IDX_KEY, {conversation_id: data["updated_at"]})
                pipe.execute()
                return
            except Exception:
                pass
        with self._lock:
            self._mem[conversation_id] = data
            self._mem.move_to_end(conversation_id)
            while len(self._mem) > MAX_MEMORY:
                self._mem.popitem(last=False)

    def clear(self, conversation_id: str | None) -> None:
        if not conversation_id:
            return
        if self._client is not None:
            try:
                pipe = self._client.pipeline()
                pipe.delete(KEY_PREFIX + conversation_id)
                pipe.zrem(IDX_KEY, conversation_id)
                pipe.execute()
            except Exception:
                pass
        with self._lock:
            self._mem.pop(conversation_id, None)

    def list_snapshots(self, limit: int = 30) -> list[dict]:
        """按 updated_at 倒序返回任务快照（附 conversation_id）；过期成员懒清理。"""
        limit = max(1, min(int(limit or 30), 100))
        if self._client is not None:
            try:
                ids = self._client.zrevrange(IDX_KEY, 0, max(0, limit * 2 - 1))
                if not ids:
                    return []
                raw = self._client.mget([KEY_PREFIX + cid for cid in ids])
                out: list[dict] = []
                stale: list[str] = []
                for cid, r in zip(ids, raw):
                    if not r:
                        stale.append(cid)
                        continue
                    try:
                        snap = json.loads(r)
                    except Exception:
                        stale.append(cid)
                        continue
                    snap["conversation_id"] = cid
                    out.append(snap)
                if stale:
                    self._client.zrem(IDX_KEY, *stale)
                return out[:limit]
            except Exception:
                pass
        with self._lock:
            items = list(self._mem.items())[::-1][:limit]
            return [dict(v, conversation_id=k) for k, v in items]
