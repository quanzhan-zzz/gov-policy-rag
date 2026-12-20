"""边聊边办任务快照存储：Redis 优先（重启不丢、多 worker 共享），不可用退回进程内存。"""

import json
import threading
import time
from collections import OrderedDict

try:  # redis-py 未安装/未启动时退回内存
    import redis as redis_lib
except Exception:  # pragma: no cover
    redis_lib = None

KEY_PREFIX = "policyrag:apply:"
MAX_MEMORY = 500


class ApplyStore:
    """按 conversation_id 保存 {status, slots, plan, updated_at}；TTL 与对话历史一致（默认 7 天）。"""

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
                self._client.set(
                    KEY_PREFIX + conversation_id, json.dumps(data, ensure_ascii=False), ex=self.ttl
                )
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
                self._client.delete(KEY_PREFIX + conversation_id)
            except Exception:
                pass
        with self._lock:
            self._mem.pop(conversation_id, None)
