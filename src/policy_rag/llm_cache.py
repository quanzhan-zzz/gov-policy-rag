import hashlib
import json
import threading
import time
from collections import OrderedDict

try:
    import redis as redis_lib
except Exception:  # pragma: no cover
    redis_lib = None

KEY_PREFIX = "policyrag:llmcache:"


def cache_key(namespace: str, text: str) -> str:
    return KEY_PREFIX + namespace + ":" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


class LLMCache:
    """normalize / rewrite 的 LLM JSON 输出缓存：Redis 优先（跨重启/多 worker 共享），不可用退回内存 TTL。

    key = sha256(namespace + prompt 输入文本)，namespace 里带版本号（改 prompt 时改版本即可失效）。
    """

    def __init__(self, redis_url: str | None = None, ttl_seconds: int = 86400, use_redis: bool = True):
        self.ttl = int(ttl_seconds)
        self._mem: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()
        self._client = None
        if use_redis and redis_lib is not None and redis_url:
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

    def get(self, key: str) -> dict | None:
        if self._client is not None:
            try:
                raw = self._client.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        with self._lock:
            item = self._mem.get(key)
            if not item:
                return None
            ts, val = item
            if time.time() - ts > self.ttl:
                self._mem.pop(key, None)
                return None
            self._mem.move_to_end(key)
            return val

    def set(self, key: str, value: dict) -> None:
        if not value:
            return
        if self._client is not None:
            try:
                self._client.set(key, json.dumps(value, ensure_ascii=False), ex=self.ttl)
                return
            except Exception:
                pass
        with self._lock:
            self._mem[key] = (time.time(), value)
            self._mem.move_to_end(key)
            while len(self._mem) > 1000:
                self._mem.popitem(last=False)
