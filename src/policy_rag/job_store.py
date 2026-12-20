import json
import threading
import time
from collections import OrderedDict

try:
    import redis as redis_lib
except Exception:  # pragma: no cover
    redis_lib = None

KEY_PREFIX = "policyrag:job:"
DEFAULT_TTL = 24 * 3600
KEEP_JOBS = 300
_STR_FIELDS = ("job_id", "filename", "doc_id", "status", "message", "error", "created_at")


def _normalize(raw: dict) -> dict:
    """把 Redis hash / 内存 dict 统一成接口返回结构。"""
    result = raw.get("result")
    if isinstance(result, str):
        try:
            result = json.loads(result) if result else None
        except Exception:
            result = None
    try:
        progress = int(float(raw.get("progress") or 0))
    except Exception:
        progress = 0
    try:
        created_at = float(raw.get("created_at") or 0)
    except Exception:
        created_at = 0.0
    return {
        "job_id": str(raw.get("job_id") or ""),
        "filename": str(raw.get("filename") or ""),
        "doc_id": str(raw.get("doc_id") or ""),
        "status": str(raw.get("status") or "queued"),
        "progress": progress,
        "message": str(raw.get("message") or ""),
        "result": result if isinstance(result, dict) else None,
        "error": (str(raw.get("error")) if raw.get("error") else None),
        "created_at": created_at,
    }


class JobStore:
    """上传任务状态：Redis hash（TTL 24h，多 worker 可共享），不可用时退回内存。"""

    def __init__(
        self,
        redis_url: str | None = None,
        ttl_seconds: int = DEFAULT_TTL,
        use_redis: bool = True,
    ):
        self.ttl = int(ttl_seconds)
        self._lock = threading.Lock()
        self._mem: OrderedDict[str, dict] = OrderedDict()
        self._client = None
        if use_redis and redis_lib is not None and redis_url:
            try:
                client = redis_lib.Redis.from_url(
                    redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=2.0,
                )
                client.ping()
                self._client = client
            except Exception:
                self._client = None

    @property
    def backend(self) -> str:
        return "redis" if self._client is not None else "memory"

    def create(self, job_id: str, fields: dict) -> None:
        data = dict(fields)
        data["job_id"] = job_id
        data.setdefault("created_at", time.time())
        data.setdefault("status", "queued")
        data.setdefault("progress", 0)
        data.setdefault("message", "排队中…")
        data.setdefault("result", None)
        data.setdefault("error", None)
        if self._client is not None:
            try:
                payload = {}
                for k, v in data.items():
                    if k == "result":
                        payload[k] = json.dumps(v, ensure_ascii=False) if v is not None else ""
                    elif k == "error":
                        payload[k] = str(v) if v else ""
                    elif v is None:
                        payload[k] = ""
                    else:
                        payload[k] = str(v)
                key = KEY_PREFIX + job_id
                pipe = self._client.pipeline()
                pipe.hset(key, mapping=payload)
                pipe.expire(key, self.ttl)
                pipe.execute()
                return
            except Exception:
                pass
        with self._lock:
            self._mem[job_id] = dict(data)
            self._mem.move_to_end(job_id)
            while len(self._mem) > KEEP_JOBS:
                self._mem.popitem(last=False)

    def update(self, job_id: str, **fields) -> None:
        if self._client is not None:
            try:
                payload = {}
                for k, v in fields.items():
                    if k == "result":
                        payload[k] = json.dumps(v, ensure_ascii=False) if v is not None else ""
                    elif k == "error":
                        payload[k] = str(v) if v else ""
                    elif v is None:
                        payload[k] = ""
                    else:
                        payload[k] = str(v)
                if payload:
                    key = KEY_PREFIX + job_id
                    pipe = self._client.pipeline()
                    pipe.hset(key, mapping=payload)
                    pipe.expire(key, self.ttl)
                    pipe.execute()
                return
            except Exception:
                pass
        with self._lock:
            job = self._mem.get(job_id)
            if job is not None:
                job.update(fields)

    def get(self, job_id: str) -> dict | None:
        if self._client is not None:
            try:
                raw = self._client.hgetall(KEY_PREFIX + job_id)
                if raw:
                    return _normalize(raw)
                return None
            except Exception:
                pass
        with self._lock:
            job = self._mem.get(job_id)
            return _normalize(dict(job)) if job else None
