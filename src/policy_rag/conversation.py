import json
import threading
import time
import uuid
from collections import OrderedDict

try:  # redis-py 未安装/未启动时退回内存
    import redis as redis_lib
except Exception:  # pragma: no cover
    redis_lib = None

MAX_CONVERSATIONS = 500
MAX_TURNS = 6            # 追问改写用的短历史：只留最近 6 轮（question + answer 摘要）
MAX_FULL_TURNS = 200     # 界面展示用的完整历史：一次会话最多保留 200 轮
MAX_ANSWER_CHARS = 400

KEY_PREFIX = "policyrag:conv:"           # LIST：短历史（追问上下文）
FULL_PREFIX = "policyrag:convfull:"      # LIST：完整轮次（含引用等，给历史界面用）
META_PREFIX = "policyrag:convmeta:"      # HASH：title / created_at / updated_at / turns
INDEX_KEY = "policyrag:convidx"          # ZSET：updated_at → conversation_id（会话列表）


class ConversationStore:
    """会话存储：优先 Redis（重启不丢、多 worker 共享），不可用时退回进程内存。

    Redis 结构（TTL 默认 7 天）：
      - policyrag:conv:{id}       LIST  短历史 JSON {"question","answer"}，LTRIM 最近 6 条 —— 只给追问改写用
      - policyrag:convfull:{id}   LIST  完整轮次 JSON（question + 回答 + 引用 + 意图等）—— 给历史界面用
      - policyrag:convmeta:{id}   HASH  title / created_at / updated_at / turns
      - policyrag:convidx         ZSET  score=updated_at，用于按时间倒序列出会话
    """

    def __init__(
        self,
        redis_url: str | None = None,
        ttl_seconds: int = 7 * 24 * 3600,
        use_redis: bool = True,
    ):
        self.ttl = int(ttl_seconds)
        self._lock = threading.Lock()
        self._mem: OrderedDict[str, list[dict]] = OrderedDict()        # 短历史
        self._mem_full: OrderedDict[str, list[dict]] = OrderedDict()   # 完整轮次
        self._mem_meta: OrderedDict[str, dict] = OrderedDict()         # 会话元数据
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

    def status(self) -> str:
        """ok=Redis 可用；down=配置了 Redis 但连不上；memory=内存模式。"""
        if self._client is None:
            return "memory"
        try:
            return "ok" if self._client.ping() else "down"
        except Exception:
            return "down"

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    # ---------------- 短历史（追问上下文） ----------------
    def get_history(self, conversation_id: str | None, exclude_last: bool = False) -> list[dict]:
        """最近 6 轮短历史；exclude_last=True 时去掉最后一轮（重答时避免用旧回答影响上下文）。"""
        if not conversation_id:
            return []
        if self._client is not None:
            try:
                start = -(MAX_TURNS + (1 if exclude_last else 0))
                raw = self._client.lrange(KEY_PREFIX + conversation_id, start, -1)
                out: list[dict] = []
                for item in raw:
                    try:
                        out.append(json.loads(item))
                    except Exception:
                        continue
                if exclude_last and out:
                    out = out[:-1]
                return out
            except Exception:
                pass
        with self._lock:
            turns = self._mem.get(conversation_id, [])
            if exclude_last:
                turns = turns[:-1]
            return [dict(t) for t in turns]

    # ---------------- 追加一轮（短历史 + 完整历史 + 元数据 + 索引） ----------------
    def append(
        self,
        conversation_id: str | None,
        question: str,
        answer: str,
        payload: dict | None = None,
    ) -> None:
        if not conversation_id:
            return
        q = (question or "").strip()
        short_turn = {"question": q[:300], "answer": (answer or "").strip()[:MAX_ANSWER_CHARS]}

        full = dict(payload or {})
        full["question"] = q
        full.setdefault("answer", (answer or "").strip())
        now = time.time()
        full["created_at"] = now
        title = (q or "新对话").replace("\n", " ")[:40]

        if self._client is not None:
            try:
                short_key = KEY_PREFIX + conversation_id
                full_key = FULL_PREFIX + conversation_id
                meta_key = META_PREFIX + conversation_id
                pipe = self._client.pipeline()
                pipe.rpush(short_key, json.dumps(short_turn, ensure_ascii=False))
                pipe.ltrim(short_key, -MAX_TURNS, -1)
                pipe.expire(short_key, self.ttl)
                pipe.rpush(full_key, json.dumps(full, ensure_ascii=False))
                pipe.ltrim(full_key, -MAX_FULL_TURNS, -1)
                pipe.expire(full_key, self.ttl)
                pipe.hsetnx(meta_key, "title", title)
                pipe.hsetnx(meta_key, "created_at", str(now))
                pipe.hincrby(meta_key, "turns", 1)
                pipe.hset(meta_key, "updated_at", str(now))
                pipe.expire(meta_key, self.ttl)
                pipe.zadd(INDEX_KEY, {conversation_id: now})
                pipe.execute()
                return
            except Exception:
                pass  # Redis 抖动时退回内存兜底

        with self._lock:
            turns = self._mem.setdefault(conversation_id, [])
            turns.append(short_turn)
            self._mem[conversation_id] = turns[-MAX_TURNS:]
            self._mem.move_to_end(conversation_id)
            while len(self._mem) > MAX_CONVERSATIONS:
                self._mem.popitem(last=False)

            fulls = self._mem_full.setdefault(conversation_id, [])
            fulls.append(full)
            self._mem_full[conversation_id] = fulls[-MAX_FULL_TURNS:]
            self._mem_full.move_to_end(conversation_id)

            meta = self._mem_meta.get(conversation_id)
            if meta is None:
                meta = {"title": title, "created_at": now, "turns": 0}
                self._mem_meta[conversation_id] = meta
            meta["turns"] = int(meta.get("turns", 0)) + 1
            meta["updated_at"] = now
            self._mem_meta.move_to_end(conversation_id)
            while len(self._mem_meta) > MAX_CONVERSATIONS:
                old, _ = self._mem_meta.popitem(last=False)
                self._mem.pop(old, None)
                self._mem_full.pop(old, None)

    # ---------------- 重答：原地替换最后一轮（不新增轮次） ----------------
    def replace_last(
        self,
        conversation_id: str | None,
        question: str,
        answer: str,
        payload: dict | None = None,
    ) -> bool:
        """把最后一轮的回答替换为新生成的结果（短历史 + 完整轮次 + updated_at）；会话不存在返回 False。"""
        if not conversation_id:
            return False
        q = (question or "").strip()
        short_turn = {"question": q[:300], "answer": (answer or "").strip()[:MAX_ANSWER_CHARS]}
        full = dict(payload or {})
        full["question"] = q
        full["answer"] = (answer or "").strip()
        now = time.time()
        full["created_at"] = now
        if self._client is not None:
            try:
                full_key = FULL_PREFIX + conversation_id
                short_key = KEY_PREFIX + conversation_id
                meta_key = META_PREFIX + conversation_id
                if int(self._client.llen(full_key)) == 0:
                    return False
                short_len = int(self._client.llen(short_key))
                pipe = self._client.pipeline()
                pipe.lset(full_key, -1, json.dumps(full, ensure_ascii=False))
                if short_len > 0:
                    pipe.lset(short_key, -1, json.dumps(short_turn, ensure_ascii=False))
                else:
                    pipe.rpush(short_key, json.dumps(short_turn, ensure_ascii=False))
                pipe.expire(full_key, self.ttl)
                pipe.expire(short_key, self.ttl)
                pipe.hset(meta_key, "updated_at", str(now))
                pipe.expire(meta_key, self.ttl)
                pipe.zadd(INDEX_KEY, {conversation_id: now})
                pipe.execute()
                return True
            except Exception:
                pass
        with self._lock:
            fulls = self._mem_full.get(conversation_id)
            if not fulls:
                return False
            fulls[-1] = full
            turns = self._mem.get(conversation_id)
            if turns:
                turns[-1] = short_turn
            meta = self._mem_meta.get(conversation_id)
            if meta is not None:
                meta["updated_at"] = now
            self._mem_full.move_to_end(conversation_id)
            if meta is not None:
                self._mem_meta.move_to_end(conversation_id)
            return True

    # ---------------- 会话列表（按更新时间倒序） ----------------
    def list_conversations(self, limit: int = 30) -> list[dict]:
        limit = max(1, min(int(limit or 30), 100))
        if self._client is not None:
            try:
                ids = self._client.zrevrange(INDEX_KEY, 0, max(0, limit * 2 - 1))
                if not ids:
                    return []
                pipe = self._client.pipeline()
                for cid in ids:
                    pipe.hgetall(META_PREFIX + cid)
                metas = pipe.execute()
                out: list[dict] = []
                stale: list[str] = []
                for cid, m in zip(ids, metas):
                    if not m:
                        stale.append(cid)
                        continue
                    out.append(
                        {
                            "conversation_id": cid,
                            "title": m.get("title") or "新对话",
                            "created_at": float(m.get("created_at") or 0),
                            "updated_at": float(m.get("updated_at") or 0),
                            "turns": int(m.get("turns") or 0),
                        }
                    )
                if stale:
                    self._client.zrem(INDEX_KEY, *stale)
                out.sort(key=lambda x: x["updated_at"], reverse=True)
                return out[:limit]
            except Exception:
                pass
        with self._lock:
            items = [
                {
                    "conversation_id": cid,
                    "title": meta.get("title") or "新对话",
                    "created_at": float(meta.get("created_at") or 0),
                    "updated_at": float(meta.get("updated_at") or 0),
                    "turns": int(meta.get("turns") or 0),
                }
                for cid, meta in self._mem_meta.items()
            ]
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items[:limit]

    # ---------------- 会话详情（完整轮次） ----------------
    def get_conversation(self, conversation_id: str | None) -> dict | None:
        if not conversation_id:
            return None
        if self._client is not None:
            try:
                meta = self._client.hgetall(META_PREFIX + conversation_id)
                if not meta:
                    return None
                raw = self._client.lrange(FULL_PREFIX + conversation_id, 0, -1)
                messages: list[dict] = []
                for item in raw:
                    try:
                        messages.append(json.loads(item))
                    except Exception:
                        continue
                return {
                    "conversation_id": conversation_id,
                    "title": meta.get("title") or "新对话",
                    "created_at": float(meta.get("created_at") or 0),
                    "updated_at": float(meta.get("updated_at") or 0),
                    "messages": messages,
                }
            except Exception:
                pass
        with self._lock:
            meta = self._mem_meta.get(conversation_id)
            if meta is None:
                return None
            return {
                "conversation_id": conversation_id,
                "title": meta.get("title") or "新对话",
                "created_at": float(meta.get("created_at") or 0),
                "updated_at": float(meta.get("updated_at") or 0),
                "messages": [dict(m) for m in self._mem_full.get(conversation_id, [])],
            }

    # ---------------- 删除 / 清空 ----------------
    def delete_conversation(self, conversation_id: str | None) -> bool:
        if not conversation_id:
            return False
        existed = False
        if self._client is not None:
            try:
                existed = bool(
                    self._client.exists(META_PREFIX + conversation_id, FULL_PREFIX + conversation_id)
                )
                self._client.delete(
                    KEY_PREFIX + conversation_id,
                    FULL_PREFIX + conversation_id,
                    META_PREFIX + conversation_id,
                )
                self._client.zrem(INDEX_KEY, conversation_id)
                if existed:
                    return True
            except Exception:
                pass
        with self._lock:
            had = conversation_id in self._mem_meta or conversation_id in self._mem
            self._mem.pop(conversation_id, None)
            self._mem_full.pop(conversation_id, None)
            self._mem_meta.pop(conversation_id, None)
        return bool(had or existed)

    def clear(self, conversation_id: str | None) -> None:
        """清空某个会话（短历史 + 完整历史 + 元数据 + 索引）。"""
        self.delete_conversation(conversation_id)
