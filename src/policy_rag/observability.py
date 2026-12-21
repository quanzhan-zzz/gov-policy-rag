"""可观测性适配层：Langfuse（可选）+ 本地 JSONL trace 兜底。

设计目标：
- 业务代码只依赖 `get_tracer().trace()/span()/score()`，不直接依赖 Langfuse SDK；
- 没有 `LANGFUSE_PUBLIC_KEY/SECRET_KEY` 时自动走本地 JSONL（可在 CI/离线环境跑通与测试）；
- 配置并启用 Langfuse 时，用 OTel context 记录 root trace → graph/LLM/retriever 子 span → score；
- 所有 trace payload 统一脱敏/截断，禁止把 API key、confirm_token 等写入 trace；
- `ContextVar` 保证 FastAPI 请求、ThreadPoolExecutor 评测线程之间互不串 trace。
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any

_current_trace: ContextVar = ContextVar("policy_rag_trace", default=None)
_current_span_id: ContextVar[str | None] = ContextVar("policy_rag_span", default=None)

_SENSITIVE_KEYS = {
    "api_key",
    "secret_key",
    "public_key",
    "secret",
    "password",
    "authorization",
    "confirm_token",
    "token",
}
_UNSET = object()


def _iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=UTC).isoformat()


def _safe_call(fn: Callable, *args, **kwargs):
    """可观测性失败必须 fail-open：记录调用异常但不影响业务返回值。"""
    try:
        return fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 - 所有外部 trace 回调都走此兜底
        return None


def _sanitize(value: Any, *, depth: int = 0, max_str: int = 1200) -> Any:
    """递归截断与脱敏，保证 trace JSON 可序列化且不无限膨胀。"""
    if depth > 5:
        return "…"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= max_str else value[:max_str] + f"…(+{len(value) - max_str} chars)"
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if hasattr(value, "model_dump"):
        try:
            value = value.model_dump()
        except Exception:  # noqa: BLE001 - 仅用于 trace，失败降级为字符串
            return f"<{type(value).__name__}>"
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for i, (k, v) in enumerate(value.items()):
            if i >= 40:
                out["…"] = f"+{len(value) - i} keys"
                break
            key = str(k)
            if key.lower() in _SENSITIVE_KEYS:
                out[key] = "[REDACTED]"
            else:
                out[key] = _sanitize(v, depth=depth + 1, max_str=max_str)
        return out
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        out = [_sanitize(x, depth=depth + 1, max_str=max_str) for x in items[:16]]
        if len(items) > 16:
            out.append(f"…(+{len(items) - 16} items)")
        return out
    return _sanitize(str(value), depth=depth + 1, max_str=max_str)


class NullSpan:
    """无活动 trace 时的空 span，不产生任何副作用。"""

    def update(self, **kwargs) -> None:
        return None

    def score(self, *args, **kwargs) -> None:
        return None


class SpanHandle:
    def __init__(self, trace: TraceHandle, record: dict, client_span=None):
        self.trace = trace
        self.record = record
        self._client_span = client_span
        self._updated = False

    def update(
        self,
        *,
        output: Any = _UNSET,
        metadata: dict | None = None,
        level: str | None = None,
        status_message: str | None = None,
        usage_details: dict | None = None,
        model: str | None = None,
        model_parameters: dict | None = None,
    ) -> None:
        self._updated = True
        if output is not _UNSET:
            self.record["output"] = _sanitize(output)
        if metadata:
            self.record.setdefault("metadata", {}).update(_sanitize(metadata))
        if level:
            self.record["level"] = level
        if status_message:
            self.record["status_message"] = status_message
        if usage_details:
            self.record["usage_details"] = _sanitize(usage_details)
        if self._client_span is not None:
            kwargs: dict[str, Any] = {}
            if output is not _UNSET:
                kwargs["output"] = _sanitize(output)
            if metadata:
                kwargs["metadata"] = _sanitize(metadata)
            if level:
                kwargs["level"] = level
            if status_message:
                kwargs["status_message"] = status_message
            if usage_details:
                kwargs["usage_details"] = usage_details
            if model:
                kwargs["model"] = model
            if model_parameters:
                kwargs["model_parameters"] = model_parameters
            if kwargs:
                _safe_call(self._client_span.update, **kwargs)

    def score(self, name: str, value: float | str, *, comment: str = "", data_type: str | None = None) -> None:
        self.trace.score(name, value, comment=comment, data_type=data_type)


class TraceHandle:
    def __init__(self, tracer: Tracer, record: dict, client_root=None, exit_stack: ExitStack | None = None):
        self.tracer = tracer
        self.record = record
        self._client_root = client_root
        self._exit_stack = exit_stack

    @property
    def trace_id(self) -> str:
        return str(self.record.get("trace_id") or "")

    def set_output(self, output: Any) -> None:
        self.record["output"] = _sanitize(output)

    def update_metadata(self, metadata: dict) -> None:
        self.record.setdefault("metadata", {}).update(_sanitize(metadata))

    def score(self, name: str, value: float | str, *, comment: str = "", data_type: str | None = None) -> None:
        item = {
            "name": name,
            "value": value,
            "comment": comment,
            "data_type": data_type or ("NUMERIC" if isinstance(value, (int, float)) else "CATEGORICAL"),
            "timestamp": _iso(),
        }
        self.record.setdefault("scores", []).append(item)
        if self._client_root is not None:
            _safe_call(
                self._client_root.score_trace,
                name=name,
                value=value,
                comment=comment or None,
                data_type=item["data_type"],
            )

    @contextmanager
    def span(
        self,
        name: str,
        *,
        as_type: str = "span",
        input: Any = None,
        metadata: dict | None = None,
        model: str | None = None,
        version: str | None = None,
    ):
        obs_id = uuid.uuid4().hex[:16]
        started = time.time()
        record = {
            "observation_id": obs_id,
            "parent_id": _current_span_id.get(),
            "name": name,
            "type": as_type,
            "started_at": _iso(started),
            "input": _sanitize(input),
            "metadata": _sanitize(metadata or {}),
        }
        self.record.setdefault("observations", []).append(record)
        client_cm = None
        client_span = None
        if self.tracer.client is not None:
            kwargs: dict[str, Any] = {
                "name": name,
                "as_type": as_type,
                "input": _sanitize(input),
                "metadata": _sanitize(metadata or {}),
            }
            if model:
                kwargs["model"] = model
            if version:
                kwargs["version"] = version
            try:
                client_cm = self.tracer.client.start_as_current_observation(**kwargs)
                client_span = client_cm.__enter__()
            except Exception:  # noqa: BLE001 - trace 失败不打断业务
                client_cm = None
                client_span = None

        handle = SpanHandle(self, record, client_span=client_span)
        previous_span = _current_span_id.get()
        token = _current_span_id.set(obs_id)
        try:
            yield handle
        except Exception as exc:
            record["level"] = "ERROR"
            record["status_message"] = f"{type(exc).__name__}: {exc}"
            if client_span is not None:
                handle.update(level="ERROR", status_message=record["status_message"])
            raise
        finally:
            ended = time.time()
            record["ended_at"] = _iso(ended)
            record["latency_ms"] = round((ended - started) * 1000, 2)
            try:
                _current_span_id.reset(token)
            except ValueError:  # 同步流式生成器可能在不同 Context 里退出
                _current_span_id.set(previous_span)
            if client_cm is not None:
                _safe_call(client_cm.__exit__, None, None, None)


class _NullContext:
    def __enter__(self):
        return NullSpan()

    def __exit__(self, *args):
        return False


class Tracer:
    def __init__(self, settings, *, client=_UNSET, local_path: Path | str | None = None):
        self.settings = settings
        self.local_enabled = bool(getattr(settings, "trace_jsonl_enabled", True))
        self.local_path = Path(local_path or getattr(settings, "trace_jsonl_path", "data/traces/traces.jsonl"))
        self._write_lock = threading.Lock()
        self.langfuse_error = ""
        self.client = None
        if client is not _UNSET:
            self.client = client
        elif bool(getattr(settings, "langfuse_enabled", False)):
            self._init_langfuse()

    def _init_langfuse(self) -> None:
        pk = (getattr(self.settings, "langfuse_public_key", "") or "").strip()
        sk = (getattr(self.settings, "langfuse_secret_key", "") or "").strip()
        if not pk or not sk:
            self.langfuse_error = "missing LANGFUSE_PUBLIC_KEY/SECRET_KEY"
            return
        try:
            from langfuse import Langfuse

            self.client = Langfuse(
                public_key=pk,
                secret_key=sk,
                host=(getattr(self.settings, "langfuse_host", "") or "https://cloud.langfuse.com").strip(),
                environment=(getattr(self.settings, "langfuse_environment", "") or "local").strip(),
                release=(getattr(self.settings, "langfuse_release", "") or None),
                sample_rate=float(getattr(self.settings, "langfuse_sample_rate", 1.0) or 1.0),
            )
        except Exception as exc:  # noqa: BLE001 - 外部可观测性必须 fail-open
            self.client = None
            self.langfuse_error = f"{type(exc).__name__}: {exc}"

    @property
    def backend(self) -> str:
        if self.client is not None:
            return "langfuse"
        return "jsonl" if self.local_enabled else "disabled"

    def has_active_trace(self) -> bool:
        return _current_trace.get() is not None

    def span(self, name: str, **kwargs):
        trace = _current_trace.get()
        if trace is None:
            return _NullContext()
        return trace.span(name, **kwargs)

    def score(self, name: str, value: float | str, *, comment: str = "", data_type: str | None = None) -> None:
        trace = _current_trace.get()
        if trace is not None:
            trace.score(name, value, comment=comment, data_type=data_type)

    @contextmanager
    def use_trace(self, trace: TraceHandle | None):
        """在流式生成器每次 next() 前显式激活 trace（跨线程上下文也安全）。"""
        if trace is None:
            yield None
            return
        previous_trace = _current_trace.get()
        previous_span = _current_span_id.get()
        trace_token = _current_trace.set(trace)
        span_token = _current_span_id.set(None)
        try:
            yield trace
        finally:
            try:
                _current_span_id.reset(span_token)
            except ValueError:
                _current_span_id.set(previous_span)
            try:
                _current_trace.reset(trace_token)
            except ValueError:
                _current_trace.set(previous_trace)

    def score_trace(
        self,
        trace_id: str,
        name: str,
        value: float | str,
        *,
        comment: str = "",
        data_type: str | None = None,
    ) -> None:
        """给一个已完成的历史 trace 补分数（例如用户反馈 / 人工复核）。"""
        if not trace_id:
            return
        dtype = data_type or ("NUMERIC" if isinstance(value, (int, float)) else "CATEGORICAL")
        if self.client is not None:
            _safe_call(
                self.client.create_score,
                trace_id=trace_id,
                name=name,
                value=value,
                data_type=dtype,
                comment=comment or None,
            )
        if self.local_enabled:
            self._write_local(
                {
                    "kind": "score",
                    "trace_id": trace_id,
                    "name": name,
                    "value": value,
                    "data_type": dtype,
                    "comment": comment,
                    "timestamp": _iso(),
                }
            )

    def _write_local(self, record: dict) -> None:
        if not self.local_enabled:
            return

        def write() -> None:
            self.local_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(_sanitize(record), ensure_ascii=False)
            with self._write_lock, self.local_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

        _safe_call(write)

    @contextmanager
    def trace(
        self,
        name: str,
        *,
        input: Any = None,
        session_id: str | None = None,
        user_id: str | None = None,
        metadata: dict | None = None,
        tags: list[str] | None = None,
        version: str | None = None,
    ):
        started = time.time()
        record: dict[str, Any] = {
            "trace_id": uuid.uuid4().hex,
            "name": name,
            "started_at": _iso(started),
            "session_id": session_id,
            "user_id": user_id,
            "tags": tags or [],
            "metadata": _sanitize(metadata or {}),
            "input": _sanitize(input),
            "observations": [],
            "scores": [],
            "status": "ok",
        }
        exit_stack = ExitStack()
        client_root = None
        if self.client is not None:
            try:
                client_root = exit_stack.enter_context(
                    self.client.start_as_current_observation(
                        name=name,
                        as_type="chain",
                        input=_sanitize(input),
                        metadata=_sanitize(metadata or {}),
                        version=version,
                    )
                )
                from langfuse import propagate_attributes

                exit_stack.enter_context(
                    propagate_attributes(
                        user_id=user_id,
                        session_id=session_id,
                        metadata=_sanitize(metadata or {}),
                        tags=tags,
                        trace_name=name,
                        environment=(getattr(self.settings, "langfuse_environment", "") or "local").strip(),
                    )
                )
                if getattr(client_root, "trace_id", None):
                    record["trace_id"] = client_root.trace_id
            except Exception as exc:  # noqa: BLE001 - 上报初始化失败降级本地 JSONL
                self.langfuse_error = f"{type(exc).__name__}: {exc}"
                client_root = None
                exit_stack.close()
                exit_stack = ExitStack()

        handle = TraceHandle(self, record, client_root=client_root, exit_stack=exit_stack)
        previous_trace = _current_trace.get()
        previous_span = _current_span_id.get()
        trace_token = _current_trace.set(handle)
        span_token = _current_span_id.set(None)
        try:
            yield handle
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ended = time.time()
            record["ended_at"] = _iso(ended)
            record["latency_ms"] = round((ended - started) * 1000, 2)
            if client_root is not None:
                kwargs: dict[str, Any] = {}
                if "output" in record:
                    kwargs["output"] = _sanitize(record["output"])
                if record["status"] == "error":
                    kwargs["level"] = "ERROR"
                    kwargs["status_message"] = record.get("error", "")
                if kwargs:
                    _safe_call(client_root.update, **kwargs)
            try:
                _current_span_id.reset(span_token)
            except ValueError:  # 流式生成器跨 Context 退出
                _current_span_id.set(previous_span)
            try:
                _current_trace.reset(trace_token)
            except ValueError:
                _current_trace.set(previous_trace)
            _safe_call(exit_stack.close)
            self._write_local(record)

    def flush(self) -> None:
        if self.client is not None:
            _safe_call(self.client.flush)


_TRACER: Tracer | None = None
_TRACER_LOCK = threading.Lock()


def get_tracer() -> Tracer:
    global _TRACER
    if _TRACER is None:
        with _TRACER_LOCK:
            if _TRACER is None:
                from policy_rag.config import get_settings

                _TRACER = Tracer(get_settings())
    return _TRACER


def reset_tracer(tracer: Tracer | None = None) -> None:
    """测试/脚本切换 tracing 配置。"""
    global _TRACER
    _TRACER = tracer


def _compact_node_output(name: str, out: dict) -> dict:
    if not isinstance(out, dict):
        return {"value": out}
    if name in {"rag.retrieve", "rag.grade"}:
        key = "candidates" if name == "rag.retrieve" else "reranked"
        chunks = out.get(key) or []
        return {
            "count": len(chunks),
            key: [
                {
                    "chunk_id": getattr(c, "chunk_id", ""),
                    "score": round(float(getattr(c, "score", 0) or 0), 4),
                    "rerank_score": getattr(c, "rerank_score", None),
                }
                for c in chunks[:10]
            ],
        }
    if name == "rag.generate":
        return {
            "answer_chars": len(out.get("answer") or ""),
            "citations": len(out.get("citations") or []),
        }
    if name == "rag.normalize":
        return {"intent": out.get("intent"), "filters": out.get("filters")}
    if name == "rag.rewrite":
        return {"rewritten_queries": out.get("rewritten_queries") or []}
    if name == "rag.verify":
        return {"grounded": out.get("grounded"), "confidence": out.get("confidence")}
    return _sanitize(out)


def wrap_graph_node(name: str, fn: Callable):
    """包装 LangGraph 节点，自动在活跃 trace 内创建 child span；无 trace 时零开销直通。"""

    @wraps(fn)
    def wrapped(state):
        tracer = get_tracer()
        if not tracer.has_active_trace():
            return fn(state)
        state = state or {}
        node_input = {
            "question": str(state.get("question") or "")[:200],
            "intent": state.get("intent") or "",
            "expand_retry": state.get("expand_retry", 0),
            "verify_retry": state.get("verify_retry", 0),
        }
        with tracer.span(
            name,
            as_type="chain",
            input=node_input,
            metadata={"node": name},
        ) as span:
            out = fn(state)
            if isinstance(out, dict):
                span.update(output=_compact_node_output(name, out))
            else:
                span.update(output=out)
            return out

    return wrapped
