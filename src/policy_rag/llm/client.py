import json
import re
from typing import Any

from openai import OpenAI

from policy_rag.config import Settings, get_settings
from policy_rag.observability import get_tracer


def _usage_dict(resp) -> dict[str, int] | None:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return None
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        if value is not None:
            out[key] = int(value)
    return out or None


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


class LLMClient:
    """OpenAI 兼容协议的模型客户端：chat / chat_json / embed。

    - chat / chat_json：自动带 max_tokens；支持 reasoning_effort（推理模型传 none 关闭思考）
      网关不认这些参数时自动降级重试（去掉 reasoning_effort、再去掉 response_format）
    - embed：由 EMBEDDING_PROVIDER 决定：local（本地模型）/ openai（API）/ none（不启用向量）
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._chat = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key or "sk-none",
        )
        self._embed = None
        self._local_embedder = None

    # ---------- chat ----------
    def _chat_completion(self, messages: list[dict], temperature: float, json_mode: bool = False):
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "temperature": temperature,
            "messages": messages,
            "max_tokens": self.settings.llm_max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        effort = (self.settings.llm_reasoning_effort or "").strip()
        if effort:
            kwargs["reasoning_effort"] = effort

        last: Exception | None = None
        try:
            return self._chat.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - OpenAI 兼容网关错误类型不稳定，按降级链重试
            last = exc
        # 降级 1：网关不认 reasoning_effort
        if "reasoning_effort" in kwargs:
            kwargs.pop("reasoning_effort")
            try:
                return self._chat.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                last = exc
        # 降级 2：网关不认 response_format
        if "response_format" in kwargs:
            kwargs.pop("response_format")
            try:
                return self._chat.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise last  # type: ignore[misc]

    def chat(self, system: str, user: str, temperature: float | None = None) -> str:
        temp = self.settings.llm_temperature if temperature is None else temperature
        with get_tracer().span(
            "llm.chat",
            as_type="generation",
            input={"system": system[:500], "user": user[:800]},
            metadata={"temperature": temp, "max_tokens": self.settings.llm_max_tokens},
            model=self.settings.llm_model,
        ) as span:
            resp = self._chat_completion(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temp,
            )
            text = (resp.choices[0].message.content or "").strip()
            span.update(output=text, usage_details=_usage_dict(resp))
            return text

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        tool_choice: str = "auto",
        temperature: float | None = None,
    ):
        """带 tools 的 Chat Completions 调用（Function Calling）；复用 reasoning_effort 降级逻辑。"""
        temp = self.settings.llm_temperature if temperature is None else temperature
        with get_tracer().span(
            "llm.chat_with_tools",
            as_type="generation",
            input={
                "messages": [
                    {"role": m.get("role"), "content": str(m.get("content") or "")[:800]}
                    for m in messages[-6:]
                ],
                "tool_names": [t.get("function", {}).get("name") for t in tools],
                "tool_choice": tool_choice,
            },
            metadata={"temperature": temp, "max_tokens": self.settings.llm_max_tokens},
            model=self.settings.llm_model,
        ) as span:
            kwargs: dict[str, Any] = {
                "model": self.settings.llm_model,
                "temperature": temp,
                "messages": messages,
                "tools": tools,
                "tool_choice": tool_choice,
                "max_tokens": self.settings.llm_max_tokens,
            }
            effort = (self.settings.llm_reasoning_effort or "").strip()
            if effort:
                kwargs["reasoning_effort"] = effort
            try:
                resp = self._chat.chat.completions.create(**kwargs)
            except ValueError:
                if "reasoning_effort" not in kwargs:
                    raise
                kwargs.pop("reasoning_effort")
                resp = self._chat.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            calls = [
                {"name": c.function.name, "arguments": c.function.arguments}
                for c in (getattr(msg, "tool_calls", None) or [])
            ]
            span.update(
                output={"content": (msg.content or "")[:1000], "tool_calls": calls},
                metadata={"finish_reason": resp.choices[0].finish_reason or ""},
                usage_details=_usage_dict(resp),
            )
            return resp

    def chat_stream(self, system: str, user: str, temperature: float | None = None):
        """逐 token 产出模型输出（OpenAI 兼容 stream=True），用于流式逐字回答。"""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "messages": messages,
            "max_tokens": self.settings.llm_max_tokens,
            "stream": True,
        }
        effort = (self.settings.llm_reasoning_effort or "").strip()
        if effort:
            kwargs["reasoning_effort"] = effort

        def _iter(k: dict[str, Any]):
            stream = self._chat.chat.completions.create(**k)
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield content

        parts: list[str] = []
        with get_tracer().span(
            "llm.chat_stream",
            as_type="generation",
            input={"system": system[:500], "user": user[:800]},
            metadata={
                "temperature": kwargs["temperature"],
                "max_tokens": self.settings.llm_max_tokens,
            },
            model=self.settings.llm_model,
        ) as span:
            started = False
            try:
                for tok in _iter(kwargs):
                    started = True
                    parts.append(tok)
                    yield tok
            except Exception:
                # 网关不认 reasoning_effort 时去掉重试（仅在尚未输出任何 token 时）
                if started or "reasoning_effort" not in kwargs:
                    raise
                kwargs.pop("reasoning_effort")
                for tok in _iter(kwargs):
                    parts.append(tok)
                    yield tok
            finally:
                span.update(output="".join(parts), metadata={"chars": sum(len(x) for x in parts)})

    def chat_json(self, system: str, user: str) -> dict[str, Any]:
        with get_tracer().span(
            "llm.chat_json",
            as_type="generation",
            input={"system": system[:500], "user": user[:800]},
            metadata={"temperature": self.settings.llm_temperature, "json_mode": True},
            model=self.settings.llm_model,
        ) as span:
            resp = self._chat_completion(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                self.settings.llm_temperature,
                json_mode=True,
            )
            content = resp.choices[0].message.content or "{}"
            try:
                data = _extract_json(content)
            except Exception:  # noqa: BLE001 - 网关 JSON 输出可能缺失/非法
                data = {}
            span.update(output=data, usage_details=_usage_dict(resp))
            return data

    # ---------- embedding ----------
    @property
    def embedding_enabled(self) -> bool:
        return self.settings.embedding_provider != "none"

    @property
    def embedding_dim(self) -> int:
        if self.settings.embedding_provider == "local":
            return self._local().dim
        return self.settings.embedding_dim

    def _local(self):
        if self._local_embedder is None:
            from policy_rag.embedding import LocalEmbedder

            self._local_embedder = LocalEmbedder(
                self.settings.local_embedding_model,
                self.settings.local_embedding_device,
                self.settings.local_embedding_source,
            )
        return self._local_embedder

    def _openai_embedder(self) -> OpenAI:
        if self._embed is None:
            self._embed = OpenAI(
                base_url=self.settings.embedding_base_url,
                api_key=self.settings.embedding_api_key or "sk-none",
            )
        return self._embed

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        client = self._openai_embedder()
        vectors: list[list[float]] = []
        batch = max(1, self.settings.embedding_batch_size)
        for i in range(0, len(texts), batch):
            chunk = texts[i : i + batch]
            try:
                resp = client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=chunk,
                    dimensions=self.settings.embedding_dim,
                )
            except Exception:  # noqa: BLE001 - 兼容接口可能不认 dimensions
                # 部分兼容接口不接受 dimensions 参数
                resp = client.embeddings.create(model=self.settings.embedding_model, input=chunk)
            data = sorted(resp.data, key=lambda d: d.index)
            vectors.extend([d.embedding for d in data])
        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        provider = (self.settings.embedding_provider or "local").strip().lower()
        if provider == "none":
            return []
        with get_tracer().span(
            "llm.embed",
            as_type="embedding",
            input={"count": len(texts), "preview": [t[:80] for t in texts[:3]]},
            metadata={"provider": provider},
            model=(self.settings.local_embedding_model if provider == "local" else self.settings.embedding_model),
        ) as span:
            if provider == "local":
                vectors = self._local().embed(texts)
            elif provider == "openai":
                vectors = self._embed_openai(texts)
            else:
                raise ValueError(f"未知 EMBEDDING_PROVIDER：{provider}（可选 local / openai / none）")
            span.update(output={"count": len(vectors), "dim": len(vectors[0]) if vectors else 0})
            return vectors

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        """检索查询 embedding：local（bge-zh-v1.5）加查询指令前缀；文档端仍用 embed() 不加。"""
        provider = (self.settings.embedding_provider or "local").strip().lower()
        if provider == "local":
            prefix = self.settings.local_embedding_query_prefix or ""
            with get_tracer().span(
                "llm.embed_query",
                as_type="embedding",
                input={"count": len(texts), "preview": [t[:80] for t in texts[:3]]},
                metadata={"provider": provider, "prefix": prefix[:60]},
                model=self.settings.local_embedding_model,
            ) as span:
                vectors = self._local().embed([prefix + t for t in texts])
                span.update(output={"count": len(vectors), "dim": len(vectors[0]) if vectors else 0})
                return vectors
        return self.embed(texts)
