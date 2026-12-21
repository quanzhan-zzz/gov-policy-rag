"""OpenAI 兼容 Function Calling tool loop（最小实验）。

流程：模型 → `tool_calls` → 参数校验 → 执行工具 → `role=tool` 回填 → 直到模型给最终答案。

实测结论（本项目网关 `hy4flash-free`）：
- `tool_choice="auto"` 时模型**不返回 tool_calls，直接编造答案**；
- `tool_choice="required"` 能强制第一轮调用工具，之后再切回 `auto` 让模型收尾。
因此默认策略：`tool_choice="required"`（第一轮）+ `"auto"`（后续），可用 `force_first_call=False` 关闭。
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any

from policy_rag.llm.client import LLMClient
from policy_rag.tools.policy_tools import call_tool
from policy_rag.tools.specs import openai_tools

DEFAULT_SYSTEM = """你是政务政策助手。必须调用工具获取事实，再仅依据工具结果回答，不要编造。
规则：
1. 回答中不要出现工具名或 JSON；
2. 工具返回 error 时，修正参数重试一次，仍失败就说明无法查询；
3. 涉及材料、时限、地点、电话必须与工具结果一致；
4. 问题与政务政策无关（如天气、闲聊）或工具返回 error 时，直接说明无法回答并说明你只处理公租房申请 / 个体工商户信息确认，不要编造，也不要反复调用工具。"""


@dataclass
class ToolCallRecord:
    round: int
    name: str
    arguments: Any
    ok: bool
    result: str
    error: str = ""


@dataclass
class ToolLoopResult:
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    rounds: int = 0
    latency_ms: float = 0.0
    finish_reason: str = ""
    hit_max_rounds: bool = False

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "tool_calls": [r.__dict__ for r in self.tool_calls],
            "rounds": self.rounds,
            "latency_ms": round(self.latency_ms, 1),
            "finish_reason": self.finish_reason,
            "hit_max_rounds": self.hit_max_rounds,
        }


def _parse_args(raw: str | None) -> tuple[dict | None, str]:
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        return None, f"arguments 不是合法 JSON：{exc.msg}"
    if not isinstance(args, dict):
        return None, "arguments 必须是 JSON object"
    return args, ""


def run_tool_loop(
    question: str,
    llm: LLMClient | None = None,
    system: str = DEFAULT_SYSTEM,
    max_rounds: int = 4,
    force_first_call: bool = True,
    executor=call_tool,
    tools: list[dict] | None = None,
) -> ToolLoopResult:
    """跑一次 tool loop。`executor(name, args)` 可替换（例如换成 MCP client）。"""
    llm = llm or LLMClient()
    tools = tools or openai_tools()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    records: list[ToolCallRecord] = []
    t0 = time.perf_counter()
    answer = ""
    finish = ""
    hit_max = False

    for rnd in range(max_rounds):
        # 第一轮强制调用工具（实测 auto 会跳过工具直接编造），之后交给模型决定是否收尾
        choice: str = "required" if (force_first_call and rnd == 0) else "auto"
        try:
            resp = llm.chat_with_tools(messages, tools=tools, tool_choice=choice)
        except TypeError:
            # 测试替身只实现 chat() 的兜底
            return ToolLoopResult(answer=str(llm.chat(system, question)), rounds=rnd + 1)
        msg = resp.choices[0].message
        finish = resp.choices[0].finish_reason or ""
        calls = list(getattr(msg, "tool_calls", None) or [])
        if not calls:
            answer = (msg.content or "").strip()
            return ToolLoopResult(
                answer=answer,
                tool_calls=records,
                rounds=rnd + 1,
                latency_ms=(time.perf_counter() - t0) * 1000,
                finish_reason=finish,
            )
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [c.model_dump() for c in calls],
            }
        )
        for call in calls:
            name = call.function.name
            args, err = _parse_args(call.function.arguments)
            if err:
                result = json.dumps({"error": err}, ensure_ascii=False)
                records.append(ToolCallRecord(rnd, name, call.function.arguments, False, result, err))
            else:
                result = executor(name, args)
                try:
                    payload = json.loads(result)
                    ok = not (isinstance(payload, dict) and payload.get("error"))
                    err = str(payload.get("error", "")) if isinstance(payload, dict) else ""
                except Exception:
                    ok, err = True, ""
                records.append(ToolCallRecord(rnd, name, args, ok, result, err))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    hit_max = True
    answer = "工具调用次数达到上限，未能完成回答。请缩小问题范围后重试。"
    return ToolLoopResult(
        answer=answer,
        tool_calls=records,
        rounds=max_rounds,
        latency_ms=(time.perf_counter() - t0) * 1000,
        finish_reason=finish,
        hit_max_rounds=hit_max,
    )
