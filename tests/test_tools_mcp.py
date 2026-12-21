"""Function Calling / MCP 最小实验单测：不依赖真实 LLM 与网络。"""

import json

import pytest

from policy_rag.tools import mcp_client
from policy_rag.tools.policy_tools import call_tool, detect_matter, list_materials, normalize_matter, search_policy
from policy_rag.tools.specs import openai_tools, tool_names
from policy_rag.tools.tool_loop import run_tool_loop

# ---------------- 工具实现 ----------------
def test_normalize_matter_aliases():
    assert normalize_matter("gongzufang") == "gongzufang"
    assert normalize_matter("公租房申请") == "gongzufang"
    assert normalize_matter("", "我想确认个体工商户信息") == "getihu"
    assert normalize_matter("", "两证整合怎么弄") == "getihu"
    assert normalize_matter("", "今天天气") is None


def test_policy_tools_happy_path():
    gz = json.loads(search_policy("公租房申请需要哪些材料"))
    assert gz["matter"] == "gongzufang" and gz["materials"] == ["承诺书", "身份证"]
    assert gz["hotline"] == "0519-12345" and gz["source"] == "公租房申请_详版"

    gh = json.loads(list_materials("getihu"))
    assert gh["materials"] == [] and "无需自备纸质材料" in gh["note"]
    assert json.loads(detect_matter("我想申请公租房"))["matter"] == "gongzufang"
    assert json.loads(detect_matter("你好"))["matter"] == "unknown"


def test_policy_tools_structured_errors():
    assert "error" in json.loads(search_policy("今天天气"))
    assert "error" in json.loads(list_materials("unknown"))
    assert "未知工具" in json.loads(call_tool("nope", {}))["error"]
    assert "不是合法 JSON" in json.loads(call_tool("list_materials", "{bad"))["error"]
    assert "参数不匹配" in json.loads(call_tool("list_materials", {"bad": 1}))["error"]


# ---------------- schema ----------------
def test_openai_tools_schema_generated_from_pydantic():
    tools = openai_tools()
    names = [t["function"]["name"] for t in tools]
    assert names == tool_names()
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    assert by_name["list_materials"]["parameters"]["properties"]["matter"]["enum"] == ["gongzufang", "getihu"]
    assert by_name["search_policy"]["parameters"]["required"] == ["query"]
    assert all(t["type"] == "function" and t["function"]["description"] for t in tools)


# ---------------- tool loop（假模型） ----------------
class _FnFunction:
    def __init__(self, name, arguments):
        self.name, self.arguments = name, arguments


class _Fn:
    """模拟 OpenAI 的 tool_call 对象：call.function.name / call.function.arguments。"""

    def __init__(self, name, arguments, cid="call_1"):
        self.id = cid
        self.function = _FnFunction(name, arguments)

    def model_dump(self):
        return {"id": self.id, "type": "function", "function": {"name": self.function.name, "arguments": self.function.arguments}}


class _Msg:
    def __init__(self, content="", calls=None):
        self.content, self.tool_calls = content, calls


class _Choice:
    def __init__(self, msg, finish):
        self.message, self.finish_reason = msg, finish


class _Resp:
    def __init__(self, msg, finish):
        self.choices = [_Choice(msg, finish)]


class FakeLLM:
    """第一次返回 tool_calls，第二次返回最终答案；记录每次请求的 tool_choice 与消息。"""

    def __init__(self, args='{"matter": "gongzufang"}'):
        self.args = args
        self.requests = []

    def chat_with_tools(self, messages, tools, tool_choice="auto", temperature=None):
        self.requests.append({"messages": [dict(m) for m in messages], "choice": tool_choice})
        if len(self.requests) == 1:
            return _Resp(_Msg("", [_Fn("list_materials", self.args)]), "tool_calls")
        tool_msg = [m for m in messages if m.get("role") == "tool"][-1]["content"]
        return _Resp(_Msg(f"根据工具结果：{tool_msg}", ""), "stop")


def test_tool_loop_calls_tool_then_answers():
    llm = FakeLLM()
    r = run_tool_loop("公租房需要什么材料？", llm=llm)
    assert r.rounds == 2 and r.finish_reason == "stop"
    assert [c.name for c in r.tool_calls] == ["list_materials"]
    assert r.tool_calls[0].ok is True and "承诺书" in r.tool_calls[0].result
    assert "承诺书" in r.answer
    # 首轮 required 强制取证，后续 auto 收尾
    assert [q["choice"] for q in llm.requests] == ["required", "auto"]
    # 回填了 assistant(tool_calls) + tool 消息
    roles = [m.get("role") for m in llm.requests[-1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]


def test_tool_loop_bad_json_args_reports_structured_error():
    llm = FakeLLM(args="{not json")
    r = run_tool_loop("公租房需要什么材料？", llm=llm)
    assert r.tool_calls[0].ok is False and "不是合法 JSON" in r.tool_calls[0].error


def test_tool_loop_max_rounds_guard():
    class AlwaysTool:
        def __init__(self):
            self.n = 0

        def chat_with_tools(self, messages, tools, tool_choice="auto", temperature=None):
            self.n += 1
            return _Resp(_Msg("", [_Fn("list_materials", '{"matter": "gongzufang"}', f"c{self.n}")]), "tool_calls")

    r = run_tool_loop("x", llm=AlwaysTool(), max_rounds=2)
    assert r.hit_max_rounds is True and r.rounds == 2 and "上限" in r.answer


# ---------------- MCP 往返（真实 stdio 子进程，不依赖 LLM） ----------------
@pytest.mark.parametrize(
    "tool,args,expect",
    [
        ("search_policy", {"query": "公租房申请需要哪些材料"}, "承诺书"),
        ("list_materials", {"matter": "getihu"}, "无需自备纸质材料"),
        ("get_service_info", {"matter": "gongzufang"}, "0519-12345"),
        ("detect_matter", {"text": "我想确认个体工商户信息"}, "getihu"),
    ],
)
def test_mcp_stdio_roundtrip(tool, args, expect):
    pytest.importorskip("mcp")
    out = mcp_client.call_tool_sync(tool, args)
    assert expect in out


def test_mcp_lists_all_tools():
    pytest.importorskip("mcp")
    tools = mcp_client.list_tools_sync()
    assert {t["name"] for t in tools} == set(tool_names())
    assert all(t["input_schema"].get("type") == "object" for t in tools)
