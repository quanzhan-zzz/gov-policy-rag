"""Function Calling / MCP 最小实验单测：不依赖真实 LLM 与网络。"""

import asyncio
import json

import pytest

from policy_rag.models import Chunk, DocMeta
from policy_rag.tools import mcp_client
from policy_rag.tools.policy_tools import (
    TOOL_REGISTRY,
    DraftStore,
    call_tool,
    configure_retriever,
    confirm_checklist_draft,
    create_checklist_draft,
    detect_matter,
    list_checklist_drafts,
    list_materials,
    normalize_matter,
    reset_drafts_for_tests,
    search_policy,
)
from policy_rag.tools.specs import openai_tools, tool_names
from policy_rag.tools.tool_loop import run_tool_loop


@pytest.fixture(autouse=True)
def _reset_tool_state():
    reset_drafts_for_tests()
    configure_retriever(None)
    yield
    reset_drafts_for_tests()
    configure_retriever(None)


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
    assert gz["engine"] == "static_policy_db"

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


def test_search_policy_uses_injected_hybrid_retriever():
    class FakeRetriever:
        def __init__(self):
            self.calls = []

        def retrieve(self, queries, top_k=None, rerank_query=None):
            self.calls.append((queries, top_k, rerank_query))
            return [
                Chunk(
                    chunk_id="gz-chunk-01",
                    doc_id="gongzufang-detail",
                    section="办理材料",
                    text="申请人需提交承诺书与身份证。",
                    meta=DocMeta(doc_id="gongzufang-detail", title="公租房申请"),
                    score=0.42,
                    rerank_score=0.91,
                )
            ]

    retriever = FakeRetriever()
    configure_retriever(retriever)
    payload = json.loads(search_policy("公租房申请需要哪些材料", matter="gongzufang"))
    assert retriever.calls == [(["公租房申请需要哪些材料"], 5, "公租房申请需要哪些材料")]
    assert payload["engine"] == "hybrid_bm25_vector_rerank"
    assert payload["matter"] == "gongzufang"
    assert payload["results"][0] == {
        "ref": 1,
        "chunk_id": "gz-chunk-01",
        "doc_id": "gongzufang-detail",
        "title": "公租房申请",
        "section": "办理材料",
        "score": 0.91,
        "text": "申请人需提交承诺书与身份证。",
    }


def test_search_policy_hybrid_empty_and_error_are_structured():
    class EmptyRetriever:
        def retrieve(self, queries, top_k=None, rerank_query=None):
            return []

    configure_retriever(EmptyRetriever())
    empty = json.loads(search_policy("未收录的问题"))
    assert empty["results"] == [] and "不要编造" in empty["note"]
    assert empty["engine"] == "hybrid_bm25_vector_rerank"

    class BoomRetriever:
        def retrieve(self, queries, top_k=None, rerank_query=None):
            raise RuntimeError("pgvector down")

    configure_retriever(BoomRetriever())
    err = json.loads(search_policy("公租房申请"))
    assert "检索失败" in err["error"] and "pgvector down" in err["error"]


# ---------------- 写操作：两阶段确认 + 幂等 ----------------
def test_create_and_confirm_checklist_draft_idempotent():
    first = json.loads(
        create_checklist_draft(
            matter="gongzufang",
            applicant_type="新就业人员",
            note="本人办理",
            request_id="req-001",
        )
    )
    assert first["status"] == "pending_confirmation" and first["reused"] is False
    assert first["preview"]["materials"] == ["承诺书", "身份证"]
    token = first["confirm_token"]

    retry = json.loads(
        create_checklist_draft(
            matter="gongzufang",
            applicant_type="新就业人员",
            note="本人办理",
            request_id="req-001",
        )
    )
    assert retry["reused"] is True and retry["confirm_token"] == token
    assert retry["preview"]["draft_id"] == first["preview"]["draft_id"]
    assert json.loads(list_checklist_drafts())["total"] == 1

    confirmed = json.loads(confirm_checklist_draft(token))
    assert confirmed["status"] == "confirmed"
    assert confirmed["draft"]["status"] == "confirmed"
    assert "confirmed_at" in confirmed["draft"]

    again = json.loads(confirm_checklist_draft(token))
    assert again["status"] == "already_confirmed"

    after = json.loads(
        create_checklist_draft(matter="gongzufang", request_id="req-001")
    )
    assert after["status"] == "already_confirmed" and after["reused"] is True
    stats = json.loads(list_checklist_drafts())
    assert stats["total"] == 1 and stats["confirmed"] == 1


def test_checklist_draft_errors_and_ttl():
    assert "缺少 confirm_token" in json.loads(confirm_checklist_draft(""))["error"]
    assert "不存在或已过期" in json.loads(confirm_checklist_draft("no-such-token"))["error"]
    bad = json.loads(call_tool("create_checklist_draft", {"matter": "unknown"}))
    assert "未知事项" in bad["error"]

    ticks = [100.0]
    store = DraftStore(ttl_seconds=5, clock=lambda: ticks[0])
    created = store.create("gongzufang", "", "", "req-ttl")
    token = created["confirm_token"]
    ticks[0] = 105.1
    assert store.confirm(token) is None
    assert store.list_drafts() == []
    fresh = store.create("gongzufang", "", "", "req-ttl")
    assert fresh["reused"] is False and fresh["confirm_token"] != token


# ---------------- schema ----------------
def test_openai_tools_schema_generated_from_pydantic():
    tools = openai_tools()
    names = [t["function"]["name"] for t in tools]
    assert names == tool_names()
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    assert by_name["list_materials"]["parameters"]["properties"]["matter"]["enum"] == ["gongzufang", "getihu"]
    assert by_name["search_policy"]["parameters"]["required"] == ["query"]
    assert by_name["create_checklist_draft"]["parameters"]["required"] == ["matter"]
    assert by_name["confirm_checklist_draft"]["parameters"]["required"] == ["confirm_token"]
    assert "写操作" in by_name["create_checklist_draft"]["description"]
    assert "写操作" in by_name["confirm_checklist_draft"]["description"]
    assert TOOL_REGISTRY["create_checklist_draft"][1] is False
    assert TOOL_REGISTRY["confirm_checklist_draft"][1] is False
    assert TOOL_REGISTRY["list_checklist_drafts"][1] is True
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

    def __init__(self, args='{"matter": "gongzufang"}', tool_name="list_materials"):
        self.args = args
        self.tool_name = tool_name
        self.requests = []

    def chat_with_tools(self, messages, tools, tool_choice="auto", temperature=None):
        self.requests.append({"messages": [dict(m) for m in messages], "choice": tool_choice})
        if len(self.requests) == 1:
            return _Resp(_Msg("", [_Fn(self.tool_name, self.args)]), "tool_calls")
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


def test_tool_loop_blocks_write_operation_without_confirmation():
    executed = []
    llm = FakeLLM(
        args='{"matter": "gongzufang", "request_id": "req-001"}',
        tool_name="create_checklist_draft",
    )
    r = run_tool_loop(
        "帮我生成公租房材料清单草稿",
        llm=llm,
        executor=lambda name, args: executed.append((name, args)) or "{}",
    )
    assert executed == [] and len(llm.requests) == 1
    assert r.finish_reason == "pending_confirmation"
    assert r.pending_confirmation["tool"] == "create_checklist_draft"
    assert r.pending_confirmation["arguments"]["request_id"] == "req-001"
    assert r.tool_calls[0].requires_confirmation is True
    assert r.tool_calls[0].confirmed is False
    assert r.to_dict()["pending_confirmation"] == r.pending_confirmation
    assert json.loads(list_checklist_drafts())["total"] == 0


def test_tool_loop_executes_write_only_after_confirmation():
    approvals, executed = [], []
    llm = FakeLLM(
        args='{"matter": "gongzufang", "request_id": "req-002"}',
        tool_name="create_checklist_draft",
    )

    def confirm(name, args):
        approvals.append((name, args))
        return True

    def execute(name, args):
        executed.append((name, args))
        return json.dumps({"status": "pending_confirmation", "ok": True}, ensure_ascii=False)

    r = run_tool_loop(
        "帮我生成公租房材料清单草稿",
        llm=llm,
        executor=execute,
        confirm_write=confirm,
    )
    assert approvals == [("create_checklist_draft", {"matter": "gongzufang", "request_id": "req-002"})]
    assert executed == approvals and len(llm.requests) == 2
    assert r.tool_calls[0].requires_confirmation is True and r.tool_calls[0].confirmed is True
    assert r.pending_confirmation is None and r.tool_calls[0].ok is True


def test_tool_loop_denied_write_is_fed_back_to_model():
    executed = []
    llm = FakeLLM(
        args='{"matter": "getihu"}',
        tool_name="create_checklist_draft",
    )
    r = run_tool_loop(
        "帮我生成个体工商户材料清单草稿",
        llm=llm,
        executor=lambda name, args: executed.append((name, args)) or "{}",
        confirm_write=lambda name, args: False,
    )
    assert executed == [] and len(llm.requests) == 2
    assert r.tool_calls[0].ok is False and r.tool_calls[0].confirmed is False
    assert "用户拒绝写操作" in r.tool_calls[0].result
    assert "用户拒绝写操作" in llm.requests[-1]["messages"][-1]["content"]


def test_tool_loop_read_only_tool_skips_confirmation_callback():
    def unexpected(*args, **kwargs):
        raise AssertionError("只读工具不应触发写确认")

    r = run_tool_loop("公租房需要什么材料？", llm=FakeLLM(), confirm_write=unexpected)
    assert r.tool_calls[0].ok is True
    assert r.tool_calls[0].requires_confirmation is False
    assert r.tool_calls[0].confirmed is None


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


def test_mcp_session_preserves_checklist_write_state():
    pytest.importorskip("mcp")

    async def flow():
        async with mcp_client.mcp_session() as client:
            created_raw = await client.call_tool(
                "create_checklist_draft",
                {"matter": "gongzufang", "request_id": "mcp-req-001"},
            )
            created = json.loads(mcp_client._text(created_raw))
            confirmed_raw = await client.call_tool(
                "confirm_checklist_draft",
                {"confirm_token": created["confirm_token"]},
            )
            confirmed = json.loads(mcp_client._text(confirmed_raw))
            listed_raw = await client.call_tool("list_checklist_drafts", {})
            listed = json.loads(mcp_client._text(listed_raw))
            return created, confirmed, listed

    created, confirmed, listed = asyncio.run(flow())
    assert created["status"] == "pending_confirmation"
    assert confirmed["status"] == "confirmed"
    assert listed["total"] == 1 and listed["confirmed"] == 1
