"""AI 工具助手：服务状态机 + FastAPI 接口级测试（不依赖真实 LLM/Postgres）。"""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from policy_rag.api import main
from policy_rag.models import Chunk, DocMeta
from policy_rag.tools.assistant_service import AssistantService
from policy_rag.tools.assistant_store import MemoryApprovalStore
from policy_rag.tools.policy_tools import DraftStore, configure_draft_store, configure_retriever


class _Fn:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _Call:
    def __init__(self, name, arguments, call_id="call_1"):
        self.id = call_id
        self.function = _Fn(name, arguments)

    def model_dump(self):
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.function.name, "arguments": self.function.arguments},
        }


class _Choice:
    def __init__(self, msg, finish):
        self.message = msg
        self.finish_reason = finish


class _Resp:
    def __init__(self, msg, finish):
        self.choices = [_Choice(msg, finish)]


class _Msg:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class ScriptedToolLLM:
    """第一次按问题返回工具调用；读取到工具结果后返回最终回答。"""

    def __init__(self):
        self.calls = 0

    def chat_with_tools(self, messages, tools, tool_choice="auto", temperature=None):
        self.calls += 1
        question = messages[1]["content"]
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        if tool_messages:
            content = tool_messages[-1]["content"]
            if "55" in content:
                return _Resp(_Msg("根据工具结果，法定办结时限为 55 个工作日。"), "stop")
            return _Resp(_Msg("工具已返回结果。"), "stop")
        if "草稿" in question:
            args = json.dumps(
                {"matter": "gongzufang", "applicant_type": "新就业人员", "note": "本人办理"},
                ensure_ascii=False,
            )
            return _Resp(_Msg("", [_Call("create_checklist_draft", args)]), "tool_calls")
        args = json.dumps({"query": question}, ensure_ascii=False)
        return _Resp(_Msg("", [_Call("search_policy", args)]), "tool_calls")


class FakeRetriever:
    def retrieve(self, queries, top_k=None, rerank_query=None):
        return [
            Chunk(
                chunk_id="gz#time",
                doc_id="gongzufang",
                section="办理时限",
                text="法定办结时限 55 个工作日，承诺办结时限 54 个工作日。",
                meta=DocMeta(doc_id="gongzufang", title="公租房申请"),
                rerank_score=0.99,
            )
        ]


@pytest.fixture
def service():
    llm = ScriptedToolLLM()
    approvals = MemoryApprovalStore()
    drafts = DraftStore()
    svc = AssistantService(
        SimpleNamespace(),
        llm,
        FakeRetriever(),
        approvals=approvals,
        drafts=drafts,
    )
    yield svc
    configure_draft_store(DraftStore())
    configure_retriever(None)


def test_assistant_read_only_returns_trace_and_answer(service):
    res = service.run("公租房申请法定办结时限是多少个工作日？", request_id="read-001")
    assert res["status"] == "completed"
    assert res["request_id"] == "read-001" and res["pending_confirmation"] is None
    assert "55 个工作日" in res["answer"]
    assert res["tool_trace"][0]["name"] == "search_policy"
    assert res["tool_trace"][0]["ok"] is True
    assert res["backend"] == {"draft_store": "memory", "approval_store": "memory"}


def test_assistant_write_requires_approval_then_persists(service):
    res = service.run("帮我生成公租房申请材料清单草稿", request_id="write-001")
    assert res["status"] == "pending_confirmation" and res["reused"] is False
    pending = res["pending_confirmation"]
    assert pending["tool"] == "create_checklist_draft"
    assert pending["arguments"]["request_id"] == "write-001"
    assert pending["preview"]["materials"] == ["承诺书", "身份证"]
    assert pending["preview"]["matter_name"] == "公租房申请"
    assert service.list_drafts()["total"] == 0

    # 同一 request_id 重试：不重复审批、不重复调用 LLM
    again = service.run("帮我生成公租房申请材料清单草稿", request_id="write-001")
    assert again["reused"] is True
    assert again["pending_confirmation"]["confirmation_id"] == pending["confirmation_id"]
    assert service.llm.calls == 1
    assert service.list_approvals()["total"] == 1

    approved = service.confirm(pending["confirmation_id"], True, note="同意保存")
    assert approved["status"] == "approved" and approved["reused"] is False
    assert "已确认并保存" in approved["answer"]
    assert approved["tool_trace"][0]["ok"] is True
    assert approved["tool_trace"][0]["confirmed"] is True
    assert any(t["name"] == "confirm_checklist_draft" and t["ok"] for t in approved["tool_trace"])
    assert '"confirm_token":' not in json.dumps(approved["result"], ensure_ascii=False)
    draft = approved["result"]["draft"]
    assert draft["status"] == "confirmed" and draft["request_id"] == "write-001"
    drafts = service.list_drafts()
    assert drafts["total"] == 1 and drafts["confirmed"] == 1
    assert drafts["drafts"][0]["materials"] == ["承诺书", "身份证"]

    # 重复确认幂等：同一条草稿，不再创建
    repeat = service.confirm(pending["confirmation_id"], True, note="重复点击")
    assert repeat["status"] == "approved" and repeat["reused"] is True
    assert repeat["result"]["draft"]["draft_id"] == draft["draft_id"]
    assert service.list_drafts()["total"] == 1

    audit = service.list_approvals()["approvals"][0]
    assert audit["status"] == "approved" and audit["decision_note"] == "同意保存"


def test_assistant_rejection_never_writes(service):
    res = service.run("帮我生成个体工商户材料清单草稿", request_id="reject-001")
    cid = res["pending_confirmation"]["confirmation_id"]
    rejected = service.confirm(cid, False, note="不保存")
    assert rejected["status"] == "rejected" and rejected["reused"] is False
    assert "已取消" in rejected["answer"]
    assert rejected["tool_trace"][0]["error"] == "用户拒绝写操作"
    assert service.list_drafts()["total"] == 0
    again = service.confirm(cid, False, note="重复点击")
    assert again["status"] == "rejected" and again["reused"] is True
    assert service.list_drafts()["total"] == 0


def test_assistant_approval_expires(service):
    service.approval_ttl_seconds = -1
    res = service.run("帮我生成公租房申请材料清单草稿", request_id="expire-001")
    cid = res["pending_confirmation"]["confirmation_id"]
    expired = service.confirm(cid, True)
    assert expired["status"] == "expired"
    assert service.list_drafts()["total"] == 0


def test_assistant_unknown_confirmation_returns_none(service):
    assert service.confirm("apr-missing", True) is None


@pytest.fixture
def api_client(service, monkeypatch):
    monkeypatch.setattr(main, "_assistant_service", service)
    return TestClient(main.app)


def test_assistant_api_flow_and_idempotency(api_client):
    read = api_client.post(
        "/assistant/run",
        json={"question": "公租房申请法定办结时限是多少个工作日？", "request_id": "api-read-1"},
    )
    assert read.status_code == 200
    assert read.json()["status"] == "completed" and "55" in read.json()["answer"]

    run = api_client.post(
        "/assistant/run",
        json={"question": "帮我生成公租房申请材料清单草稿", "request_id": "api-write-1"},
    )
    assert run.status_code == 200
    payload = run.json()
    assert payload["status"] == "pending_confirmation"
    cid = payload["pending_confirmation"]["confirmation_id"]
    assert api_client.get("/assistant/drafts").json()["total"] == 0

    confirmed = api_client.post(
        "/assistant/confirm",
        json={"confirmation_id": cid, "approve": True, "note": "通过接口确认"},
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["status"] == "approved"
    assert api_client.get("/assistant/drafts").json()["total"] == 1
    repeated = api_client.post(
        "/assistant/confirm", json={"confirmation_id": cid, "approve": True}
    )
    assert repeated.status_code == 200 and repeated.json()["reused"] is True
    approvals = api_client.get("/assistant/approvals").json()
    assert approvals["total"] == 1 and approvals["approvals"][0]["status"] == "approved"


def test_assistant_api_validation_and_404(api_client):
    assert api_client.post("/assistant/run", json={"question": "   "}).status_code == 400
    assert api_client.post("/assistant/run", json={"question": "x" * 1001}).status_code == 400
    assert api_client.post(
        "/assistant/run", json={"question": "公租房", "request_id": "r" * 121}
    ).status_code == 400
    assert api_client.post(
        "/assistant/confirm", json={"confirmation_id": "apr-nope", "approve": True}
    ).status_code == 404
