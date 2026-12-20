"""接口级测试（FastAPI TestClient）：/chat 自动分流、/chat/stream SSE、/apply 快照/清除、卡片内预检端点与错误码。

全部使用内存存储与 Fake 组件，不依赖真实 LLM / Redis / 向量库 / 文件系统。
"""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from policy_rag.agents.precheck_service import PrecheckError
from policy_rag.api import main
from policy_rag.apply.service import ApplyService
from policy_rag.apply.store import ApplyStore
from policy_rag.conversation import ConversationStore
from policy_rag.feedback import FeedbackStore
from policy_rag.models import Chunk, DocMeta

HOUSEHOLD = "城市中等偏下收入住房困难家庭，家庭人均月收入 1800 元，无自有住房，本人办理，没有经办人代办"


class FakeLLM:
    def chat_json(self, system, user):
        return {}


class StubRetriever:
    def retrieve(self, queries, **kwargs):
        meta = DocMeta(doc_id="公租房申请_详版", title="公租房申请_详版")
        texts = {
            "chunk_003": "办理材料 承诺书 申请人自备 1份 必要 身份证 1份 必要",
            "chunk_012": "常见问题 经办人必须提供授权委托书以证明其代理行为的合法性",
            "chunk_006": "办理时限 法定办结 55个工作日 承诺办结时限 54个工作日 由户主向户口所在地街道办事处提交书面申请",
            "chunk_007": "新就业人员 外来务工人员 向用人单位提交书面申请和相关材料",
            "chunk_002": "受理条件 应当在家庭住房、收入和财产方面符合规定条件",
            "chunk_000": "办理形式 窗口办理,网上办理",
        }
        out = [
            Chunk(chunk_id=f"公租房申请_详版#{cid}", doc_id=meta.doc_id, text=t, meta=meta, rerank_score=0.9)
            for cid, t in texts.items()
        ]
        gh = DocMeta(doc_id="个体工商户信息确认_详版", title="个体工商户信息确认_详版")
        gh_texts = {
            "chunk_002": "【个体工商户信息确认｜办理材料】序号 材料名称 表格下载 来源渠道",
            "chunk_001": "【个体工商户信息确认｜办理地点 / 办理时间 / 服务对象 / 受理条件】## 办理地点 江苏省常州市天宁区锦绣路2号（常州市政务服务中心一号楼二楼办税服务厅1-16号综合服务窗口） ## 办理时间 周一至周五：上午9∶00—12∶00，下午1∶00—5∶00，法定节假日除外 ## 服务对象 其他组织 ## 受理条件 个体工商户首次办理涉税事宜时，对税务机关依据外部信息交换系统获取的登记表单信息及其他税务管理信息进行确认。",
            "chunk_003": "【个体工商户信息确认｜办理流程】1 受理 0工作日 2 办理 1工作日 3 反馈 0工作日",
            "chunk_004": "【个体工商户信息确认｜办理时限】办件类型 即办件 法定办结时限 1个工作日 承诺办结时限 1个工作日",
            "chunk_000": "【个体工商户信息确认｜基本信息】办理形式 窗口办理,网上办理 是否支持预约办理 是 到办事现场次数 0次",
            "chunk_005": "【个体工商户信息确认｜收费情况】是否收费 否",
            "chunk_009": "【个体工商户信息确认｜常见问题 / 咨询投诉】两证整合个体工商户登记信息确认的申请条件？已实行两证整合登记模式的纳税人 咨询方式 12366 监督投诉方式 业务主管部门监督投诉方式:12345",
            "chunk_007": "【个体工商户信息确认｜设立依据】自领取营业执照之日起三十日内，持有关证件，向税务机关申报办理税务登记。",
        }
        for cid, t in gh_texts.items():
            out.append(Chunk(chunk_id=f"个体工商户信息确认_详版#{cid}", doc_id=gh.doc_id, text=t, meta=gh, rerank_score=0.9))
        return out


class FakeRagGraph:
    def invoke(self, initial):
        return {
            "answer": "RAG 回答：需提交承诺书和身份证 [1]",
            "citations": [
                {"index": 1, "chunk_id": "c1", "doc_id": "d1", "title": "公租房申请", "section": "办理材料", "snippet": "承诺书、身份证"}
            ],
            "reranked": [],
            "grounded": True,
            "confidence": 0.9,
            "intent": "procedure",
            "filters": {},
            "rewritten_queries": ["公租房申请需要哪些材料"],
            "refused": False,
        }


class FakePipeline:
    graph = FakeRagGraph()


class FakePrecheckService:
    def __init__(self):
        self.calls = []
        self.cases = {}

    def start(self, self_report, files):
        if len(files) > 5:
            raise PrecheckError("一次最多上传 5 份材料文件")
        self.calls.append((self_report, files))
        case = {
            "case_id": "pc-test-1",
            "status": "awaiting_review",
            "needs_human_review": True,
            "applicant_type": "城市中等偏下收入住房困难家庭",
            "issues": [{"type": "missing_material", "severity": "high", "detail": "缺少必要材料：承诺书"}],
            "final_report": None,
            "updated_at": 1797780000.0,
        }
        self.cases[case["case_id"]] = case
        return case

    def get_case(self, case_id):
        return self.cases.get(case_id)

    def list_cases(self, limit=30):
        return [
            {
                "kind": "precheck",
                "case_id": c["case_id"],
                "status": c.get("status"),
                "applicant_type": c.get("applicant_type", ""),
                "needs_human_review": bool(c.get("needs_human_review")),
                "summary": "",
                "updated_at": c.get("updated_at", 0),
            }
            for c in list(self.cases.values())[::-1][:limit]
        ]

    def resume(self, case_id, decision, comment=""):
        case = self.cases[case_id]
        case = dict(case)
        case["status"] = "done"
        case["final_report"] = {"status": "reviewed", "review": {"decision": decision, "comment": comment}}
        self.cases[case_id] = case
        return case


@pytest.fixture
def env(monkeypatch):
    apply_svc = ApplyService(
        SimpleNamespace(redis_url=None, redis_ttl_seconds=3600),
        FakeLLM(),
        StubRetriever(),
        store=ApplyStore(None, ttl_seconds=3600),
    )
    precheck = FakePrecheckService()
    monkeypatch.setattr(main, "_pipeline", FakePipeline())
    monkeypatch.setattr(main, "_apply_service", apply_svc)
    monkeypatch.setattr(main, "_precheck_service", precheck)
    monkeypatch.setattr(main, "_conversations", ConversationStore(None))
    monkeypatch.setattr(main, "_feedback", FeedbackStore(None))
    return TestClient(main.app), apply_svc, precheck


def test_chat_routes_apply_vs_qa_and_apply_state_api(env):
    client, _, _ = env
    r = client.post("/chat", json={"question": "我想申请公租房"})
    assert r.status_code == 200
    d = r.json()
    cid = d["conversation_id"]
    assert d["mode"] == "apply" and d["apply"]["status"] == "collecting"

    d2 = client.post("/chat", json={"question": HOUSEHOLD, "conversation_id": cid}).json()
    assert d2["mode"] == "apply" and d2["apply"]["status"] == "planned"

    snap = client.get(f"/apply/{cid}").json()["apply"]
    assert snap["status"] == "planned"
    assert snap["slots"]["applicant_type"] == "城市中等偏下收入住房困难家庭"
    assert len(snap["plan"]["materials"]) == 2

    # 问句式表达仍走 RAG，不被办事意图劫持
    qa = client.post("/chat", json={"question": "公租房申请需要哪些材料？", "conversation_id": cid}).json()
    assert qa.get("mode") != "apply" and "RAG 回答" in qa["answer"]
    # 有历史对话可恢复，且记录了 apply 轮次
    conv = client.get(f"/conversations/{cid}").json()
    assert conv["messages"][0]["mode"] == "apply"

    assert client.delete(f"/apply/{cid}").json()["ok"] is True
    assert client.get(f"/apply/{cid}").json()["apply"] is None


def test_chat_stream_apply_emits_sse_events(env):
    client, _, _ = env
    r = client.post("/chat/stream", json={"question": "我想申请公租房"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[5:].strip()) for line in r.text.splitlines() if line.startswith("data:")]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "step" and "token" in kinds and kinds[-1] == "done"
    done = events[-1]
    assert done["mode"] == "apply" and done["apply"]["status"] == "collecting"
    cid = done["conversation_id"]
    # SSE 路径也会写对话历史
    convs = client.get("/conversations").json()["conversations"]
    assert any(c["conversation_id"] == cid for c in convs)


def test_apply_precheck_endpoint_writes_case_id_and_reuses_review(env):
    client, _, precheck = env
    cid = client.post("/chat", json={"question": "我想申请公租房"}).json()["conversation_id"]
    client.post("/chat", json={"question": HOUSEHOLD, "conversation_id": cid})

    r = client.post(
        f"/apply/{cid}/precheck",
        files=[("files", ("身份证.txt", b"id-card-text", "text/plain"))],
    )
    assert r.status_code == 200
    data = r.json()
    assert data["case_id"] == "pc-test-1"
    # 自述由服务端按当前槽位拼出，不信任前端传值
    report, files = precheck.calls[-1]
    assert "1800" in report and "本人办理" in report and files[0][0] == "身份证.txt"
    # case_id 写回任务快照 → 刷新/恢复会话时可 GET /precheck/{id} 拉回结果
    snap = client.get(f"/apply/{cid}").json()["apply"]
    assert snap["precheck_case_id"] == "pc-test-1"
    assert client.get("/precheck/pc-test-1").json()["status"] == "awaiting_review"

    # 复核带备注
    rev = client.post(
        "/precheck/pc-test-1/review",
        json={"decision": "needs_info", "comment": "请补授权委托书"},
    )
    assert rev.status_code == 200
    assert rev.json()["final_report"]["review"] == {"decision": "needs_info", "comment": "请补授权委托书"}
    assert client.get("/precheck/pc-test-1").json()["status"] == "done"

    # 参数校验 / 错误映射
    assert client.post(f"/apply/{cid}/precheck").status_code == 400          # 没传文件
    assert client.post("/apply/unknown/precheck", files=[("files", ("a.txt", b"x", "text/plain"))]).status_code == 400
    too_many = [("files", (f"f{i}.txt", b"x", "text/plain")) for i in range(6)]
    assert client.post(f"/apply/{cid}/precheck", files=too_many).status_code == 400


def test_precheck_api_maps_precheck_error_to_400(env):
    client, _, _ = env
    too_many = [("files", (f"f{i}.txt", b"x", "text/plain")) for i in range(6)]
    r = client.post("/precheck", data={"self_report": "本人申请公租房"}, files=too_many)
    assert r.status_code == 400
    assert "最多上传 5 份" in r.json()["detail"]


def test_feedback_api_echo_stats_validation_and_delete_cleanup(env):
    client, _, _ = env
    cid = client.post("/chat", json={"question": "我想申请公租房"}).json()["conversation_id"]
    client.post("/chat", json={"question": HOUSEHOLD, "conversation_id": cid})

    # 给第 2 轮（index=1，办事方案）点踩 + 原因 + 备注
    r = client.post(
        "/feedback",
        json={
            "conversation_id": cid,
            "turn_index": 1,
            "vote": "down",
            "reason": "wrong_answer",
            "comment": "办理路径不对",
        },
    )
    assert r.status_code == 200
    fb = r.json()["feedback"]
    assert fb["vote"] == "down" and fb["reason"] == "wrong_answer" and fb["mode"] == "apply"

    # 会话详情回显反馈（刷新恢复用）
    msgs = client.get(f"/conversations/{cid}").json()["messages"]
    assert msgs[1]["feedback"]["vote"] == "down"
    assert msgs[1]["feedback"]["comment"] == "办理路径不对"
    assert "feedback" not in msgs[0]

    # 同一轮再提交（改判为赞）→ 覆盖，不重复计数
    r2 = client.post(
        "/feedback",
        json={"conversation_id": cid, "turn_index": 1, "vote": "up"},
    )
    assert r2.status_code == 200
    stats = client.get("/feedback/stats").json()
    assert stats["total"] == 1 and stats["up"] == 1 and stats["down"] == 0
    assert stats["positive_rate"] == 1.0 and stats["by_mode"] == {"apply": 1}
    assert client.get(f"/conversations/{cid}").json()["messages"][1]["feedback"]["vote"] == "up"

    # 校验
    assert client.post("/feedback", json={"conversation_id": cid, "turn_index": 0, "vote": "meh"}).status_code == 400
    assert client.post(
        "/feedback", json={"conversation_id": cid, "turn_index": 0, "vote": "down", "reason": "bad"}
    ).status_code == 400
    assert client.post(
        "/feedback", json={"conversation_id": cid, "turn_index": 99, "vote": "up"}
    ).status_code == 400
    assert client.post(
        "/feedback", json={"conversation_id": "nope", "turn_index": 0, "vote": "up"}
    ).status_code == 404

    # 删会话 → 同时清理办事快照与反馈
    assert client.delete(f"/conversations/{cid}").status_code == 200
    assert client.get(f"/conversations/{cid}").status_code == 404
    assert client.get(f"/apply/{cid}").json()["apply"] is None
    assert client.get("/feedback/stats").json()["total"] == 0


def test_apply_and_precheck_list_endpoints(env):
    client, _, _ = env
    cid = client.post("/chat", json={"question": "我想申请公租房"}).json()["conversation_id"]
    client.post("/chat", json={"question": HOUSEHOLD, "conversation_id": cid})
    r = client.post(
        f"/apply/{cid}/precheck",
        files=[("files", ("身份证.txt", b"id-card-text", "text/plain"))],
    )
    assert r.status_code == 200

    applies = client.get("/apply").json()["applies"]
    mine = next(a for a in applies if a["conversation_id"] == cid)
    assert mine["task"] == "公租房申请" and mine["status"] == "planned"
    assert mine["filled"] == 4 and mine["total"] == 4 and mine["precheck_case_id"] == "pc-test-1"

    cases = client.get("/precheck").json()["cases"]
    assert any(c["case_id"] == "pc-test-1" and c["status"] == "awaiting_review" for c in cases)

    # 删会话后：办事列表里不再有该任务（快照已清），预检单独立保留
    client.delete(f"/conversations/{cid}")
    assert all(a["conversation_id"] != cid for a in client.get("/apply").json()["applies"])
    assert any(c["case_id"] == "pc-test-1" for c in client.get("/precheck").json()["cases"])


def test_getihu_second_matter_flow_and_precheck_disabled(env):
    client, _, _ = env
    d1 = client.post("/chat", json={"question": "我想确认个体工商户信息"}).json()
    assert d1["mode"] == "apply" and d1["apply"]["matter_id"] == "getihu"
    assert d1["apply"]["task"] == "个体工商户信息确认"
    cid = d1["conversation_id"]
    d2 = client.post(
        "/chat",
        json={"question": "首次办理涉税事宜，已实行两证整合，网上办理", "conversation_id": cid},
    ).json()
    plan = d2["apply"]["plan"]
    assert d2["apply"]["status"] == "planned" and plan["precheck_enabled"] is False
    assert plan["materials"] == [] and "办理地点" in d2["answer"]
    # 该事项无需材料预检 → 接口明确拒绝
    r = client.post(
        f"/apply/{cid}/precheck",
        files=[("files", ("身份证.txt", b"x", "text/plain"))],
    )
    assert r.status_code == 400 and "无需材料预检" in r.json()["detail"]
    # 办事列表里识别为第二个事项
    mine = next(a for a in client.get("/apply").json()["applies"] if a["conversation_id"] == cid)
    assert mine["matter_id"] == "getihu" and mine["task"] == "个体工商户信息确认"
