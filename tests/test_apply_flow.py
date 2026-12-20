"""边聊边办（对话式办事引导）单测：不依赖网络 / Redis / 向量库，用 FakeLLM + StubRetriever。"""

from types import SimpleNamespace

import pytest

from policy_rag.agents.precheck_nodes import mentions_contact_agent
from policy_rag.agents.precheck_service import (
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_FILES,
    PrecheckError,
    PrecheckService,
    validate_upload_files,
)
from policy_rag.apply.nodes import precheck_text, rule_slots
from policy_rag.apply.service import ApplyService
from policy_rag.apply.store import ApplyStore
from policy_rag.models import Chunk, DocMeta

CONV = "conv-apply-test"


class FakeLLM:
    """默认返回空 JSON（只走规则）；可指定 slots 模拟 LLM 补规则覆盖不到的槽位。"""

    def __init__(self, slots=None, intent="continue"):
        self.slots = slots or {}
        self.intent = intent
        self.calls = 0

    def chat_json(self, system, user):
        self.calls += 1
        return {"intent": self.intent, "slots": self.slots}


class StubRetriever:
    """返回两篇政策的分块（覆盖引用映射 + 办理指引解析的全部需求）。"""

    def __init__(self):
        self.calls = 0

    def retrieve(self, queries, **kwargs):
        self.calls += 1
        gz = DocMeta(doc_id="公租房申请_详版", title="公租房申请_详版")
        gz_texts = {
            "chunk_003": "办理材料 序号 材料名称 1 承诺书 申请人自备 1份 必要 2 身份证 申请人自备 1份 必要",
            "chunk_012": "常见问题 问：经办人手续提供授权委托书吗？答：经办人必须提供授权委托书以证明其代理行为的合法性。",
            "chunk_006": "办理时限 法定办结 55个工作日 承诺办结时限 54个工作日 由户主向户口所在地街道办事处或者镇人民政府提交书面申请和相关材料",
            "chunk_007": "新就业人员、外来务工人员向用人单位提交书面申请和相关材料，由用人单位审核后统一报送",
            "chunk_002": "办理时间 周一至周五 上午9:00-12:00 下午1:00-5:00 服务对象 自然人 受理条件 城市中等偏下收入住房困难家庭应当在家庭住房、收入和财产方面符合所在地规定条件",
            "chunk_000": "办理形式 窗口办理,网上办理 网上办理深度 互联网咨询、互联网收件",
            "chunk_001": "【公租房申请｜办理地点】常州市天宁区红梅街道便民服务中心（8号窗口）0519-85311370；常州市天宁区雕庄街道办事处（2号窗口）0519-88817001",
            "chunk_013": "【公租房申请｜咨询投诉】咨询方式 1. 天宁街道 051969896506 监督投诉方式 业务主管部门监督投诉方式:0519-12345",
        }
        gh = DocMeta(doc_id="个体工商户信息确认_详版", title="个体工商户信息确认_详版")
        gh_texts = {
            "chunk_002": "【个体工商户信息确认｜办理材料】序号 材料名称 表格下载 来源渠道 纸质材料 材料必要性 填报须知 详情",
            "chunk_001": "【个体工商户信息确认｜办理地点 / 办理时间 / 服务对象 / 受理条件】## 办理地点 江苏省常州市天宁区锦绣路2号（常州市政务服务中心一号楼二楼办税服务厅1-16号综合服务窗口） ## 办理时间 周一至周五：上午9∶00—12∶00，下午1∶00—5∶00，法定节假日除外 ## 服务对象 其他组织 ## 受理条件 个体工商户首次办理涉税事宜时，对税务机关依据外部信息交换系统获取的登记表单信息及其他税务管理信息进行确认。",
            "chunk_003": "【个体工商户信息确认｜办理流程】序号 环节名称 办理时限 审批标准 1 受理 0工作日 核对资料信息是否齐全 2 办理 1工作日 确认登记信息 3 反馈 0工作日 反馈办理结果",
            "chunk_004": "【个体工商户信息确认｜办理时限】办件类型 即办件 法定办结时限 1个工作日 承诺办结时限 1个工作日",
            "chunk_000": "【个体工商户信息确认｜基本信息】办理形式 窗口办理,网上办理 是否支持预约办理 是 到办事现场次数 0次",
            "chunk_005": "【个体工商户信息确认｜收费情况】是否收费 否",
            "chunk_009": "【个体工商户信息确认｜增补依据 / 常见问题 / 咨询投诉】常见问题 问：两证整合个体工商户登记信息确认的申请条件？答：已实行“两证整合”登记模式的纳税人，首次办理涉税事宜时确认。咨询方式 12366 监督投诉方式 业务主管部门监督投诉方式:12345",
            "chunk_007": "【个体工商户信息确认｜设立依据】自领取营业执照之日起三十日内，持有关证件，向税务机关申报办理税务登记。",
        }
        out = []
        for cid, t in gz_texts.items():
            out.append(Chunk(chunk_id=f"公租房申请_详版#{cid}", doc_id=gz.doc_id, text=t, meta=gz, rerank_score=0.9))
        for cid, t in gh_texts.items():
            out.append(Chunk(chunk_id=f"个体工商户信息确认_详版#{cid}", doc_id=gh.doc_id, text=t, meta=gh, rerank_score=0.9))
        return out


def make_service(llm=None, retriever=None) -> ApplyService:
    settings = SimpleNamespace(redis_url=None, redis_ttl_seconds=3600)
    store = ApplyStore(None, ttl_seconds=3600)
    return ApplyService(settings, llm or FakeLLM(), retriever or StubRetriever(), store=store)


# ---------------- 规则抽取 ----------------
def test_rule_extraction_handles_negation_and_type_switch():
    s = rule_slots("城市中等偏下收入住房困难家庭，家庭人均月收入 1800 元，名下无房，本人办理，无经办人代办")
    assert s == {
        "applicant_type": "城市中等偏下收入住房困难家庭",
        "income": "1800元/月",
        "housing": "无自有住房",
        "contact_agent": "否",
    }
    # 否定词不能被当成「有经办人」
    assert rule_slots("不需要经办人代办")["contact_agent"] == "否"
    assert rule_slots("由经办人代办申请")["contact_agent"] == "是"
    assert rule_slots("委托他人办理")["contact_agent"] == "是"
    # 改口：取最后被肯定的类型
    assert rule_slots("我不是新就业人员，是外来务工人员")["applicant_type"] == "外来务工人员"
    assert rule_slots("本市户籍，租房")["housing"] == "租房"
    assert rule_slots("非本市户籍")["hukou"] == "非本市户籍"


# ---------------- 首轮：一次问全 ----------------
def test_first_turn_asks_all_missing_slots_once():
    svc = make_service()
    out = svc.run(CONV, "我想申请公租房，帮我边聊边办")
    assert out["mode"] == "apply"
    apply = out["apply"]
    assert apply["status"] == "collecting"
    assert apply["type"] == "slots"
    assert set(apply["missing"]) == {"applicant_type", "income", "housing", "contact_agent"}
    assert apply["progress"] == {"filled": 0, "total": 4}
    # 一次列全 4 项，而不是一问一答
    for label in ("申请人类型", "家庭人均月收入", "住房情况", "是否委托经办人代办"):
        assert label in out["answer"]
    assert svc.snapshot(CONV)["status"] == "collecting"


# ---------------- 补齐槽位 → 生成方案 + 政策引用 ----------------
def test_complete_slots_generate_plan_with_citations():
    svc = make_service()
    svc.run(CONV, "我想申请公租房")
    out = svc.run(CONV, "城市中等偏下收入住房困难家庭，家庭人均月收入 1800 元，无自有住房，本人办理，没有经办人代办")
    apply = out["apply"]
    plan = apply["plan"]
    assert apply["status"] == "planned"
    assert [m["name"] for m in plan["materials"]] == ["承诺书", "身份证"]
    assert len(plan["procedure"]) == 5
    assert "户主向户口所在地" in plan["procedure"][0]["text"]
    assert plan["time_limit"]["legal"] == "55 个工作日"
    assert plan["time_limit"]["promised"] == "54 个工作日"
    # 引用：至少 5 条政策原文，且材料/流程条目挂上了 [n]
    assert len(plan["citations"]) >= 5
    assert plan["materials"][0]["cite"] and plan["procedure"][0]["cite"]
    assert all(c["ref"] >= 1 for c in plan["citations"])
    # 预检自述可直接喂给现有 Multi-Agent 预检
    assert "1800" in plan["precheck_text"]
    assert mentions_contact_agent(plan["precheck_text"]) is False
    assert "承诺书" in out["answer"] and "办理路径" in out["answer"]


def test_agent_case_adds_authorization_material_and_precheck_flags_agent():
    svc = make_service()
    svc.run(CONV, "我想申请公租房")
    out = svc.run(CONV, "城市中等偏下收入住房困难家庭，月收入 1800 元，无房，由经办人代办")
    plan = out["apply"]["plan"]
    assert [m["name"] for m in plan["materials"]] == ["承诺书", "身份证", "授权委托书"]
    assert "授权委托书" in out["answer"]
    # 预检侧能把自述识别为「有经办人代办」→ 预检会要求授权委托书
    assert mentions_contact_agent(plan["precheck_text"]) is True


def test_new_employment_uses_employer_procedure():
    svc = make_service()
    svc.run(CONV, "我想申请公租房")
    out = svc.run(CONV, "我是新就业人员，家庭人均月收入 5000 元，租房，本人办理")
    plan = out["apply"]["plan"]
    assert plan["procedure"][0]["text"].startswith("向用人单位提交")
    assert any(n["label"] == "申报渠道" for n in plan["eligibility_notes"])
    assert [m["name"] for m in plan["materials"]] == ["承诺书", "身份证"]


def test_plan_is_regenerated_when_user_corrects_slot():
    svc = make_service()
    svc.run(CONV, "我想申请公租房")
    svc.run(CONV, "城市中等偏下收入住房困难家庭，月收入 1800 元，无房，本人办理")
    assert svc.snapshot(CONV)["plan"]["procedure"][0]["text"].startswith("由户主向户口所在地")
    out = svc.run(CONV, "不对，我是新就业人员")
    plan = out["apply"]["plan"]
    assert out["apply"]["slots"][0]["value"] == "新就业人员"
    assert plan["procedure"][0]["text"].startswith("向用人单位提交")
    assert svc.snapshot(CONV)["slots"]["applicant_type"] == "新就业人员"


def test_llm_can_fill_slot_that_rules_miss():
    llm = FakeLLM(slots={"applicant_type": "新就业人员"})
    svc = make_service(llm=llm)
    svc.run(CONV, "我想申请公租房")
    out = svc.run(CONV, "刚毕业在本地工作，月收入 5000 元，无房，本人办")
    assert out["apply"]["slots"][0]["value"] == "新就业人员"
    assert llm.calls == 1  # 第一轮「我想申请公租房」走规则快速通道；第二轮因「刚毕业」这个软线索才调 LLM


# ---------------- 取消 / 路由 ----------------
def test_cancel_clears_task_and_routes_back_to_qa():
    svc = make_service()
    svc.run(CONV, "我想申请公租房")
    assert svc.route(CONV, "不办了") == "apply"
    out = svc.run(CONV, "不办了")
    assert out["apply"]["status"] == "cancelled"
    assert svc.snapshot(CONV) is None
    assert svc.route(CONV, "公租房申请需要什么材料？") == "qa"


def test_route_rules_do_not_hijack_policy_questions():
    assert ApplyService.is_apply_intent("我想申请公租房") is True
    assert ApplyService.is_apply_intent("我想申请公租房，帮我边聊边办") is True
    assert ApplyService.is_apply_intent("帮我办理一下公租房申请") is True
    assert ApplyService.is_apply_intent("公租房怎么申请") is False
    assert ApplyService.is_apply_intent("我想咨询公租房怎么申请") is False
    assert ApplyService.is_apply_intent("公租房申请需要哪些材料？") is False
    assert ApplyService.is_apply_intent("我要办居住证") is False  # 暂未接入的事项不劫持

    svc = make_service()
    svc.run(CONV, "我想申请公租房")
    # 办事进行中问政策 → 走 RAG，任务状态保留
    assert svc.route(CONV, "公租房申请需要哪些材料？") == "qa"
    assert svc.snapshot(CONV)["status"] == "collecting"
    # 补充槽位 → 继续办事
    assert svc.route(CONV, "家庭人均月收入 1800 元，无房") == "apply"
    assert svc.route(CONV, "不办了") == "apply"


# ---------------- 流式事件 ----------------
def test_stream_emits_step_token_done():
    svc = make_service()
    events = list(svc.stream(CONV, "我想申请公租房"))
    types = [e["type"] for e in events]
    assert types[0] == "step" and types[-2:] == ["token", "done"]
    assert any(e.get("node") == "extract" for e in events if e["type"] == "step")
    assert any(e.get("node") == "ask" for e in events if e["type"] == "step")
    done = events[-1]
    assert done["mode"] == "apply" and done["apply"]["status"] == "collecting"
    assert done["conversation_id"] == CONV
    assert done["latency_ms"] >= 0


# ---------------- 存储 ----------------
def test_apply_store_memory_roundtrip():
    store = ApplyStore(None, ttl_seconds=60)
    store.save("c1", {"status": "collecting", "slots": {"income": "1800元/月"}, "plan": None})
    snap = store.get("c1")
    assert snap["slots"]["income"] == "1800元/月" and snap["updated_at"] > 0
    store.clear("c1")
    assert store.get("c1") is None


# ---------------- 优化 1：规则快速通道 + 引用缓存 ----------------
HOUSEHOLD_TEXT = "城市中等偏下收入住房困难家庭，家庭人均月收入 1800 元，无自有住房，本人办理，没有经办人代办"


def test_rule_fast_path_skips_llm_for_common_answers():
    llm = FakeLLM()
    svc = make_service(llm=llm)
    out1 = svc.run(CONV, "我想申请公租房，帮我边聊边办")
    assert out1["apply"]["status"] == "collecting" and llm.calls == 0
    out2 = svc.run(CONV, HOUSEHOLD_TEXT)
    assert out2["apply"]["status"] == "planned" and llm.calls == 0
    out3 = svc.run(CONV, "好的，谢谢")
    assert out3["apply"]["status"] == "planned" and llm.calls == 0
    assert svc.snapshot(CONV)["status"] == "planned"


def test_citations_cached_across_plans_and_invalidated_on_change():
    retriever = StubRetriever()
    svc = make_service(retriever=retriever)
    svc.run(CONV, "我想申请公租房")
    out = svc.run(CONV, HOUSEHOLD_TEXT)
    assert out["apply"]["status"] == "planned"
    assert retriever.calls == 1
    assert svc.nodes.cite_cache_misses == 1 and svc.nodes.cite_cache_hits == 0
    # 改口 → 方案重算，但 6 个政策分块引用命中缓存，不再检索
    svc.run(CONV, "不对，我是新就业人员")
    assert retriever.calls == 1
    assert svc.nodes.cite_cache_hits == 1
    # 知识库变化 → 主动失效 → 下次方案重算重新检索
    svc.invalidate_caches()
    svc.run(CONV, "月收入 2000 元")
    assert retriever.calls == 2


# ---------------- 优化 2：预检 case_id 写回快照 ----------------
def test_precheck_case_id_survives_reply_and_clears_on_change():
    svc = make_service()
    svc.run(CONV, "我想申请公租房")
    svc.run(CONV, HOUSEHOLD_TEXT)
    svc.attach_precheck(CONV, "pc-123")
    assert svc.snapshot(CONV)["precheck_case_id"] == "pc-123"
    # 「好的，谢谢」没有新信息 → 方案不变 → 保留预检 case
    out = svc.run(CONV, "好的，谢谢")
    assert out["apply"]["status"] == "planned"
    assert svc.snapshot(CONV)["precheck_case_id"] == "pc-123"
    # 槽位改变 → 方案重算 → 旧预检作废
    svc.run(CONV, "月收入 2000 元")
    assert "precheck_case_id" not in svc.snapshot(CONV)


# ---------------- 优化 3：上传限额 ----------------
def test_upload_limits():
    validate_upload_files([("a.txt", b"x")] * MAX_UPLOAD_FILES)       # 恰好 5 份：通过
    validate_upload_files([("big.txt", b"x" * MAX_UPLOAD_BYTES)])      # 恰好 10MB：通过
    with pytest.raises(PrecheckError) as ei:
        validate_upload_files([("a.txt", b"x")] * (MAX_UPLOAD_FILES + 1))
    assert "最多上传 5 份" in str(ei.value)
    with pytest.raises(PrecheckError) as ei2:
        validate_upload_files([("big.txt", b"x" * (MAX_UPLOAD_BYTES + 1))])
    assert "10MB" in str(ei2.value)
    # PrecheckService.start 入口确实先做限额校验（dummy 对象在超限时不会被访问）
    dummy = SimpleNamespace()
    with pytest.raises(PrecheckError):
        PrecheckService.start(dummy, "自述", [("a.txt", b"x")] * (MAX_UPLOAD_FILES + 1))
    with pytest.raises(PrecheckError):
        PrecheckService.start(dummy, "自述", [("big.txt", b"x" * (MAX_UPLOAD_BYTES + 1))])


# ---------------- v0.4：第二事项 + 办理指引 + 我的办事 ----------------
GETIHU_TEXT = "首次办理涉税事宜，已实行两证整合，网上办理，刚领了营业执照"


def test_getihu_plan_with_service_info_and_no_precheck():
    svc = make_service()
    out1 = svc.run("gh-t1", "我想确认个体工商户信息")
    ap1 = out1["apply"]
    assert ap1["matter_id"] == "getihu" and ap1["status"] == "collecting"
    assert set(ap1["missing"]) == {"is_first_tax", "two_cert", "channel"}
    assert "个体工商户信息确认" in out1["answer"]

    out2 = svc.run("gh-t1", GETIHU_TEXT)
    ap, plan = out2["apply"], out2["apply"]["plan"]
    assert ap["status"] == "planned" and ap["task"] == "个体工商户信息确认"
    assert plan["materials"] == [] and "无需自备纸质材料" in plan["materials_note"]
    assert len(plan["procedure"]) == 3 and plan["procedure"][0]["text"].startswith("受理")
    assert plan["time_limit"]["legal"] == "1 个工作日"
    assert plan["precheck_enabled"] is False and plan["precheck_text"] == ""
    svc_info = plan["service_info"]
    assert len(svc_info["locations"]) == 1 and "锦绣路2号" in svc_info["locations"][0]
    assert svc_info["hours"].startswith("周一至周五")
    assert svc_info["consult"] == "12366" and svc_info["hotline"] == "12345"
    assert svc_info["cite"]["locations"] and svc_info["cite"]["hours"] and svc_info["cite"]["consult"]
    assert any(n["label"] == "两证整合" for n in plan["eligibility_notes"])
    assert any(n["label"] == "申报期限" for n in plan["eligibility_notes"])
    assert "不收费" in plan["fee"]
    assert "个体工商户信息确认" in out2["answer"] and "办理地点" in out2["answer"]


def test_getihu_non_first_and_window_channel_warns():
    svc = make_service()
    svc.run("gh-t2", "我想确认个体工商户信息")
    out = svc.run("gh-t2", "不是首次办税，没有两证整合，去窗口办")
    plan = out["apply"]["plan"]
    labels = {n["label"]: n for n in plan["eligibility_notes"]}
    assert labels["两证整合"]["status"] == "check"
    assert labels["首次办理涉税"]["status"] == "check"
    assert labels["现场办理"]["status"] == "info"
    assert out["apply"]["slots"][2]["value"] == "窗口办理"


def test_gongzufang_service_info_parsed_from_policy():
    svc = make_service()
    svc.run("gz-t1", "我想申请公租房")
    plan = svc.run("gz-t1", HOUSEHOLD_TEXT)["apply"]["plan"]
    svc_info = plan["service_info"]
    assert len(svc_info["locations"]) == 2 and "红梅街道" in svc_info["locations"][0]
    assert svc_info["hours"].startswith("周一至周五")
    assert svc_info["hotline"] == "0519-12345"
    assert svc_info["cite"]["locations"] and svc_info["cite"]["hours"] and svc_info["cite"]["consult"]
    assert plan["precheck_enabled"] is True and "1800" in plan["precheck_text"]


def test_switching_matter_restarts_task():
    svc = make_service()
    svc.run("sw-t1", "我想申请公租房")
    assert svc.snapshot("sw-t1")["matter_id"] == "gongzufang"
    assert svc.route("sw-t1", "我想确认个体工商户信息") == "apply"
    out = svc.run("sw-t1", "我想确认个体工商户信息")
    ap = out["apply"]
    assert ap["matter_id"] == "getihu" and ap["status"] == "collecting"
    assert set(ap["missing"]) == {"is_first_tax", "two_cert", "channel"}
    snap = svc.snapshot("sw-t1")
    assert snap["matter_id"] == "getihu" and snap["slots"] == {}
    assert snap["task"] == "个体工商户信息确认"


def test_list_tasks_returns_apply_summaries():
    svc = make_service()
    svc.run("lt-1", "我想申请公租房")
    svc.run("lt-1", HOUSEHOLD_TEXT)
    svc.attach_precheck("lt-1", "pc-9")
    svc.run("lt-2", "我想确认个体工商户信息")
    svc.run("lt-2", GETIHU_TEXT)
    tasks = {t["conversation_id"]: t for t in svc.list_tasks()}
    assert tasks["lt-1"]["task"] == "公租房申请" and tasks["lt-1"]["status"] == "planned"
    assert tasks["lt-1"]["precheck_case_id"] == "pc-9" and tasks["lt-1"]["filled"] == 4
    assert tasks["lt-2"]["matter_id"] == "getihu" and tasks["lt-2"]["task"] == "个体工商户信息确认"
    assert tasks["lt-2"]["filled"] == 3 and tasks["lt-2"]["total"] == 3
    svc.clear("lt-1")
    assert "lt-1" not in {t["conversation_id"] for t in svc.list_tasks()}


def test_getihu_questions_not_hijacked():
    assert ApplyService.is_apply_intent("我想确认个体工商户信息") is True
    assert ApplyService.is_apply_intent("个体工商户信息确认需要什么材料？") is False
    assert ApplyService.is_apply_intent("个体工商户怎么两证整合") is False
    svc = make_service()
    svc.run("gh-t3", "我想确认个体工商户信息")
    assert svc.route("gh-t3", "首次办税需要什么材料？") == "qa"
    assert svc.route("gh-t3", "我首次办税，没有两证整合，想网上办") == "apply"
