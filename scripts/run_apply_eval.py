"""边聊边办（公租房申请）评测：脚本化用户逐轮对话，检查槽位、方案、引用、纠错、路由与流式事件。

用法：
  python scripts/run_apply_eval.py            # 约 1-2 分钟（真实 LLM + 混合检索）
  python scripts/run_apply_eval.py --limit 3
输出：data/eval/apply_report.md
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_rag.agents.precheck_nodes import mentions_contact_agent
from policy_rag.apply.service import ApplyService
from policy_rag.apply.store import ApplyStore
from policy_rag.config import get_settings
from policy_rag.ingest.indexer import load_all_chunks
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.retrieval.reranker import Reranker
from policy_rag.retrieval.retriever import HybridRetriever
from policy_rag.retrieval.vector_store import VectorStore

TURN1 = "我想申请公租房，帮我边聊边办"
HOUSEHOLD = "城市中等偏下收入住房困难家庭，家庭人均月收入 1800 元，无自有住房，本人办理，没有经办人代办"
REQUIRED = {"applicant_type", "income", "housing", "contact_agent"}


def build_service() -> ApplyService:
    s = get_settings()
    llm = LLMClient(s)
    retriever = HybridRetriever(
        s, llm, VectorStore(s), BM25Index(load_all_chunks(s)), Reranker(s)
    )
    # 评测用独立内存存储：不污染 Redis 里的真实会话任务
    return ApplyService(s, llm, retriever, store=ApplyStore(None, ttl_seconds=3600))


def _apply(out: dict) -> dict:
    return out.get("apply") or {}


# ---------------- 场景 ----------------
def a01_first_turn(svc: ApplyService):
    out = svc.run("eval-a01", TURN1)
    ap = _apply(out)
    labels = ("申请人类型", "家庭人均月收入", "住房情况", "是否委托经办人代办")
    checks = {
        "mode=apply": out.get("mode") == "apply",
        "status=collecting": ap.get("status") == "collecting",
        "缺 4 项": set(ap.get("missing") or []) == REQUIRED,
        "一次列全 4 项": all(lb in out.get("answer", "") for lb in labels),
    }
    return checks, f"missing={ap.get('missing')}"


def _plan_of(out: dict) -> dict:
    return (_apply(out).get("plan") or {})


def a02_household_plan(svc: ApplyService):
    cid = "eval-a02"
    svc.run(cid, TURN1)
    out = svc.run(cid, HOUSEHOLD)
    ap, plan = _apply(out), _plan_of(out)
    mats = [m["name"] for m in plan.get("materials") or []]
    cites = plan.get("citations") or []
    refs_valid = all(
        1 <= n <= len(cites)
        for m in (plan.get("materials") or []) + (plan.get("procedure") or [])
        for n in (m.get("cite") or [])
    )
    checks = {
        "status=planned": ap.get("status") == "planned",
        "材料=承诺书,身份证": mats == ["承诺书", "身份证"],
        "办理路径 5 步(户籍家庭)": len(plan.get("procedure") or []) == 5,
        "路径首步=户口所在地街道": "户主向户口所在地" in ((plan.get("procedure") or [{}])[0].get("text") or ""),
        "政策引用 ≥5 条": len(cites) >= 5,
        "引用编号有效": bool(cites) and refs_valid,
        "预检自述可直接复用": "1800" in (plan.get("precheck_text") or "") and mentions_contact_agent(plan.get("precheck_text") or "") is False,
        "回复含材料与路径": "承诺书" in out.get("answer", "") and "办理路径" in out.get("answer", ""),
        "办理指引: 14 窗口 + 时间 + 投诉电话": (
            len((plan.get("service_info") or {}).get("locations") or []) == 14
            and ((plan.get("service_info") or {}).get("hours") or "").startswith("周一至周五")
            and (plan.get("service_info") or {}).get("hotline") == "0519-12345"
        ),
    }
    return checks, f"materials={mats} citations={len(cites)}"


def a03_agent_authorization(svc: ApplyService):
    cid = "eval-a03"
    svc.run(cid, TURN1)
    out = svc.run(cid, "城市中等偏下收入住房困难家庭，月收入 1800 元，无房，由经办人代办")
    plan = _plan_of(out)
    mats = [m["name"] for m in plan.get("materials") or []]
    ptxt = plan.get("precheck_text") or ""
    checks = {
        "材料含授权委托书": mats == ["承诺书", "身份证", "授权委托书"],
        "回复提示授权委托书": "授权委托书" in out.get("answer", ""),
        "预检自述识别为有经办人": mentions_contact_agent(ptxt) is True,
    }
    return checks, f"materials={mats}"


def a04_new_employment(svc: ApplyService):
    cid = "eval-a04"
    svc.run(cid, TURN1)
    out = svc.run(cid, "我是新就业人员，家庭人均月收入 5000 元，租房，本人办理")
    ap, plan = _apply(out), _plan_of(out)
    proc0 = ((plan.get("procedure") or [{}])[0].get("text") or "")
    checks = {
        "类型=新就业人员": (ap.get("slots") or [{}])[0].get("value") == "新就业人员",
        "路径首步=向用人单位提交": proc0.startswith("向用人单位提交"),
        "含申报渠道提示": any(n.get("label") == "申报渠道" for n in plan.get("eligibility_notes") or []),
        "仅 2 项材料": [m["name"] for m in plan.get("materials") or []] == ["承诺书", "身份证"],
    }
    return checks, f"proc0={proc0[:18]}"


def a05_migrant_worker(svc: ApplyService):
    cid = "eval-a05"
    svc.run(cid, TURN1)
    out = svc.run(cid, "我是外来务工人员，月收入 4000 元，无房，本人办理")
    ap, plan = _apply(out), _plan_of(out)
    proc0 = ((plan.get("procedure") or [{}])[0].get("text") or "")
    checks = {
        "类型=外来务工人员": (ap.get("slots") or [{}])[0].get("value") == "外来务工人员",
        "路径首步=向用人单位提交": proc0.startswith("向用人单位提交"),
        "status=planned": ap.get("status") == "planned",
    }
    return checks, f"type={(ap.get('slots') or [{}])[0].get('value')}"


def a06_multi_turn_fill(svc: ApplyService):
    cid = "eval-a06"
    svc.run(cid, TURN1)
    mid = svc.run(cid, "城市中等偏下收入住房困难家庭，本人办理")
    mid_missing = set(_apply(mid).get("missing") or [])
    out = svc.run(cid, "家庭人均月收入 1800 元，无房")
    checks = {
        "第二轮只缺收入/住房": mid_missing == {"income", "housing"},
        "补齐后生成方案": _apply(out).get("status") == "planned",
        "方案含 2 项材料": len(_plan_of(out).get("materials") or []) == 2,
    }
    return checks, f"mid_missing={sorted(mid_missing)}"


def a07_correction_replan(svc: ApplyService):
    cid = "eval-a07"
    svc.run(cid, TURN1)
    svc.run(cid, HOUSEHOLD)
    out = svc.run(cid, "不对，我是新就业人员")
    plan = _plan_of(out)
    proc0 = ((plan.get("procedure") or [{}])[0].get("text") or "")
    checks = {
        "槽位被更正": (_apply(out).get("slots") or [{}])[0].get("value") == "新就业人员",
        "方案按新类型重算": proc0.startswith("向用人单位提交"),
        "快照同步": (svc.snapshot(cid) or {}).get("slots", {}).get("applicant_type") == "新就业人员",
    }
    return checks, f"proc0={proc0[:18]}"


def a08_mid_task_qa(svc: ApplyService):
    cid = "eval-a08"
    svc.run(cid, TURN1)
    svc.run(cid, HOUSEHOLD)
    route_qa = svc.route(cid, "公租房申请需要哪些材料？")
    snap_after_qa = svc.snapshot(cid) or {}
    route_apply = svc.route(cid, "家庭人均月收入 2000 元")
    checks = {
        "办中问政策 → 走 RAG": route_qa == "qa",
        "任务状态保留": snap_after_qa.get("status") == "planned",
        "补充信息 → 继续办事": route_apply == "apply",
    }
    return checks, f"route_qa={route_qa} snapshot={(snap_after_qa.get('status'))}"


def a09_cancel_reset(svc: ApplyService):
    cid = "eval-a09"
    svc.run(cid, TURN1)
    out = svc.run(cid, "不办了")
    checks = {
        "status=cancelled": _apply(out).get("status") == "cancelled",
        "快照已清除": svc.snapshot(cid) is None,
        "之后问政策走 RAG": svc.route(cid, "公租房申请需要什么材料？") == "qa",
        "之后可重新发起": svc.route(cid, "我想申请公租房") == "apply",
    }
    return checks, ""


def a10_route_guard(svc: ApplyService | None = None):
    checks = {
        "我想申请公租房 → apply": ApplyService.is_apply_intent("我想申请公租房") is True,
        "帮我办理一下公租房申请 → apply": ApplyService.is_apply_intent("帮我办理一下公租房申请") is True,
        "公租房怎么申请 → qa": ApplyService.is_apply_intent("公租房怎么申请") is False,
        "我想咨询公租房怎么申请 → qa": ApplyService.is_apply_intent("我想咨询公租房怎么申请") is False,
        "公租房申请需要哪些材料？ → qa": ApplyService.is_apply_intent("公租房申请需要哪些材料？") is False,
        "我要办居住证(未接入) → qa": ApplyService.is_apply_intent("我要办居住证") is False,
    }
    return checks, "纯规则，无 LLM 调用"


def a11_stream_events(svc: ApplyService):
    events = list(svc.stream("eval-a11", TURN1))
    kinds = [e.get("type") for e in events]
    steps = [e.get("node") for e in events if e.get("type") == "step"]
    done = events[-1] if events else {}
    checks = {
        "首事件=step": bool(kinds) and kinds[0] == "step",
        "含 extract/ask 步骤": "extract" in steps and "ask" in steps,
        "有 token 事件": "token" in kinds,
        "done.mode=apply": done.get("mode") == "apply" and (done.get("apply") or {}).get("status") == "collecting",
        "done 带 conversation_id": done.get("conversation_id") == "eval-a11",
    }
    return checks, f"events={kinds}"




# ---------------- 事项二：个体工商户信息确认 ----------------
GETIHU_TURN1 = "我想确认个体工商户信息"
GETIHU_FULL = "首次办理涉税事宜，已实行两证整合，网上办理，刚领了营业执照"


def b01_getihu_first_turn(svc: ApplyService):
    out = svc.run("eval-b01", GETIHU_TURN1)
    ap = _apply(out)
    checks = {
        "matter=getihu": ap.get("matter_id") == "getihu",
        "status=collecting": ap.get("status") == "collecting",
        "缺 3 项": set(ap.get("missing") or []) == {"is_first_tax", "two_cert", "channel"},
        "一次列全 3 项": all(lb in out.get("answer", "") for lb in ("首次办理涉税事宜", "两证整合", "办理方式")),
    }
    return checks, f"missing={ap.get('missing')}"


def b02_getihu_plan(svc: ApplyService):
    cid = "eval-b02"
    svc.run(cid, GETIHU_TURN1)
    out = svc.run(cid, GETIHU_FULL)
    ap, plan = _apply(out), _plan_of(out)
    svc_info = plan.get("service_info") or {}
    checks = {
        "task=个体工商户信息确认": ap.get("task") == "个体工商户信息确认" and ap.get("status") == "planned",
        "0 材料 + 说明": plan.get("materials") == [] and "无需自备纸质材料" in (plan.get("materials_note") or ""),
        "3 步流程(受理/办理/反馈)": len(plan.get("procedure") or []) == 3
        and (plan.get("procedure") or [{}])[0].get("text", "").startswith("受理"),
        "即办件 1 工作日": (plan.get("time_limit") or {}).get("legal") == "1 个工作日",
        "办理地点=政务服务中心": len(svc_info.get("locations") or []) == 1
        and "锦绣路2号" in (svc_info.get("locations") or [""])[0],
        "咨询 12366 / 投诉 12345": svc_info.get("consult") == "12366" and svc_info.get("hotline") == "12345",
        "无需预检": plan.get("precheck_enabled") is False,
        "引用 ≥5 条": len(plan.get("citations") or []) >= 5,
        "两证整合/申报期限提示": {n.get("label") for n in plan.get("eligibility_notes") or []} >= {"两证整合", "申报期限"},
    }
    return checks, f"loc={len(svc_info.get('locations') or [])} cites={len(plan.get('citations') or [])}"


def b03_getihu_non_first_window(svc: ApplyService):
    cid = "eval-b03"
    svc.run(cid, GETIHU_TURN1)
    out = svc.run(cid, "不是首次办税，没有两证整合，去窗口办")
    plan = _plan_of(out)
    labels = {n.get("label"): n for n in plan.get("eligibility_notes") or []}
    checks = {
        "两证整合提示=需确认": (labels.get("两证整合") or {}).get("status") == "check",
        "非首次提示=需确认": (labels.get("首次办理涉税") or {}).get("status") == "check",
        "渠道=窗口办理": (_apply(out).get("slots") or [{}])[2].get("value") == "窗口办理",
        "现场办理提示": "现场办理" in labels,
    }
    return checks, ""


def b04_switch_matter(svc: ApplyService):
    cid = "eval-b04"
    svc.run(cid, TURN1)
    route = svc.route(cid, "我想确认个体工商户信息")
    out = svc.run(cid, "我想确认个体工商户信息")
    ap = _apply(out)
    snap = svc.snapshot(cid) or {}
    checks = {
        "切换事项 → apply": route == "apply",
        "新事项=个体工商户信息确认": ap.get("matter_id") == "getihu" and ap.get("task") == "个体工商户信息确认",
        "旧槽位已清空": snap.get("slots") == {},
        "重新追问 3 项": set(ap.get("missing") or []) == {"is_first_tax", "two_cert", "channel"},
    }
    return checks, f"route={route}"


CASES = [
    ("a01_first_turn", "首轮进入办事：一次列出 4 项缺失槽位", a01_first_turn),
    ("a02_household_plan", "户籍家庭：2 项材料 + 5 步路径 + 政策引用", a02_household_plan),
    ("a03_agent_authorization", "经办人代办：自动加授权委托书，预检自述可复用", a03_agent_authorization),
    ("a04_new_employment", "新就业人员：走「用人单位统一报送」路径", a04_new_employment),
    ("a05_migrant_worker", "外来务工人员：走「用人单位统一报送」路径", a05_migrant_worker),
    ("a06_multi_turn_fill", "分两轮补槽位：缺 2 项 → 补齐后出方案", a06_multi_turn_fill),
    ("a07_correction_replan", "改口纠错：槽位变更后方案重算且快照同步", a07_correction_replan),
    ("a08_mid_task_qa", "办中问政策：分流 RAG，任务状态保留，可续办", a08_mid_task_qa),
    ("a09_cancel_reset", "退出办理：清空快照，可回到问答/重新发起", a09_cancel_reset),
    ("a10_route_guard", "路由防误劫持：问题式表达不进入办事", a10_route_guard),
    ("a11_stream_events", "流式事件：step → token → done 协议", a11_stream_events),
    ("b01_getihu_first_turn", "个体工商户：首轮进入办事，一次列 3 项槽位", b01_getihu_first_turn),
    ("b02_getihu_plan", "个体工商户：0 材料 + 3 步流程 + 地点/12366 + 无需预检", b02_getihu_plan),
    ("b03_getihu_non_first_window", "个体工商户：非首次/未两证整合/窗口办理的核对提示", b03_getihu_non_first_window),
    ("b04_switch_matter", "切换事项：办中改说「个体工商户」→ 清空重开", b04_switch_matter),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="data/eval/apply_report.md")
    args = ap.parse_args()

    svc = build_service()
    cases = CASES[: args.limit] if args.limit else CASES
    rows, failures = [], []
    t0 = time.perf_counter()
    for i, (cid, name, fn) in enumerate(cases, 1):
        t = time.perf_counter()
        try:
            checks, note = fn(svc)
        except Exception as exc:  # noqa: BLE001
            checks, note = {f"异常: {type(exc).__name__}": False}, str(exc)[:120]
        cost = time.perf_counter() - t
        ok = bool(checks) and all(checks.values())
        bad = [k for k, v in checks.items() if not v]
        rows.append((cid, name, ok, cost, checks, note))
        if not ok:
            failures.append((cid, bad, note))
        print(f"[{i:02d}/{len(cases)}] {'✓' if ok else '✗'} {cid} {cost:.1f}s" + (f" 失败={bad}" if bad else ""))

    total = time.perf_counter() - t0
    passed = sum(1 for r in rows if r[2])
    lines = [
        "# 边聊边办（公租房申请）评测报告",
        "",
        f"- 共 {len(rows)} 个场景，通过 **{passed}/{len(rows)}**；总耗时 {total:.1f}s（真实 LLM + 混合检索）",
        "- 评测对象：`ApplyService`（槽位抽取 → 追问/方案 → 引用），脚本化用户逐轮发言；判定为确定性断言，不依赖 LLM 裁判",
        "",
        "| 场景 | 用例 | 结果 | 耗时 | 判定项 | 备注 |",
        "|---|---|---|---|---|---|",
    ]
    for cid, name, ok, cost, checks, note in rows:
        ck = "、".join(("✓" if v else "✗") + k for k, v in checks.items())
        lines.append(f"| {cid} | {name} | {'✅' if ok else '❌'} | {cost:.1f}s | {ck} | {note} |")
    lines.append("")
    lines.append("## 未通过明细")
    if not failures:
        lines.append("")
        lines.append("无")
    else:
        for cid, bad, note in failures:
            lines.append(f"- **{cid}**：失败项 {bad}；{note}")
    lines.append("")
    lines.append(f"> 说明：{len(rows)} 个场景为脚本化小样本（覆盖两事项首轮收集、公租房两类路径、代办授权、纠错、办中问答、退出、切换事项与路由防误劫持），")
    lines.append("> 只说明状态机与方案生成逻辑正确，不代表真实用户泛化；方案中的资格结论一律标注「需窗口核定」，不代替审批。")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告已写入 {out_path}")


if __name__ == "__main__":
    main()
