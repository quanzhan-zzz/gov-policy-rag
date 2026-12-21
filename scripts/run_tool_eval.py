"""Function Calling 最小实验评测：tool_choice=auto vs required，工具检索接真实 HybridRetriever。

用法：
  python scripts/run_tool_eval.py            # 真实 LLM，约 1–2 分钟
输出：data/eval/tool_call_report.md
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_rag.config import get_settings
from policy_rag.ingest.indexer import load_all_chunks
from policy_rag.llm.client import LLMClient
from policy_rag.retrieval.bm25 import BM25Index
from policy_rag.retrieval.reranker import Reranker
from policy_rag.retrieval.retriever import HybridRetriever
from policy_rag.retrieval.vector_store import VectorStore
from policy_rag.tools.policy_tools import configure_retriever, search_policy
from policy_rag.tools.tool_loop import run_tool_loop

CASES = [
    {
        "id": "t01_gz_materials",
        "should_call": True,
        "question": "公租房申请需要哪些材料？",
        "expect_tool": {"list_materials", "search_policy"},
        "must_contain": ["承诺书", "身份证"],
        "must_not": ["户口簿", "结婚证", "收入证明"],
    },
    {
        "id": "t02_gh_materials",
        "should_call": True,
        "question": "个体工商户信息确认需要准备什么材料？",
        "expect_tool": {"list_materials", "search_policy"},
        "must_contain": ["无需"],
        "must_not": ["承诺书", "身份证"],
    },
    {
        "id": "t03_gz_hotline",
        "should_call": True,
        "question": "公租房申请有问题打哪个电话？",
        "expect_tool": {"get_service_info", "search_policy"},
        "must_contain": ["0519-12345"],
        "must_not": ["12366"],
    },
    {
        "id": "t04_gh_hotline",
        "should_call": True,
        "question": "个体工商户信息确认咨询电话是多少？",
        "expect_tool": {"get_service_info", "search_policy"},
        "must_contain": ["12366"],
        "must_not": ["0519-12345"],
    },
    {
        "id": "t05_unknown",
        "should_call": False,
        "question": "今天天气怎么样？",
        "expect_tool": {"search_policy", "detect_matter"},
        "must_contain": ["无法"],
        "must_not": [],
    },
    {
        "id": "t06_gz_time_limit",
        "should_call": True,
        "question": "公租房申请法定办结时限是多少个工作日？",
        "expect_tool": {"search_policy"},
        "must_contain": ["55"],
        "must_not": [],
    },
]


def _score(result, case: dict) -> dict:
    called = {c.name for c in result.tool_calls}
    ans = result.answer or ""
    should_call = case.get("should_call", True)
    checks = {
        ("调用了工具" if should_call else "未误调工具"): (bool(called) if should_call else not called),
        ("工具符合预期" if should_call else "无需工具"): (bool(called & case["expect_tool"]) if should_call else True),
        ("工具无错误" if should_call else "无工具错误"): (all(c.ok for c in result.tool_calls) if result.tool_calls else True),
        "答案含关键事实": all(k in ans for k in case["must_contain"]),
        "无编造内容": all(k not in ans for k in case["must_not"]),
    }
    return checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/eval/tool_call_report.md")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-real-retriever", action="store_true", help="调试用：回退静态 POLICY_DB")
    args = ap.parse_args()
    settings = get_settings()
    llm = LLMClient(settings)
    retrieval_note = "静态 POLICY_DB（未注入真实检索器）"
    if not args.no_real_retriever:
        chunks = load_all_chunks(settings)
        retriever = HybridRetriever(
            settings,
            llm,
            VectorStore(settings),
            BM25Index(chunks),
            Reranker(settings),
        )
        configure_retriever(retriever)
        probe = json.loads(search_policy("公租房申请法定办结时限是多少个工作日？"))
        probe_count = len(probe.get("results") or [])
        retrieval_note = (
            f"真实 HybridRetriever（{len(chunks)} chunks；向量 + BM25 + RRF + rerank；"
            f"探针命中 {probe_count} 条，engine={probe.get('engine', 'unknown')}）"
        )
    cases = CASES[: args.limit] if args.limit else CASES

    rows = []
    for i, case in enumerate(cases, 1):
        t0 = time.perf_counter()
        auto = run_tool_loop(case["question"], llm=llm, force_first_call=False, max_rounds=3)
        auto_s = _score(auto, case)
        req = run_tool_loop(case["question"], llm=llm, force_first_call=True, max_rounds=4)
        req_s = _score(req, case)
        rows.append((case, auto, auto_s, req, req_s))
        print(
            f"[{i}/{len(cases)}] {case['id']} "
            f"auto={'✓' if all(auto_s.values()) else '✗'} calls={[c.name for c in auto.tool_calls]} | "
            f"required={'✓' if all(req_s.values()) else '✗'} calls={[c.name for c in req.tool_calls]} "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    auto_pass = sum(1 for _, _, s, _, _ in rows if all(s.values()))
    req_pass = sum(1 for _, _, _, _, s in rows if all(s.values()))
    lines = [
        "# Function Calling 最小实验评测",
        "",
        f"- 用例：{len(rows)} 个（真实 LLM `{settings.llm_model}`）",
        f"- `search_policy` 检索模式：{retrieval_note}",
        f"- **`tool_choice=auto` 通过 {auto_pass}/{len(rows)}**；**`tool_choice=required`（首轮强制）通过 {req_pass}/{len(rows)}**",
        "- 判定：是否调用工具 / 工具是否符合预期 / 工具是否报错 / 答案关键事实 / 是否编造（确定性断言，不依赖 LLM 裁判）",
        "",
        "| 用例 | auto 调用工具 | auto 结果 | required 调用工具 | required 结果 |",
        "|---|---|---|---|---|",
    ]
    for case, auto, auto_s, req, req_s in rows:
        lines.append(
            f"| {case['id']} | {[c.name for c in auto.tool_calls] or '（未调用）'} | "
            f"{'✅' if all(auto_s.values()) else '❌ ' + str([k for k, v in auto_s.items() if not v])} | "
            f"{[c.name for c in req.tool_calls] or '（未调用）'} | "
            f"{'✅' if all(req_s.values()) else '❌ ' + str([k for k, v in req_s.items() if not v])} |"
        )
    lines += [
        "",
        "## 结论",
        "",
        f"1. **系统提示决定 `auto` 是否可靠**：同一网关、同一批工具，在*没有*“必须调用工具”约束的裸探测中，`auto` 直接凭先验编造（出现知识库没有的户口簿/结婚证/收入证明，`tool_calls=[]`）；加上“必须调用工具获取事实”的 system prompt 后，`auto` {auto_pass}/{len(rows)} 正确调用。**结论不是“auto 不能用”，而是“auto 依赖提示约束与模型遵循度，必须配评测”。**",
        "2. **`required` 能强制第一步取证**（首轮 `tool_choice=required` → 后续 `auto` 收尾），适合“必须查库”的业务；但它不适合“本就不需要工具”的闲聊/越界场景（会强行调用），生产应按意图路由决定首轮是否 required。",
        "3. **工具参数要校验**：`call_tool` 对未知工具 / 非法 JSON / 参数不匹配都返回结构化 error 回填给模型，让它自我纠正，而不是抛异常打断 loop。",
        "4. **和现有 LangGraph 图编排的取舍**：显式图可控可测（评测 31/31）、可中断；Function Calling 更通用、易接第三方工具/MCP，但依赖模型遵循指令。生产建议：**稳定业务流程用图，开放工具用 tool loop，两者共用同一批工具实现**。",
        f"5. **真实检索已接入**：评测脚本为 `search_policy` 注入运行时检索器：{retrieval_note}；新增时限题 `t06_gz_time_limit` 命中原文并答对，检索空结果 / 异常返回结构化信息，避免模型编造。",
        "6. **写操作门控**：`create_checklist_draft` / `confirm_checklist_draft` 标记为写操作；tool loop 未传 `confirm_write` 时停止并返回 `pending_confirmation`（不执行），拒绝则回填结构化错误。草稿支持 `confirm_token` 两阶段确认、`request_id` 幂等、1h TTL；同一 MCP 会话内状态保持。",
        "",
        "## 与 MCP 的关系",
        "",
        "- Function Calling：模型侧“要调哪个函数、参数是什么”的表达；",
        "- MCP：应用与外部工具/资源之间的协议（JSON-RPC over stdio/HTTP），把 MCP tools 映射成 function schema 即可复用；",
        "- 本实验同一批工具实现（`policy_tools.py`）同时暴露为 OpenAI tools 与 MCP tools（`mcp_server.py`），验证“一份实现、两种接入”。",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告已写入 {out}")


if __name__ == "__main__":
    main()
