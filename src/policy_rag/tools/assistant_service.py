"""AI 工具助手：把 Function Calling 循环、人工审批与草稿落库串成产品 API 闭环。"""

import json
import uuid
from typing import Any

from policy_rag.tools.policy_tools import (
    call_tool,
    configure_draft_store,
    configure_retriever,
    get_draft_store,
    list_materials,
    normalize_matter,
)
from policy_rag.tools.tool_loop import ToolLoopResult, run_tool_loop


class AssistantService:
    """工具助手的应用服务。

    一次写操作的状态机：

    `run()` → 模型请求写工具 → 返回 `pending_confirmation` 并持久化审批单
    → `confirm(approved=True)` 原子抢占 `pending → executing`
    → 执行工具（create 后自动用 confirm_token 完成业务确认）→ `approved`
    → `GET /assistant/drafts` 可查询已保存草稿。

    写工具只根据服务端保存的审批单执行，不信任客户端再次提交的 tool/args。
    """

    def __init__(
        self,
        settings,
        llm,
        retriever,
        approvals,
        drafts=None,
        executor=call_tool,
        approval_ttl_seconds: float = 1800.0,
    ):
        self.settings = settings
        self.llm = llm
        self.retriever = retriever
        self.approvals = approvals
        self.drafts = drafts if drafts is not None else get_draft_store()
        self.executor = executor
        self.approval_ttl_seconds = float(approval_ttl_seconds)
        configure_draft_store(self.drafts)
        configure_retriever(retriever)

    @property
    def backend(self) -> dict[str, str]:
        return {
            "draft_store": getattr(self.drafts, "backend", "memory"),
            "approval_store": getattr(self.approvals, "backend", "memory"),
        }

    def _json_obj(self, raw: Any) -> dict:
        if isinstance(raw, dict):
            return raw
        try:
            value = json.loads(raw or "{}")
            return value if isinstance(value, dict) else {"value": value}
        except (TypeError, ValueError):
            return {"raw": str(raw)}

    def _trace(self, result: ToolLoopResult) -> list[dict]:
        return [dict(record.__dict__) for record in result.tool_calls]

    def _preview_for(self, tool_name: str, arguments: dict) -> dict:
        if tool_name == "create_checklist_draft":
            mid = normalize_matter(arguments.get("matter"))
            if mid:
                try:
                    data = json.loads(list_materials(mid))
                    return {
                        "kind": "checklist_draft",
                        "matter": mid,
                        "matter_name": data.get("name") or "",
                        "materials": data.get("materials") or [],
                        "materials_note": data.get("note") or "",
                        "applicant_type": arguments.get("applicant_type") or "",
                        "note": arguments.get("note") or "",
                    }
                except (TypeError, ValueError):
                    pass
            return {
                "kind": "checklist_draft",
                "matter": arguments.get("matter") or "",
                "matter_name": "",
                "materials": [],
                "materials_note": "提交后将生成材料清单草稿",
            }
        if tool_name == "confirm_checklist_draft":
            return {
                "kind": "confirm_draft",
                "message": "将确认并保存指定材料清单草稿",
            }
        return {"kind": "write_operation", "message": f"将执行写操作：{tool_name}"}

    def _approval_response(self, approval: dict, reused: bool = False) -> dict:
        row = {k: v for k, v in approval.items() if not k.startswith("_")}
        status = row.get("status") or "pending"
        public_status = "pending_confirmation" if status == "pending" else status
        pending = None
        if status == "pending":
            pending = {
                "confirmation_id": row["approval_id"],
                "tool": row["tool_name"],
                "arguments": row.get("arguments") or {},
                "preview": row.get("preview") or {},
                "expires_at": row.get("expires_at"),
            }
        return {
            "status": public_status,
            "request_id": row.get("request_id") or "",
            "answer": row.get("answer") or "",
            "tool_trace": row.get("tool_trace") or [],
            "pending_confirmation": pending,
            "approval": row,
            "result": row.get("result"),
            "reused": bool(reused),
            "backend": self.backend,
        }

    def run(self, question: str, request_id: str | None = None) -> dict:
        question = (question or "").strip()
        if not question:
            raise ValueError("question 不能为空")
        rid = (request_id or "").strip() or ("asst-" + uuid.uuid4().hex[:16])

        existing = self.approvals.get_by_request(rid)
        if existing is not None:
            return self._approval_response(existing, reused=True)

        result = run_tool_loop(
            question,
            llm=self.llm,
            executor=self.executor,
            confirm_write=None,
        )
        trace = self._trace(result)
        pending = result.pending_confirmation
        if not pending:
            return {
                "status": "completed",
                "request_id": rid,
                "answer": result.answer,
                "tool_trace": trace,
                "pending_confirmation": None,
                "approval": None,
                "result": None,
                "reused": False,
                "backend": self.backend,
            }

        tool_name = str(pending.get("tool") or "")
        arguments = dict(pending.get("arguments") or {})
        if tool_name == "create_checklist_draft" and not arguments.get("request_id"):
            arguments["request_id"] = rid
        if trace and trace[-1].get("name") == tool_name:
            trace[-1]["arguments"] = arguments

        preview = self._preview_for(tool_name, arguments)
        created = self.approvals.create(
            question=question,
            tool_name=tool_name,
            arguments=arguments,
            preview=preview,
            tool_trace=trace,
            answer=result.answer,
            request_id=rid,
            ttl_seconds=self.approval_ttl_seconds,
        )
        return self._approval_response(created["approval"], reused=created["reused"])

    def confirm(self, confirmation_id: str, approve: bool, note: str = "") -> dict | None:
        decided = self.approvals.decide(confirmation_id, approve, note)
        if decided is None:
            return None
        transitioned = bool(decided.pop("_transitioned", False))
        if not transitioned:
            return self._approval_response(decided, reused=True)

        status = decided.get("status")
        tool_name = decided.get("tool_name") or ""
        trace = [dict(item) for item in (decided.get("tool_trace") or [])]
        if status == "rejected":
            for row in reversed(trace):
                if row.get("name") == tool_name:
                    row.update(ok=False, confirmed=False, error="用户拒绝写操作")
                    break
            finished = self.approvals.finish(
                confirmation_id,
                "rejected",
                decided.get("result"),
                decided.get("answer") or "已取消，本次未保存任何草稿。",
                trace,
            )
            return self._approval_response(finished or decided, reused=False)
        if status != "executing":
            return self._approval_response(decided, reused=False)

        final_status = "failed"
        answer = "写操作执行失败。"
        result_payload: dict[str, Any]
        try:
            first_raw = self.executor(tool_name, decided.get("arguments") or {})
            first = self._json_obj(first_raw)
            preview_public = {k: v for k, v in first.items() if k != "confirm_token"}
            first_error = str(first.get("error") or "")
            for row in reversed(trace):
                if row.get("name") == tool_name:
                    row.update(
                        ok=not first_error,
                        confirmed=True,
                        error=first_error,
                        result=json.dumps(preview_public, ensure_ascii=False),
                    )
                    break
            if first.get("error"):
                result_payload = {"tool_result": first}
                answer = f"写操作执行失败：{first['error']}"
            elif tool_name == "create_checklist_draft" and first.get("confirm_token"):
                second_raw = self.executor(
                    "confirm_checklist_draft", {"confirm_token": first["confirm_token"]}
                )
                second = self._json_obj(second_raw)
                second_error = str(second.get("error") or "")
                trace.append(
                    {
                        "round": trace[-1].get("round", 0) if trace else 0,
                        "name": "confirm_checklist_draft",
                        "arguments": {"confirm_token": "***"},
                        "ok": not second_error,
                        "result": json.dumps(second, ensure_ascii=False),
                        "error": second_error,
                        "requires_confirmation": True,
                        "confirmed": True,
                    }
                )
                if second.get("error"):
                    result_payload = {"preview": preview_public, "confirm": second}
                    answer = f"草稿确认失败：{second['error']}"
                else:
                    draft = second.get("draft") or {}
                    result_payload = {
                        "preview": preview_public,
                        "draft": draft,
                        "confirm_status": second.get("status") or "confirmed",
                    }
                    name = draft.get("matter_name") or "材料清单"
                    final_status = "approved"
                    answer = f"已确认并保存「{name}」草稿。"
            else:
                final_status = "approved"
                result_payload = {"tool_result": first}
                answer = "写操作已完成。"
        except Exception as exc:  # noqa: BLE001 - 审批执行异常必须转可审计失败态
            result_payload = {"error": f"{type(exc).__name__}: {exc}"}
            answer = f"写操作执行失败：{type(exc).__name__}: {exc}"
            for row in reversed(trace):
                if row.get("name") == tool_name:
                    row.update(ok=False, confirmed=True, error=answer)
                    break

        finished = self.approvals.finish(
            confirmation_id, final_status, result_payload, answer, trace
        )
        if finished is None:
            return None
        return self._approval_response(finished, reused=False)

    def list_drafts(self, limit: int = 50) -> dict:
        limit = max(1, min(int(limit or 50), 200))
        drafts = self.drafts.list_drafts(limit=limit)
        return {
            "drafts": drafts,
            "total": len(drafts),
            "confirmed": sum(1 for d in drafts if d.get("status") == "confirmed"),
            "backend": self.backend["draft_store"],
        }

    def list_approvals(self, limit: int = 30) -> dict:
        limit = max(1, min(int(limit or 30), 200))
        rows = self.approvals.list(limit=limit)
        return {
            "approvals": rows,
            "total": len(rows),
            "backend": self.backend["approval_store"],
        }
