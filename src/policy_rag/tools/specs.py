"""OpenAI tools JSON Schema：从 Pydantic 模型生成，避免手抄 schema 与实现不一致。

新增工具步骤：在 `policy_tools.py` 写实现 → 在 `TOOL_SPECS` 注册参数模型与描述。
"""

from typing import Literal

from pydantic import BaseModel, Field


class SearchPolicyArgs(BaseModel):
    query: str = Field(description="用户问题或检索关键词，例如「公租房申请需要哪些材料」")
    matter: str = Field(default="", description="可选事项 ID：gongzufang / getihu；留空则从 query 推断")


class ListMaterialsArgs(BaseModel):
    matter: Literal["gongzufang", "getihu"] = Field(description="事项 ID：gongzufang（公租房申请）或 getihu（个体工商户信息确认）")


class ServiceInfoArgs(BaseModel):
    matter: Literal["gongzufang", "getihu"] = Field(description="事项 ID：gongzufang 或 getihu")


class DetectMatterArgs(BaseModel):
    text: str = Field(description="用户输入，例如「我想申请公租房」")


class CreateDraftArgs(BaseModel):
    matter: Literal["gongzufang", "getihu"] = Field(description="事项 ID：gongzufang（公租房申请）或 getihu（个体工商户信息确认）")
    applicant_type: str = Field(default="", description="申请人类型/情形，例如「本市户籍住房困难家庭」「新就业人员」")
    note: str = Field(default="", description="备注，例如办理方式 / 用户补充说明")
    request_id: str = Field(default="", description="幂等键：同一次请求重试传相同值避免重复创建；留空自动生成")


class ConfirmDraftArgs(BaseModel):
    confirm_token: str = Field(description="create_checklist_draft 返回的 confirm_token（人工确认后调用）")


class ListDraftsArgs(BaseModel):
    pass


# name -> (参数模型, 工具描述, 是否只读)
TOOL_SPECS: dict[str, tuple[type[BaseModel], str, bool]] = {
    "search_policy": (SearchPolicyArgs, "检索政务政策知识库，返回命中的政策原文分块（引用号、分节、分数与文本；无结果时明确说明）", True),
    "list_materials": (ListMaterialsArgs, "列出某个事项需要的办理材料；无需材料时返回空数组与说明", True),
    "get_service_info": (ServiceInfoArgs, "查询办理地点、办公时间与咨询/监督电话", True),
    "detect_matter": (DetectMatterArgs, "从用户输入识别事项 ID（gongzufang / getihu / unknown）", True),
    "create_checklist_draft": (CreateDraftArgs, "（写操作·两阶段）生成材料清单草稿：先返回待确认预览+confirm_token，确认后才保存（当前进程内存储）；request_id 幂等", False),
    "confirm_checklist_draft": (ConfirmDraftArgs, "（写操作）确认材料清单草稿（凭 confirm_token 保存；当前进程内存储；重复确认幂等）", False),
    "list_checklist_drafts": (ListDraftsArgs, "列出当前进程内保存的材料清单草稿（只读）", True),
}


def openai_tools() -> list[dict]:
    """生成 OpenAI Chat Completions 的 tools 参数。"""
    out: list[dict] = []
    for name, (model, desc, _readonly) in TOOL_SPECS.items():
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": model.model_json_schema(),
                },
            }
        )
    return out


def tool_names() -> list[str]:
    return list(TOOL_SPECS)
