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


# name -> (参数模型, 工具描述, 是否只读)
TOOL_SPECS: dict[str, tuple[type[BaseModel], str, bool]] = {
    "search_policy": (SearchPolicyArgs, "检索政务政策知识库，返回事项、材料、条件、时限、办理地点与咨询电话", True),
    "list_materials": (ListMaterialsArgs, "列出某个事项需要的办理材料；无需材料时返回空数组与说明", True),
    "get_service_info": (ServiceInfoArgs, "查询办理地点、办公时间与咨询/监督电话", True),
    "detect_matter": (DetectMatterArgs, "从用户输入识别事项 ID（gongzufang / getihu / unknown）", True),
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
