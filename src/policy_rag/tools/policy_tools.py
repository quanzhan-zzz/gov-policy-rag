"""工具实现：政策检索 / 材料清单 / 办理指引 / 事项识别。

设计原则：
- **纯函数 + 结构化返回值**：便于单测、便于直接映射成 MCP tool / OpenAI function；
- **错误也是结构化数据**（返回 `{"error": ...}` 而不是抛异常），让模型能读到并自行纠正参数；
- **不在这里调 LLM**：工具只做确定性查询，避免 tool 内部再套一层生成导致不可控。
"""

import json
import re
from typing import Any, Literal

MatterId = Literal["gongzufang", "getihu"]

MATTER_ALIASES: dict[str, MatterId] = {
    "gongzufang": "gongzufang",
    "公租房": "gongzufang",
    "公租房申请": "gongzufang",
    "getihu": "getihu",
    "个体户": "getihu",
    "个体工商户": "getihu",
    "个体工商户信息确认": "getihu",
}

POLICY_DB: dict[str, dict[str, Any]] = {
    "gongzufang": {
        "name": "公租房申请",
        "materials": ["承诺书", "身份证"],
        "materials_note": "",
        "conditions": "家庭住房、收入和财产方面须符合所在地市、县人民政府规定的保障条件（具体收入线以当地公布为准）",
        "time_limit": "法定办结 55 个工作日，承诺办结 54 个工作日",
        "locations": "常州市天宁区红梅街道便民服务中心等 14 个街道窗口",
        "hotline": "0519-12345",
        "source": "公租房申请_详版",
    },
    "getihu": {
        "name": "个体工商户信息确认",
        "materials": [],
        "materials_note": "该事项政策原文办理材料表为空：无需自备纸质材料",
        "conditions": "个体工商户首次办理涉税事宜时，对税务机关依据外部信息交换系统获取的登记表单信息及其他税务管理信息进行确认",
        "time_limit": "即办件：法定办结 1 个工作日，承诺办结 1 个工作日",
        "locations": "常州市政务服务中心一号楼二楼办税服务厅 1-16 号综合服务窗口",
        "hotline": "12366",
        "source": "个体工商户信息确认_详版",
    },
}


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def normalize_matter(matter: str | None, query: str = "") -> str | None:
    """把 `gongzufang` / `公租房` / `个体户` 等写法统一；未知返回 None。"""
    for raw in (matter or "", query or ""):
        s = (raw or "").strip()
        if not s:
            continue
        if s in MATTER_ALIASES:
            return MATTER_ALIASES[s]
        if "公租房" in s:
            return "gongzufang"
        if "个体" in s or "两证" in s or "12366" in s:
            return "getihu"
    return None


def search_policy(query: str, matter: str = "") -> str:
    """检索政务政策知识库，返回事项、材料、条件、时限、办理地点与咨询电话（结构化 JSON 字符串）。

    Args:
        query: 用户问题或检索关键词，例如「公租房申请需要哪些材料」。
        matter: 可选事项 ID：gongzufang / getihu；留空则从 query 推断。
    """
    mid = normalize_matter(matter, query)
    if mid is None:
        return _dump(
            {
                "error": "无法确定事项，请补充「公租房」或「个体工商户」",
                "available_matters": ["gongzufang", "getihu"],
            }
        )
    data = POLICY_DB[mid]
    return _dump({"matter": mid, "query": query, **data})


def list_materials(matter: MatterId) -> str:
    """列出某个事项需要的办理材料；无需材料时返回空数组与说明。

    Args:
        matter: 事项 ID，只能是 gongzufang（公租房申请）或 getihu（个体工商户信息确认）。
    """
    mid = normalize_matter(matter)
    if mid is None:
        return _dump({"error": f"未知事项：{matter}", "available_matters": ["gongzufang", "getihu"]})
    data = POLICY_DB[mid]
    return _dump(
        {
            "matter": mid,
            "name": data["name"],
            "materials": data["materials"],
            "note": data["materials_note"],
            "source": data["source"],
        }
    )


def get_service_info(matter: MatterId) -> str:
    """查询办理地点、办公时间与咨询/监督电话。

    Args:
        matter: 事项 ID：gongzufang 或 getihu。
    """
    mid = normalize_matter(matter)
    if mid is None:
        return _dump({"error": f"未知事项：{matter}", "available_matters": ["gongzufang", "getihu"]})
    data = POLICY_DB[mid]
    return _dump(
        {
            "matter": mid,
            "locations": data["locations"],
            "hours": "周一至周五 上午 9:00-12:00，下午 13:00-17:00（法定节假日除外）",
            "consult_hotline": data["hotline"],
            "source": data["source"],
        }
    )


def detect_matter(text: str) -> str:
    """从一句话里识别事项 ID（gongzufang / getihu / unknown）。用于路由，不调用 LLM。

    Args:
        text: 用户输入，例如「我想申请公租房」。
    """
    mid = normalize_matter("", text)
    return _dump({"matter": mid or "unknown", "text": text[:120]})


# 工具注册表：name -> (callable, 是否只读)
TOOL_REGISTRY = {
    "search_policy": (search_policy, True),
    "list_materials": (list_materials, True),
    "get_service_info": (get_service_info, True),
    "detect_matter": (detect_matter, True),
}


def call_tool(name: str, arguments: dict[str, Any] | str | None) -> str:
    """按名字调用工具，做参数校验并返回 JSON 字符串；任何错误都转成结构化错误。"""
    fn_entry = TOOL_REGISTRY.get(name)
    if fn_entry is None:
        return _dump({"error": f"未知工具：{name}", "available_tools": sorted(TOOL_REGISTRY)})
    fn, _readonly = fn_entry
    args = arguments
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError as exc:
            return _dump({"error": f"arguments 不是合法 JSON：{exc.msg}"})
    if not isinstance(args, dict):
        return _dump({"error": "arguments 必须是 JSON object"})
    try:
        return fn(**args)
    except TypeError as exc:
        return _dump({"error": f"参数不匹配：{exc}"})
    except Exception as exc:  # noqa: BLE001 - 工具错误要回给模型，不能打断 loop
        return _dump({"error": f"{type(exc).__name__}: {exc}"})
