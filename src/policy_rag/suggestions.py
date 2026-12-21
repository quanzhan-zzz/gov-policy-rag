"""猜你想问：确定性的追问推荐（模板库，0 额外 LLM 调用）。

按问题/回答里的话题（公租房 / 个体工商户）从「知识库确实能回答」的追问里选 2–3 条，
剔除与原问题重复/高度相似的；越界问题不推荐（前端走转人工出口）。
"""

import re

_STRIP_RE = re.compile(r"[\s，。？！、,.?!：:；;（）()「」【】\"'“”]")

HOUSING_FOLLOWUPS = (
    "公租房申请需要哪些材料？",
    "公租房申请的受理条件是什么？",
    "公租房申请法定办结时限是多少？",
    "公租房申请去哪里办理？",
    "公租房申请怎么办理？",
    "经办人代办需要授权委托书吗？",
)
GETIHU_FOLLOWUPS = (
    "个体工商户信息确认需要哪些材料？",
    "个体工商户信息确认的受理条件是什么？",
    "个体工商户信息确认怎么办理？",
    "个体工商户信息确认要收费吗？",
    "两证整合个体工商户登记信息确认的申请条件？",
)
DEFAULT_FOLLOWUPS = (
    "公租房申请需要哪些材料？",
    "个体工商户信息确认怎么办理？",
    "公租房申请法定办结时限是多少？",
)


def _norm(text: str) -> str:
    return _STRIP_RE.sub("", text or "")


def _too_similar(question: str, candidate: str) -> bool:
    a, b = _norm(question), _norm(candidate)
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    return bool(inter) and inter / max(1, min(len(sa), len(sb))) >= 0.8


def suggest_followups(
    question: str,
    intent: str = "",
    answer: str = "",
    limit: int = 3,
) -> list[str]:
    """按话题选追问：公租房 / 个体工商户；无话题时回落到知识库通用问题。"""
    if intent == "out_of_scope":
        return []
    text = f"{question or ''}\n{(answer or '')[:200]}"
    if "公租房" in text:
        bank = HOUSING_FOLLOWUPS
    elif "个体工商户" in text or "个体户" in text:
        bank = GETIHU_FOLLOWUPS
    else:
        bank = DEFAULT_FOLLOWUPS
    picks: list[str] = []
    for basis in (bank, DEFAULT_FOLLOWUPS):
        for cand in basis:
            if cand in picks or _too_similar(question, cand):
                continue
            picks.append(cand)
            if len(picks) >= limit:
                return picks
    return picks[:limit]
