"""边聊边办 · 事项配置（Matter）：槽位 + 规则抽取 + 方案生成（材料/路径/条件/时限/办理指引）。

已接入两个事项（对应知识库里的两篇政策）：
- gongzufang  公租房申请（常州，《公租房申请_详版》）
- getihu      个体工商户信息确认（常州，国家税务总局常州市税务局，《个体工商户信息确认_详版》）

通用流程（槽位追问 / 一次问全 / 方案卡片 / 预检入口）在 `ApplyNodes` 与 `ApplyService`；
事项差异（槽位、规则、材料/流程/时限/引用关键词）全部收在这里 —— 新增事项 = 加一个 Matter 配置。
"""

import re
from dataclasses import dataclass, field
from typing import Any, Callable

DEFAULT_MATTER_ID = "gongzufang"

# =====================================================================
# 事项一：公租房申请
# =====================================================================
HOME_TYPE = "城市中等偏下收入住房困难家庭"
NEW_EMPLOYED = "新就业人员"
MIGRANT_WORKER = "外来务工人员"
APPLICANT_TYPES = (HOME_TYPE, NEW_EMPLOYED, MIGRANT_WORKER)


def _gz_rule_applicant_type(text: str) -> str:
    """取最后一次被肯定提到的类型（处理「不是新就业，是外来务工」这类改口）。"""
    hits: list[tuple[int, str]] = []
    table = (
        ("新就业", NEW_EMPLOYED),
        ("外来务工", MIGRANT_WORKER),
        ("务工人员", MIGRANT_WORKER),
        ("中等偏下", HOME_TYPE),
        ("住房困难", HOME_TYPE),
        ("低收入家庭", HOME_TYPE),
        ("低保家庭", HOME_TYPE),
        ("户籍家庭", HOME_TYPE),
    )
    for kw, val in table:
        start = 0
        while True:
            i = text.find(kw, start)
            if i < 0:
                break
            start = i + len(kw)
            prefix = text[max(0, i - 4):i]
            if re.search(r"(不是|不属于|并非|非)\s*$", prefix):
                continue  # 「不是新就业人员」
            hits.append((i, val))
    if not hits:
        return ""
    hits.sort()
    return hits[-1][1]


def _gz_rule_contact_agent(text: str) -> str:
    """是否委托经办人代办；否定句「无经办人代办 / 本人办理」判否，「由经办人代办」判是。"""
    for clause in re.split(r"[，。；,;！？!?\n]", text or ""):
        c = clause.strip()
        if not c:
            continue
        if re.search(r"(无|没有|没|不需要|不用|无需|不找|不是|不委托|不请).{0,6}(经办人|代办|委托)", c):
            return "否"
        m = re.search(r"(本人|自己|亲自).{0,2}(办理|去办|申请|办|提交)", c)
        if m and not re.search(r"(不需要|不用|不).{0,3}$", c[: m.start()]):
            return "否"
        if c.endswith(("吗", "呢", "么")):
            continue  # 问句不当作肯定陈述
        if re.search(
            r"(由|让|找|请|委托|通过|安排).{0,4}(经办人|代办|他人)|"
            r"经办人.{0,2}代办|代办.{0,2}申请|委托.{0,2}(代办|办理|他人|代理)|"
            r"(有|需要|要).{0,2}(经办人|代办)",
            c,
        ):
            return "是"
    return ""


def _gz_rule_income(text: str) -> str:
    if re.search(r"(暂无收入|无收入|没有收入|零收入|无固定收入)", text or ""):
        return "暂无收入"
    m = re.search(
        r"(?:家庭人均月收入|人均月收入|家庭月收入|月收入|收入)[^\d\n]{0,8}(\d+(?:\.\d+)?)\s*(万|千|元|块)?",
        text or "",
    )
    if not m:
        return ""
    num = m.group(1)
    unit = m.group(2) or "元"
    return f"{num}{unit}/月"


def _gz_rule_housing(text: str) -> str:
    t = text or ""
    if re.search(r"(无自有住房|无房|没有房|没房|名下无房|无住房)", t):
        return "无自有住房"
    m = re.search(r"((?<!公)租房|借住|住父母|住亲戚)", t)
    if m:
        return m.group(1)
    if re.search(r"(有自有住房|名下有房|有房|自有住房)", t):
        return "有自有住房"
    return ""


def _gz_rule_hukou(text: str) -> str:
    t = text or ""
    if re.search(r"(非本市|外地|非本地|外省|不是本市).{0,3}(户籍|户口)", t):
        return "非本市户籍"
    if re.search(r"(本市|本地|常州).{0,3}(户籍|户口)", t):
        return "本市户籍"
    return ""


def _gz_rule_slots(message: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, fn in (
        ("applicant_type", _gz_rule_applicant_type),
        ("income", _gz_rule_income),
        ("housing", _gz_rule_housing),
        ("contact_agent", _gz_rule_contact_agent),
        ("hukou", _gz_rule_hukou),
    ):
        val = fn(message)
        if val:
            out[key] = val
    return out


def _yes_no(value: Any) -> str:
    s = str(value or "").strip()
    if s in {"是", "有", "需要", "已", "已委托", "已实行", "true", "True"} or s.startswith(
        ("是", "有", "需要")
    ):
        return "是"
    if s in {"否", "无", "没有", "不需要", "未", "否（未实行）", "false", "False"} or s.startswith(
        ("否", "没有", "无", "不需要", "未")
    ):
        return "否"
    return ""


def _gz_normalize(key: str, value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if not s or s.lower() in {"null", "none", "unknown", "n/a"}:
        return ""
    if s in {"未知", "不确定", "未提及", "未提供", "不清楚"}:
        return ""
    if key == "applicant_type":
        if "新就业" in s:
            return NEW_EMPLOYED
        if "外来务工" in s or "务工" in s:
            return MIGRANT_WORKER
        if any(k in s for k in ("中等偏下", "住房困难", "低收入", "低保", "户籍家庭")):
            return HOME_TYPE
        return ""
    if key == "contact_agent":
        return _yes_no(s)
    if key == "hukou":
        if "非" in s or "外地" in s or "外省" in s:
            return "非本市户籍"
        if "本市" in s or "本地" in s or "常州" in s:
            return "本市户籍"
        return ""
    if key in {"income", "housing"}:
        return s[:40]
    return ""


def _gz_precheck_text(slots: dict[str, str]) -> str:
    """把公租房槽位拼成给现有预检 Multi-Agent 用的申请人自述。"""
    parts = [f"本人申请公租房，申请人类型为{slots.get('applicant_type') or '不确定'}"]
    if slots.get("hukou"):
        parts.append(f"户籍为{slots['hukou']}")
    parts.append(f"家庭人均月收入{slots.get('income') or '未提供'}")
    parts.append(f"住房情况：{slots.get('housing') or '未提供'}")
    if slots.get("contact_agent") == "是":
        parts.append("本次由经办人代办申请，需提供授权委托书")
    else:
        parts.append("本人办理（无经办人代办）")
    return "，".join(parts) + "。"


def _gz_plan(slots: dict[str, str], refs: dict[str, list[int]], texts: dict[str, str]) -> dict:
    at = slots.get("applicant_type") or "不确定"
    contact = slots.get("contact_agent") or "否"
    is_employer = at in (NEW_EMPLOYED, MIGRANT_WORKER)
    mat_cite = refs.get("materials", [])
    auth_cite = refs.get("authorize", [])
    proc_cite = refs.get("procedure_employer" if is_employer else "procedure_local", [])
    cond_cite = refs.get("conditions", [])
    time_cite = refs.get("time_limit", [])
    chan_cite = refs.get("channels", [])

    materials: list[dict[str, Any]] = [
        {"name": "承诺书", "required": True, "note": "申请人自备，纸质 1 份，必要性：必要", "cite": list(mat_cite)},
        {"name": "身份证", "required": True, "note": "申请人自备，纸质 1 份，必要性：必要", "cite": list(mat_cite)},
    ]
    if contact == "是":
        materials.append(
            {
                "name": "授权委托书",
                "required": True,
                "note": "经办人代办必须提供，用于证明代理行为的合法性",
                "cite": list(auth_cite),
            }
        )

    if is_employer:
        procedure = [
            {"text": "向用人单位提交书面申请和相关材料", "cite": list(proc_cite)},
            {"text": "用人单位审核后，统一向所在地市、县人民政府住房保障主管部门报送", "cite": list(proc_cite)},
            {"text": "住房保障主管部门自收到申请材料之日起 15 个工作日内提出审核意见", "cite": list(proc_cite)},
            {
                "text": "审核符合条件的公示 10 日；无异议或异议不成立的予以登记，并书面通知用人单位",
                "cite": list(proc_cite),
            },
        ]
    else:
        procedure = [
            {"text": "由户主向户口所在地街道办事处或镇人民政府提交书面申请和相关材料", "cite": list(proc_cite)},
            {
                "text": "街道办事处/镇人民政府自收到申请材料之日起 15 个工作日内提出初审意见并公示，公示期 10 日",
                "cite": list(proc_cite),
            },
            {"text": "住房保障主管部门自收到转送材料之日起 10 个工作日内审核家庭住房情况", "cite": list(proc_cite)},
            {"text": "民政部门自收到转送材料与审核意见之日起 10 个工作日内审核家庭收入情况", "cite": list(proc_cite)},
            {
                "text": "审核符合条件的公示 10 日；无异议或异议不成立的予以登记，并书面通知申请人",
                "cite": list(proc_cite),
            },
        ]

    notes: list[dict[str, Any]] = [
        {
            "label": "准入条件",
            "status": "check",
            "text": "家庭住房、收入和财产方面须符合所在地市、县人民政府规定的保障条件；"
            "具体收入线、住房困难标准由当地政府公布并动态调整（知识库未收录具体数值，需以窗口审核为准）。",
            "cite": list(cond_cite),
        }
    ]
    if is_employer:
        notes.append(
            {
                "label": "申报渠道",
                "status": "info",
                "text": "新就业人员、外来务工人员向用人单位提交申请，由用人单位审核后统一报送住房保障主管部门。",
                "cite": list(proc_cite),
            }
        )
    notes.append(
        {
            "label": "经办人代办",
            "status": "info",
            "text": "须提供授权委托书。" if contact == "是" else "本人办理，无需授权委托书。",
            "cite": list(auth_cite) if contact == "是" else [],
        }
    )

    summary = (
        f"已按您的情况生成「公租房申请」办事方案：{at}，家庭人均月收入 {slots.get('income') or '未提供'}，"
        f"住房情况 {slots.get('housing') or '未提供'}，"
        f"{'委托经办人代办' if contact == '是' else '本人办理'}。"
        f"需准备 {len(materials)} 项材料（{'、'.join(m['name'] for m in materials)}），"
        + ("由用人单位审核后统一报送。" if is_employer else "由户主向户口所在地街道办事处或镇人民政府提交书面申请。")
        + "提交前可先上传材料做一次材料预检。"
    )

    return {
        "task": "公租房申请",
        "summary": summary,
        "materials": materials,
        "materials_note": "",
        "procedure": procedure,
        "eligibility_notes": notes,
        "time_limit": {
            "legal": "55 个工作日",
            "promised": "54 个工作日",
            "text": "法定办结 55 个工作日，承诺办结 54 个工作日（不含听证、招标、拍卖、检验、检测、检疫、鉴定和专家评审等时间）",
            "cite": list(time_cite),
        },
        "channels": {
            "text": "窗口办理 / 网上办理（互联网咨询、收件、预审、受理、办理）",
            "cite": list(chan_cite),
        },
        "service_info": _service_info(refs, texts),
        "fee": "",
        "notes": [
            "知识库未收录当地收入线、住房困难标准及家庭财产标准的具体数值，是否符合条件以街道/住保部门审核为准。",
            "正式提交时以窗口/网上办事指南的最新要求为准。",
        ],
        "precheck_enabled": True,
        "precheck_text": _gz_precheck_text(slots),
    }


# =====================================================================
# 事项二：个体工商户信息确认
# =====================================================================
def _gh_rule_is_first_tax(text: str) -> str:
    t = text or ""
    if re.search(r"(不是|并非|非)首次", t) or re.search(r"(之前|以前|已经|曾经).{0,4}(办过|办理过|做过).{0,4}税", t):
        return "否"
    if re.search(r"(首次|第一次|初次).{0,4}(办理)?(涉税|办税|涉税事宜)", t) or ("首次" in t and "税" in t):
        return "是"
    return ""


def _gh_rule_two_cert(text: str) -> str:
    t = text or ""
    if re.search(r"(不是|未|没有|没|未实行|不属于|并非).{0,4}两证(整合|合一)", t) or re.search(
        r"两证(整合|合一).{0,2}(否|不是|未)", t
    ):
        return "否"
    if "两证整合" in t or "两证合一" in t:
        return "是"
    return ""


def _gh_rule_channel(text: str) -> str:
    t = text or ""
    if re.search(r"(网上|线上|电子税务局|网办|在线)", t):
        return "网上办理"
    if re.search(r"(窗口|现场|线下|大厅|实体)", t):
        return "窗口办理"
    return ""


def _gh_rule_license(text: str) -> str:
    t = text or ""
    if re.search(r"(没有|未|还没|无).{0,3}(领取|领|拿|办)?.{0,2}营业执照", t):
        return "否"
    if re.search(r"(已经|已|刚).{0,3}(领取|领|办|拿).{0,3}营业执照", t) or "有营业执照" in t:
        return "是"
    return ""


def _gh_rule_slots(message: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, fn in (
        ("is_first_tax", _gh_rule_is_first_tax),
        ("two_cert", _gh_rule_two_cert),
        ("channel", _gh_rule_channel),
        ("license", _gh_rule_license),
    ):
        val = fn(message)
        if val:
            out[key] = val
    return out


def _gh_normalize(key: str, value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if not s or s.lower() in {"null", "none", "unknown", "n/a"}:
        return ""
    if s in {"未知", "不确定", "未提及", "未提供", "不清楚"}:
        return ""
    if key in {"is_first_tax", "two_cert", "license"}:
        return _yes_no(s)
    if key == "channel":
        if "网上" in s or "线上" in s or "电子" in s or "网办" in s:
            return "网上办理"
        if "窗口" in s or "现场" in s or "线下" in s or "大厅" in s:
            return "窗口办理"
        return ""
    return ""


def _gh_plan(slots: dict[str, str], refs: dict[str, list[int]], texts: dict[str, str]) -> dict:
    first = slots.get("is_first_tax") or "不确定"
    two = slots.get("two_cert") or "不确定"
    channel = slots.get("channel") or "不确定"
    lic = slots.get("license") or ""
    mat_cite = refs.get("materials", [])
    cond_cite = refs.get("conditions", [])
    faq_cite = refs.get("conditions_faq", [])
    proc_cite = refs.get("procedure", [])
    time_cite = refs.get("time_limit", [])
    chan_cite = refs.get("channels", [])
    basis_cite = refs.get("basis", [])
    fee_cite = refs.get("charge", [])

    procedure = [
        {
            "text": "受理（0 个工作日）：核对资料信息是否齐全、是否符合法定形式、填写内容是否完整；"
            "对资料不齐全、不符合法定形式或填写内容不完整的，一次性告知应补正资料或不予受理原因",
            "cite": list(proc_cite),
        },
        {"text": "办理（1 个工作日）：纳税人对相关登记信息进行确认，并对需要补正的信息进行补正", "cite": list(proc_cite)},
        {"text": "反馈（0 个工作日）：反馈办理结果", "cite": list(proc_cite)},
    ]

    notes: list[dict[str, Any]] = [
        {
            "label": "受理条件",
            "status": "info",
            "text": "个体工商户首次办理涉税事宜时，对税务机关依据外部信息交换系统获取的登记表单信息及其他税务管理信息进行确认。",
            "cite": list(cond_cite),
        }
    ]
    if two == "是":
        notes.append(
            {
                "label": "两证整合",
                "status": "info",
                "text": "已实行「两证整合」登记模式的纳税人，首次办理涉税事宜时确认登记信息（符合常见问题口径）。",
                "cite": list(faq_cite),
            }
        )
    elif two == "否":
        notes.append(
            {
                "label": "两证整合",
                "status": "check",
                "text": "常见问题口径适用于已实行「两证整合」登记模式的纳税人；未实行两证整合的，建议先拨打 12366 确认办理路径。",
                "cite": list(faq_cite),
            }
        )
    if first == "否":
        notes.append(
            {
                "label": "首次办理涉税",
                "status": "check",
                "text": "本事项面向首次办理涉税事宜的纳税人；您选择「非首次」，建议拨打 12366 确认应办事项。",
                "cite": list(cond_cite),
            }
        )
    if lic == "是":
        notes.append(
            {
                "label": "申报期限",
                "status": "info",
                "text": "自领取营业执照之日起三十日内，持有关证件向税务机关申报办理税务登记。",
                "cite": list(basis_cite),
            }
        )
    if channel == "窗口办理":
        notes.append(
            {
                "label": "现场办理",
                "status": "info",
                "text": "可到常州市政务服务中心一号楼二楼办税服务厅 1-16 号综合服务窗口办理；该事项支持预约办理、到现场 0 次。",
                "cite": list(chan_cite),
            }
        )

    summary = (
        f"已按您的情况生成「个体工商户信息确认」办事方案：首次办理涉税事宜={first}，"
        f"两证整合登记模式={two}，办理方式={channel}"
        + (f"，已领取营业执照={lic}" if lic else "")
        + "。该事项为即办件（法定/承诺办结 1 个工作日），无需自备纸质材料；"
        "办理时核对登记信息是否齐全、是否符合法定形式，并对需补正的信息进行补正。"
    )

    return {
        "task": "个体工商户信息确认",
        "summary": summary,
        "materials": [],
        "materials_note": "该事项政策原文「办理材料」表为空：无需自备纸质材料；办理时核对登记信息是否齐全、是否符合法定形式。",
        "procedure": procedure,
        "eligibility_notes": notes,
        "time_limit": {
            "legal": "1 个工作日",
            "promised": "1 个工作日",
            "text": "即办件；法定办结 1 个工作日，承诺办结 1 个工作日",
            "cite": list(time_cite),
        },
        "channels": {
            "text": "窗口办理 / 网上办理（互联网咨询、收件、预审、受理、办理、结果反馈）；支持预约办理；到现场 0 次",
            "cite": list(chan_cite),
        },
        "service_info": _service_info(refs, texts),
        "fee": "不收费（政策原文：是否收费 否）",
        "fee_cite": list(fee_cite),
        "notes": [
            "知识库未收录税务机关最新办税口径与系统变化，请以国家税务总局常州市税务局 / 12366 最新要求为准。",
            "本事项类型为「其他行政权力」（个体工商户信息确认），非行政许可。",
        ],
        "precheck_enabled": False,
        "precheck_text": "",
    }


# =====================================================================
# 政策原文解析：办理地点 / 办理时间 / 咨询与监督电话
# =====================================================================
def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def parse_locations(raw: str) -> list[str]:
    """从政策原文「办理地点」分块解析窗口列表（公租房按「；」分条；个体工商户为单个大厅地址）。"""
    t = _norm_ws(raw)
    if not t:
        return []
    loc = ""
    for tok in [x for x in t.split("##") if x]:
        if tok.startswith("办理地点"):
            loc = tok[len("办理地点"):]
            break
    if not loc:
        loc = re.sub(r"^【[^】]*】", "", t)
        loc = re.sub(r"^#*办理地点", "", loc)
        loc = re.split(r"办理时间|服务对象|受理条件|##", loc)[0]
    loc = loc.strip("。；; ")
    parts = [p.strip("。；; ") for p in re.split(r"[；;]", loc) if p.strip("。；; ")]
    return parts[:20]


def parse_hours(raw: str) -> str:
    """从政策原文「办理时间」解析办公时间。"""
    t = _norm_ws(raw)
    if not t:
        return ""
    for tok in [x for x in t.split("##") if x]:
        if tok.startswith("办理时间"):
            return tok[len("办理时间"):].strip("。；; ")
    m = re.search(r"办理时间(.+?)(?:服务对象|受理条件|##|$)", t)
    return m.group(1).strip("。；; ") if m else ""


def parse_consult_hotline(raw: str) -> tuple[str, str]:
    """从「咨询投诉」分块解析咨询电话与监督投诉电话（没有就返回空串，不臆造）。"""
    t = _norm_ws(raw)
    if not t:
        return "", ""
    consult = ""
    m = re.search(r"咨询方式(12366|12345|1\d{10}|0519-?\d{7,8})", t)
    if m:
        consult = m.group(1)
    hotline = ""
    m2 = re.search(r"监督投诉方式.*?(0519-?\d{5,8}|1\d{4,10})", t)
    if m2:
        hotline = m2.group(1)
    return consult, hotline


def _service_info(refs: dict[str, list[int]], texts: dict[str, str]) -> dict[str, Any]:
    locations = parse_locations(texts.get("locations", ""))
    hours = parse_hours(texts.get("hours", ""))
    consult, hotline = parse_consult_hotline(texts.get("consult", ""))
    return {
        "locations": locations,
        "hours": hours,
        "consult": consult,
        "hotline": hotline,
        "cite": {
            "locations": list(refs.get("locations", [])),
            "hours": list(refs.get("hours", [])),
            "consult": list(refs.get("consult", [])),
        },
    }


# =====================================================================
# Matter 定义
# =====================================================================
@dataclass(frozen=True)
class SlotDef:
    label: str
    hint: str
    required: bool = True


@dataclass(frozen=True)
class Matter:
    id: str
    name: str
    keywords: tuple[str, ...]
    doc_keyword: str
    slot_order: tuple[str, ...]
    slot_defs: dict[str, SlotDef]
    required_slots: tuple[str, ...]
    ask_example: str
    cite_queries: tuple[str, ...]
    cite_rerank_query: str
    cite_needs: tuple[tuple[str, Callable[[str], bool]], ...]
    rule_fn: Callable[[str], dict[str, str]]
    normalize_fn: Callable[[str, Any], str]
    plan_fn: Callable[[dict[str, str], dict[str, list[int]], dict[str, str]], dict]
    precheck_fn: Callable[[dict[str, str]], str] | None = None
    precheck_enabled: bool = True

    def rule_slots(self, message: str) -> dict[str, str]:
        return self.rule_fn(message)

    def normalize_slot(self, key: str, value: Any) -> str:
        return self.normalize_fn(key, value)

    def build_plan(
        self, slots: dict[str, str], refs: dict[str, list[int]], texts: dict[str, str]
    ) -> dict:
        return self.plan_fn(slots, refs, texts)

    def precheck_text(self, slots: dict[str, str]) -> str:
        return self.precheck_fn(slots) if self.precheck_fn else ""

    def slot_rows(self, slots: dict[str, str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for key in self.slot_order:
            d = self.slot_defs[key]
            rows.append(
                {
                    "key": key,
                    "label": d.label,
                    "hint": d.hint,
                    "value": slots.get(key) or "",
                    "required": d.required,
                }
            )
        return rows


GONGZUFANG = Matter(
    id="gongzufang",
    name="公租房申请",
    keywords=("公租房",),
    doc_keyword="公租房",
    slot_order=("applicant_type", "income", "housing", "contact_agent", "hukou"),
    slot_defs={
        "applicant_type": SlotDef("申请人类型", "城市中等偏下收入住房困难家庭 / 新就业人员 / 外来务工人员"),
        "income": SlotDef("家庭人均月收入", "例如：1800 元/月（暂无收入也可说明）"),
        "housing": SlotDef("住房情况", "例如：无自有住房 / 有自有住房 / 租房"),
        "contact_agent": SlotDef("是否委托经办人代办", "是 / 否"),
        "hukou": SlotDef("户籍", "例如：本市户籍 / 非本市户籍（选填）", required=False),
    },
    required_slots=("applicant_type", "income", "housing", "contact_agent"),
    ask_example="城市中等偏下收入住房困难家庭，月收入 1800 元，无房，本人办理，没有经办人代办",
    cite_queries=(
        "公租房申请 办理材料 承诺书 身份证",
        "公租房申请 受理条件 家庭住房 收入 财产",
        "公租房申请 办理流程 户口所在地 街道办事处 用人单位",
        "公租房申请 法定办结时限 承诺办结时限",
        "公租房申请 经办人 授权委托书",
        "公租房申请 办理地点 办理时间 咨询电话 监督投诉",
    ),
    cite_rerank_query="公租房申请 办理材料 受理条件 办理流程 办理时限 授权委托书 办理地点 办理时间 咨询电话 监督投诉",
    cite_needs=(
        ("materials", lambda t: "承诺书" in t and "身份证" in t),
        ("authorize", lambda t: "授权委托书" in t),
        ("procedure_local", lambda t: "户主向户口所在地" in t),
        ("procedure_employer", lambda t: "向用人单位提交书面申请" in t),
        ("conditions", lambda t: "家庭住房" in t and "收入" in t and "财产" in t),
        ("time_limit", lambda t: "法定办结" in t and "承诺办结时限" in t),
        ("channels", lambda t: "窗口办理" in t and "网上办理" in t),
        ("locations", lambda t: "办理地点" in t and "便民服务中心" in t),
        ("hours", lambda t: "办理时间" in t and "周一至周五" in t),
        ("consult", lambda t: "咨询方式" in t and "监督投诉" in t),
    ),
    rule_fn=_gz_rule_slots,
    normalize_fn=_gz_normalize,
    plan_fn=_gz_plan,
    precheck_fn=_gz_precheck_text,
    precheck_enabled=True,
)

GETIHU = Matter(
    id="getihu",
    name="个体工商户信息确认",
    keywords=("个体工商户", "个体户"),
    doc_keyword="个体工商户",
    slot_order=("is_first_tax", "two_cert", "channel", "license"),
    slot_defs={
        "is_first_tax": SlotDef("是否首次办理涉税事宜", "是 / 否"),
        "two_cert": SlotDef("是否已实行「两证整合」", "是 / 否"),
        "channel": SlotDef("办理方式", "网上办理 / 窗口办理"),
        "license": SlotDef("是否已领取营业执照", "是 / 否（选填）", required=False),
    },
    required_slots=("is_first_tax", "two_cert", "channel"),
    ask_example="首次办理涉税事宜，已实行两证整合，网上办理",
    cite_queries=(
        "个体工商户信息确认 办理材料 受理条件 两证整合",
        "个体工商户信息确认 办理流程 受理 办理 反馈",
        "个体工商户信息确认 法定办结时限 承诺办结时限 即办件",
        "个体工商户信息确认 办理地点 办理时间 咨询方式 监督投诉",
        "个体工商户信息确认 两证整合 常见问题",
    ),
    cite_rerank_query="个体工商户信息确认 办理材料 受理条件 办理流程 办理时限 两证整合 办理地点 办理时间 咨询方式 12366 监督投诉",
    cite_needs=(
        ("materials", lambda t: "办理材料" in t and "材料名称" in t),
        ("conditions", lambda t: "受理条件" in t and "涉税事宜" in t),
        ("conditions_faq", lambda t: "常见问题" in t and "两证整合" in t),
        ("procedure", lambda t: "办理流程" in t and "受理" in t and "反馈" in t),
        ("time_limit", lambda t: "法定办结" in t and "承诺办结时限" in t),
        ("channels", lambda t: "办理形式" in t and "窗口办理" in t and "网上办理" in t),
        ("basis", lambda t: "领取营业执照之日起" in t and ("三十日" in t or "30日" in t)),
        ("charge", lambda t: "是否收费" in t),
        ("locations", lambda t: "办理地点" in t and "政务服务中心" in t),
        ("hours", lambda t: "办理时间" in t and "周一至周五" in t),
        ("consult", lambda t: "咨询方式" in t and "监督投诉" in t),
    ),
    rule_fn=_gh_rule_slots,
    normalize_fn=_gh_normalize,
    plan_fn=_gh_plan,
    precheck_fn=None,
    precheck_enabled=False,
)

MATTERS: dict[str, Matter] = {m.id: m for m in (GONGZUFANG, GETIHU)}


def resolve_matter_id(message: str) -> str | None:
    """按消息里的关键词识别事项（目前两事项按关键词区分；未命中返回 None → 走政策问答）。"""
    m = message or ""
    for matter in MATTERS.values():
        if any(k in m for k in matter.keywords):
            return matter.id
    return None
