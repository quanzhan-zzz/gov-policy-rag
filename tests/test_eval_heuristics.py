from scripts.run_eval import looks_like_clarification, looks_like_refusal


def test_looks_like_refusal_uses_first_sentence_for_substantive_answers():
    substantive = {
        "refused": False,
        "answer": "两项事项网上办理深度差异如下：1. 公租房申请：网上办理深度包括互联网咨询、互联网收件、互联网预审、互联网受理、互联网办理。2. 个体工商户信息确认：还包括互联网办理结果信息反馈。3. 主要差异：个体工商户信息确认比公租房申请多了办理结果信息反馈环节；公租房申请资料中未列明该项。",
    }
    assert looks_like_refusal(substantive) is False

    refusal = {"refused": False, "answer": "根据现有资料无法回答。资料中未列明具体金额。"}
    assert looks_like_refusal(refusal) is True
    assert looks_like_refusal({"refused": True, "answer": "x"}) is True
    affirmative = {
        "refused": False,
        "answer": "是，办理材料表为空。资料中仅列出表头，未列明具体材料名称。",
    }
    assert looks_like_refusal(affirmative) is False


def test_looks_like_clarification_accepts_intent_or_explicit_request():
    assert looks_like_clarification({"intent": "ambiguous", "answer": ""}) is True
    assert looks_like_clarification({"intent": "procedure", "answer": "请明确具体事项：个体户不收费，公租房不收费。"}) is True
    assert looks_like_clarification({"intent": "procedure", "answer": "个体工商户信息确认不收费。"}) is False
