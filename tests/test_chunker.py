from policy_rag.ingest.chunker import chunk_document
from policy_rag.ingest.loader import RawDoc


def test_chunk_document_sections():
    text = (
        "第一章 总则\n第一条 为了规范管理，制定本办法。\n第二条 本办法适用于本市。\n"
        "第二章 补贴标准\n第一条 补贴标准为每人每月1000元。\n"
    )
    doc = RawDoc(doc_id="doc1", text=text, title="测试办法", doc_number="沪人社规〔2024〕1号", region="上海")
    chunks = chunk_document(doc, max_chars=200, overlap=20)
    assert len(chunks) >= 2
    assert all(c.chunk_id.startswith("doc1#chunk_") for c in chunks)
    assert all("【测试办法｜沪人社规〔2024〕1号｜上海" in c.text for c in chunks)
    assert any("补贴标准" in c.section for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_long_paragraph():
    doc = RawDoc(doc_id="d2", text="第一条 " + "政策" * 300, title="长文")
    chunks = chunk_document(doc, max_chars=100, overlap=20)
    assert len(chunks) > 3


def _guide_doc():
    lines = [
        "示例事项申请",
        "指南地址：http://example.gov.cn/guide",
        "温馨提示：您所下载的文档版本有极小概率会滞后于网络版本。",
        "基本信息", "事项名称", "示例事项申请", "事项类型", "行政确认",
        "办理形式", "窗口办理,网上办理", "到办事现场次数", "1次",
        "特别程序", "无", "中介服务", "无",
        "部门信息", "实施主体", "示例市政务局",
        "受理条件", "申请人应当符合条件，提交真实材料。",
        "办理材料", "序号", "材料名称", "纸质材料", "材料必要性",
        "1", "承诺书", "1份", "必要", "2", "身份证", "1份", "必要",
        "办理流程", "序号", "环节名称", "办理时限", "审批标准",
        "1", "申请", "0工作日", "/",
        "2", "审核", "52工作日", "审核材料" * 30,
        "3", "决定", "1工作日", "/",
        "收费情况", "是否收费", "否",
    ]
    return RawDoc(doc_id="demo_guide", text="\n".join(lines), title="示例事项申请")


def test_guide_chunking_sections_tables_and_preamble():
    chunks = chunk_document(_guide_doc(), max_chars=400, overlap=40)
    # 封面导航（指南地址/温馨提示）被丢弃
    assert all("指南地址" not in c.text and "温馨提示" not in c.text for c in chunks)
    # 办事指南小节被识别并合并，section 带小节名（不再是空）
    assert any("基本信息" in c.section and "办理形式" in c.section for c in chunks)
    # 表格列名「办理时限」不被误判为小节：办理流程表整体在「办理流程」小节内
    flow = [c for c in chunks if "办理流程" in c.section]
    assert flow and all("序号" in c.text and "审批标准" in c.text for c in flow)
    # 审核 52工作日 与 环节名 在同一块里（不跨块拆散）
    assert any("审核" in c.text and "52工作日" in c.text for c in chunks)
    # 决定/收费情况 仍可见
    assert any("决定" in c.text and "1工作日" in c.text for c in chunks)
    assert any("收费情况" in c.section and "否" in c.text for c in chunks)
