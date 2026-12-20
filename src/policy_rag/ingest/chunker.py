import re

from policy_rag.ingest.loader import RawDoc
from policy_rag.models import Chunk, DocMeta

# 章/节级标题 + markdown 标题（法律条文体：第X条 是正文，不切）
_HEADING_RE = re.compile(r"^(第[一二三四五六七八九十百零〇\d]+[章篇节]|#{1,4}\s)")

# 政务办事指南的常见小节标题（整行精确匹配）。注意「审批标准」是办理流程表的列名，不是小节。
_GUIDE_HEADINGS = {
    "基本信息", "事项信息", "部门信息", "办理形式", "特别程序", "窗口办理", "办理地点", "办理时间",
    "受理标准", "服务对象", "受理条件", "申请条件", "办理材料", "申请材料", "办理流程",
    "办理时限", "收费情况", "审批结果", "法律依据", "设立依据", "增补依据", "常见问题",
    "咨询投诉", "权利义务", "法律救济", "设定依据", "中介服务",
}
# 这些小节是「表格」（行以序号 1/2/3 开头），按行整块切，跨块时重复表头
_TABLE_SECTIONS = {"办理材料", "申请材料", "办理流程", "办理时限", "审批结果", "收费情况"}
_ROW_INDEX_RE = re.compile(r"^\d{1,2}$")


def _is_heading(line: str) -> bool:
    l = line.strip()
    if not l or len(l) > 40:
        return False
    if l in _GUIDE_HEADINGS:
        return True
    return bool(_HEADING_RE.match(l)) and len(l) <= 80


def _split_sections(text: str) -> list[tuple[str, str]]:
    """按「第X章/节、markdown 标题、办事指南小节标题」切分章节。"""
    sections: list[tuple[str, str]] = []
    current_title = ""
    buf: list[str] = []

    def flush():
        nonlocal buf
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_title, body))
        buf = []

    raw_lines = [l.strip() for l in text.splitlines()]
    for i, line in enumerate(raw_lines):
        if not line:
            if buf:
                buf.append("")
            continue
        is_heading = _is_heading(line)
        if is_heading and line == "办理时限":
            # 表头列名（序号｜环节名称｜办理时限｜审批标准）不是小节：下一非空行是「审批标准」则忽略
            nxt = next((x for x in raw_lines[i + 1 :] if x), "")
            if nxt == "审批标准":
                is_heading = False
        if is_heading:
            flush()
            current_title = line.lstrip("#").strip()
        else:
            buf.append(line)
    flush()
    return sections or [("", text)]


def _pack(section_title: str, body: str, max_chars: int, overlap: int) -> list[tuple[str, str]]:
    """把一节正文按段落打包成块；单段过长则滑窗切分；跨块用最后一段做 overlap。"""
    paras = [p.strip() for p in body.split("\n") if p.strip()]
    chunks: list[tuple[str, str]] = []
    cur: list[str] = []
    cur_len = 0

    def emit():
        nonlocal cur, cur_len
        if cur:
            chunks.append((section_title, "\n".join(cur)))
            cur, cur_len = [], 0

    for p in paras:
        if len(p) > max_chars:
            emit()
            step = max(1, max_chars - overlap)
            for i in range(0, len(p), step):
                chunks.append((section_title, p[i : i + max_chars]))
            continue
        if cur_len + len(p) + 1 > max_chars:
            carry = cur[-1] if len(cur) > 1 and len(cur[-1]) <= overlap else ""
            emit()
            if carry:
                cur.append(carry)
                cur_len = len(carry) + 1
        cur.append(p)
        cur_len += len(p) + 1
    emit()
    return chunks


def _pack_table(section_title: str, body: str, max_chars: int) -> list[tuple[str, str]]:
    """表格型小节：按「序号 1/2/3…」整行切分，不把一行拆散；跨块时重复表头（序号/环节名称/时限/审批标准）。"""
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    idx_pos = [i for i, l in enumerate(lines) if _ROW_INDEX_RE.match(l)]
    if len(idx_pos) < 2 or lines[idx_pos[0]] != "1":
        return _pack(section_title, body, max_chars, overlap=0)

    header = lines[: idx_pos[0]]
    header_text = "\n".join(header)
    header_len = len(header_text) + 1 if header_text else 0
    rows: list[str] = []
    for k, pos in enumerate(idx_pos):
        end = idx_pos[k + 1] if k + 1 < len(idx_pos) else len(lines)
        rows.append("\n".join(lines[pos:end]))

    out: list[tuple[str, str]] = []
    cur: list[str] = []
    cur_len = 0
    header_block = (header_text + "\n") if header_text else ""

    def emit():
        nonlocal cur, cur_len
        if cur:
            out.append((section_title, header_block + "\n".join(cur)))
            cur, cur_len = [], 0

    for row in rows:
        if header_len + len(row) > max_chars:
            emit()
            room = max(40, max_chars - header_len)
            for i in range(0, len(row), room):
                out.append((section_title, header_block + row[i : i + room]))
            continue
        if cur and cur_len + len(row) + 1 + header_len > max_chars:
            emit()
        cur.append(row)
        cur_len += len(row) + 1
    emit()
    return out


def _is_small_guide(title: str, content: str, max_chars: int) -> bool:
    """可相邻合并的小节：办事指南小节、非表格、且内容不超过阈值。"""
    return (
        title in _GUIDE_HEADINGS
        and title not in _TABLE_SECTIONS
        and len(content) <= int(max_chars * 0.55)
    )


def chunk_document(doc: RawDoc, max_chars: int = 700, overlap: int = 80) -> list[Chunk]:
    """章节/表格感知分块。

    - 法律条文类：按 第X章/节、markdown 标题切分；第X条 保留在正文按段落打包（跨块 overlap）
    - 办事指南类：按「基本信息/受理条件/办理材料/办理流程/…」切分；表格按序号行整块切、跨块重复表头；
      相邻的小节（<55% 上限）贪心合并成一块，每节带 `## 小节名` 小标题，块头写全部小节名
    - 丢弃封面（标题 + 指南地址 + 温馨提示）等纯导航块
    """
    prefix_base = "｜".join(x for x in [doc.title, doc.doc_number, doc.region] if x)
    meta = DocMeta(
        doc_id=doc.doc_id,
        title=doc.title,
        doc_number=doc.doc_number,
        issuer=doc.issuer,
        region=doc.region,
        level=doc.level,
        publish_date=doc.publish_date,
        effective_date=doc.effective_date,
        expiry_date=doc.expiry_date,
        url=doc.url,
        source_file=doc.source_file,
    )

    sections = _split_sections(doc.text)
    # 封面/导航（标题 + 指南地址 + 温馨提示）不参与检索
    sections = [
        (t, b) for (t, b) in sections
        if not (t == "" and ("指南地址" in b or "温馨提示" in b))
    ]

    pieces: list[tuple[str, str, bool]] = []
    for title, body in sections:
        if title in _TABLE_SECTIONS:
            sec_pieces = _pack_table(title, body, max_chars)
        else:
            sec_pieces = _pack(title, body, max_chars, overlap)
        # 被切开的同一节（多个续块）不参与相邻合并
        small = (
            len(sec_pieces) == 1
            and bool(sec_pieces)
            and _is_small_guide(title, sec_pieces[0][1], max_chars)
        )
        for t, c in sec_pieces:
            pieces.append((t, c, small))

    # 相邻的小办事指南小节合并（不合并表格小节、续块；组合上限 75% max_chars、最多 6 节）
    merge_cap = int(max_chars * 0.75)
    groups: list[tuple[list[str], list[tuple[str, str]]]] = []
    g_titles: list[str] = []
    g_parts: list[tuple[str, str]] = []
    g_len = 0
    g_open = False
    for title, content, small in pieces:
        if (
            g_open
            and small
            and title not in g_titles
            and len(g_titles) < 6
            and g_len + len(content) + 1 <= merge_cap
        ):
            g_titles.append(title)
            g_parts.append((title, content))
            g_len += len(content) + 1
            continue
        if g_parts:
            groups.append((g_titles, g_parts))
        g_titles, g_parts, g_len = [title], [(title, content)], len(content)
        g_open = small
    if g_parts:
        groups.append((g_titles, g_parts))

    chunks: list[Chunk] = []
    idx = 0
    for titles, parts in groups:
        if len(parts) == 1:
            section = titles[0]
            content = parts[0][1]
        else:
            section = " / ".join(titles)
            content = "\n".join(f"## {t}\n{c}" for t, c in parts)
        if not content.strip() or content.strip() == doc.title.strip():
            continue
        header = "【" + prefix_base + ("｜" + section if section else "") + "】"
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#chunk_{idx:03d}",
                doc_id=doc.doc_id,
                section=section,
                text=f"{header}\n{content}",
                meta=meta,
            )
        )
        idx += 1
    return chunks
