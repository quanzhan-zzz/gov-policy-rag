import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RawDoc:
    doc_id: str
    text: str
    title: str = ""
    doc_number: str = ""
    issuer: str = ""
    region: str = ""
    level: str = ""
    publish_date: str = ""
    effective_date: str = ""
    expiry_date: str = ""
    url: str = ""
    source_file: str = ""


def _read_pdf(path: Path) -> str:
    import fitz

    doc = fitz.open(path)
    try:
        return "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()


def _read_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(parts)


def _read_html(path: Path) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text("\n")


def read_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    if suffix in {".html", ".htm"}:
        return _read_html(path)
    return path.read_text(encoding="utf-8", errors="ignore")


def _clean(text: str) -> str:
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _guess_title(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if 4 <= len(line) <= 60 and not line.startswith(("第", "一、", "（")):
            return line
    return ""


def load_documents(raw_dir: Path) -> list[RawDoc]:
    """加载 raw_dir 下的公开政策文件。

    支持 .pdf / .docx / .html / .htm / .txt / .md。
    可选元数据：在文件旁放 `<文件名>.meta.json` 或 `<文件名>.meta.json`（同名不同后缀），字段见 DocMeta。
    """
    docs: list[RawDoc] = []
    if not raw_dir.exists():
        return docs
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".pdf", ".docx", ".html", ".htm", ".txt", ".md"}:
            continue
        text = _clean(read_text(path))
        if len(text) < 50:
            continue
        doc_id = path.stem
        meta: dict = {}
        for mp in (path.with_suffix(path.suffix + ".meta.json"), path.with_suffix(".meta.json")):
            if mp.exists():
                meta = json.loads(mp.read_text(encoding="utf-8"))
                break
        title = meta.get("title") or _guess_title(text) or doc_id
        docs.append(
            RawDoc(
                doc_id=str(meta.get("doc_id", doc_id)),
                text=text,
                title=str(title),
                doc_number=str(meta.get("doc_number", "")),
                issuer=str(meta.get("issuer", "")),
                region=str(meta.get("region", "")),
                level=str(meta.get("level", "")),
                publish_date=str(meta.get("publish_date", "")),
                effective_date=str(meta.get("effective_date", "")),
                expiry_date=str(meta.get("expiry_date", "")),
                url=str(meta.get("url", "")),
                source_file=str(path),
            )
        )
    return docs
