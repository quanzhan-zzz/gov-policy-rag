from datetime import date


def normalize_filters(filters: dict | None) -> dict:
    f = dict(filters or {})
    out: dict = {"date": str(f.get("date") or date.today().isoformat())[:10]}
    for k in ("region", "doc_number", "level"):
        if f.get(k):
            out[k] = str(f[k]).strip()
    return out


def sql_where(filters: dict | None) -> tuple[str, list]:
    """生成 pgvector 查询的 WHERE 子句（时效 + 地区/层级/文号）。"""
    f = normalize_filters(filters)
    clauses = ["1=1"]
    params: list = []
    if f.get("region"):
        clauses.append("(region = '' OR region = %s)")
        params.append(f["region"])
    if f.get("level"):
        clauses.append("(level = '' OR level = %s)")
        params.append(f["level"])
    if f.get("doc_number"):
        clauses.append("doc_number ILIKE %s")
        params.append(f"%{f['doc_number']}%")
    clauses.append("(effective_date = '' OR effective_date <= %s)")
    params.append(f["date"])
    clauses.append("(expiry_date = '' OR expiry_date >= %s)")
    params.append(f["date"])
    return " AND ".join(clauses), params


def meta_matches(meta: dict | None, filters: dict | None) -> bool:
    """BM25 内存检索的元数据过滤，口径与 sql_where 一致。"""
    f = normalize_filters(filters)
    m = meta or {}
    region = m.get("region", "") or ""
    if f.get("region") and region and region != f["region"]:
        return False
    level = m.get("level", "") or ""
    if f.get("level") and level and level != f["level"]:
        return False
    if f.get("doc_number"):
        if f["doc_number"] not in (m.get("doc_number", "") or ""):
            return False
    d = f["date"]
    eff = (m.get("effective_date") or "")[:10]
    exp = (m.get("expiry_date") or "")[:10]
    if eff and eff > d:
        return False
    if exp and exp < d:
        return False
    return True
