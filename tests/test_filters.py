from policy_rag.retrieval.filters import meta_matches, sql_where


def test_sql_where_time_window():
    where, params = sql_where({"region": "上海", "date": "2025-06-01"})
    assert "region" in where and "effective_date" in where and "expiry_date" in where
    assert "上海" in params and "2025-06-01" in params


def test_meta_matches_expired_doc():
    meta = {"region": "上海", "effective_date": "2024-01-01", "expiry_date": "2024-12-31"}
    assert meta_matches(meta, {"region": "上海", "date": "2024-06-01"})
    assert not meta_matches(meta, {"region": "上海", "date": "2025-06-01"})
    assert not meta_matches(meta, {"region": "江苏", "date": "2024-06-01"})
