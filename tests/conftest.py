import pytest

from policy_rag.config import get_settings
from policy_rag.observability import Tracer, reset_tracer


@pytest.fixture(autouse=True)
def _isolated_observability(tmp_path):
    """单元测试不向真实 Langfuse 或仓库 data/traces 写数据。"""
    settings = get_settings().model_copy(
        update={"langfuse_enabled": False, "trace_jsonl_enabled": False}
    )
    reset_tracer(Tracer(settings, client=None, local_path=tmp_path / "traces.jsonl"))
    yield
    reset_tracer(None)
