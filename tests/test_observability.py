import json
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

from policy_rag import observability
from policy_rag.observability import Tracer


def _settings(tmp_path, **overrides):
    values = {
        "trace_jsonl_enabled": True,
        "trace_jsonl_path": str(tmp_path / "traces.jsonl"),
        "langfuse_enabled": False,
        "langfuse_public_key": "",
        "langfuse_secret_key": "",
        "langfuse_host": "https://cloud.langfuse.com",
        "langfuse_environment": "test",
        "langfuse_release": "test@1",
        "langfuse_sample_rate": 1.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_local_jsonl_trace_nested_spans_scores_and_redaction(tmp_path):
    tracer = Tracer(_settings(tmp_path), client=None)
    with tracer.trace(
        "test.root",
        input={"question": "公租房", "api_key": "sk-secret", "confirm_token": "tok-secret"},
        session_id="sess-1",
        user_id="u-1",
        tags=["test"],
    ) as trace:
        trace.update_metadata({"stage": "start"})
        with tracer.span("child", as_type="chain", input={"x": 1}) as child:
            child.update(output={"child": "ok"})
            with tracer.span("grandchild", as_type="generation", model="fake-model") as span:
                span.update(output={"text": "hello"}, usage_details={"output": 2})
            child.score("child.quality", 1.0)
        trace.score("root.quality", 1.0, comment="good")
        trace.set_output({"answer": "完成"})
        trace_id = trace.trace_id

    lines = (tmp_path / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    tracer.score_trace(trace_id, "user.feedback", 1.0, comment="赞")
    lines = (tmp_path / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["kind"] == "score"
    assert json.loads(lines[1])["trace_id"] == trace_id
    assert record["name"] == "test.root"
    assert record["session_id"] == "sess-1" and record["user_id"] == "u-1"
    assert record["input"]["api_key"] == "[REDACTED]"
    assert record["input"]["confirm_token"] == "[REDACTED]"
    assert record["input"]["question"] == "公租房"
    assert record["output"] == {"answer": "完成"}
    assert record["status"] == "ok" and record["latency_ms"] >= 0
    assert {s["name"] for s in record["scores"]} == {"root.quality", "child.quality"}
    obs = {o["name"]: o for o in record["observations"]}
    assert set(obs) == {"child", "grandchild"}
    assert obs["grandchild"]["parent_id"] == obs["child"]["observation_id"]
    assert obs["grandchild"]["usage_details"] == {"output": 2}
    assert "sk-secret" not in lines[0] and "tok-secret" not in lines[0]


def test_span_outside_trace_is_noop(tmp_path):
    tracer = Tracer(_settings(tmp_path), client=None)
    with tracer.span("orphan") as span:
        span.update(output={"x": 1})
        span.score("orphan", 1)
    assert not (tmp_path / "traces.jsonl").exists()


def test_langfuse_missing_keys_fails_open_to_disabled(tmp_path):
    tracer = Tracer(
        _settings(tmp_path, langfuse_enabled=True, trace_jsonl_enabled=False),
        client=observability._UNSET,
    )
    assert tracer.client is None
    assert tracer.backend == "disabled"
    assert "missing" in tracer.langfuse_error


def test_fake_langfuse_client_receives_trace_span_and_score(tmp_path, monkeypatch):
    class FakeSpan:
        def __init__(self, trace_id="lf-trace-1"):
            self.trace_id = trace_id
            self.updates = []
            self.scores = []

        def update(self, **kwargs):
            self.updates.append(kwargs)

        def score_trace(self, **kwargs):
            self.scores.append(kwargs)

    class FakeClient:
        def __init__(self):
            self.spans = []
            self.flushed = False
            self.scores = []

        @contextmanager
        def start_as_current_observation(self, **kwargs):
            span = FakeSpan(trace_id=f"lf-trace-{len(self.spans) + 1}")
            self.spans.append((kwargs, span))
            yield span

        def flush(self):
            self.flushed = True

        def create_score(self, **kwargs):
            self.scores.append(kwargs)

    fake = FakeClient()
    monkeypatch.setattr("langfuse.propagate_attributes", lambda **kwargs: nullcontext())
    tracer = Tracer(_settings(tmp_path, langfuse_enabled=True), client=fake)
    with tracer.trace("lf.root", input={"q": "x"}, session_id="s-1", tags=["lf"]) as trace:
        with tracer.span("lf.child", as_type="generation", model="m") as span:
            span.update(output={"a": 1}, usage_details={"input": 3})
        trace.score("quality", 1.0, comment="ok")
    assert tracer.backend == "langfuse"
    assert fake.spans[0][0]["name"] == "lf.root"
    assert fake.spans[1][0]["name"] == "lf.child" and fake.spans[1][0]["model"] == "m"
    assert fake.spans[1][1].updates[-1]["output"] == {"a": 1}
    assert any(s["name"] == "quality" for _, span in fake.spans for s in span.scores)
    tracer.score_trace("lf-trace-1", "user.feedback", 1.0, comment="赞")
    assert fake.scores == [
        {"trace_id": "lf-trace-1", "name": "user.feedback", "value": 1.0, "data_type": "NUMERIC", "comment": "赞"}
    ]
    tracer.flush()
    assert fake.flushed is True
