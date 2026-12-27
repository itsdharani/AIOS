"""Unit tests for opt-in CASP trace collection and execution correlation."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import threading
from types import SimpleNamespace
import uuid

import pytest

os.environ.setdefault(
    "AIOS_CONFIG_PATH",
    str(Path(__file__).with_name("casp_test_config.yaml")),
)

from aios.casp_instrumentation import (
    CASPInstrumentation,
    bind_agent_execution,
    bind_provider_context,
    bind_request_context,
    configure_instrumentation,
    install_agent_execution_transport,
    restore_agent_execution_transport,
    sanitize_error,
    current_provider_request_context,
)
from aios.casp_mock_provider import MockProviderFailure, mock_completion
from aios.hooks.stores.queue import addMessage
from aios.hooks.types.agent import AgentSubmitDeclaration
from aios.scheduler.fifo_scheduler import FIFOScheduler
from cerebrum.llm.apis import LLMQuery
from cerebrum.utils import communication


class StepClock:
    def __init__(self, step_ns=1_000_000):
        self.value = 0
        self.step_ns = step_ns

    def __call__(self):
        self.value += self.step_ns
        return self.value


def make_tracer(path, *, enabled=True, clock=None):
    return CASPInstrumentation(
        enabled,
        path,
        run_id="test-run",
        clock_ns=clock or StepClock(),
        wall_clock=lambda: "2026-01-02T03:04:05.000000+00:00",
    )


def test_provider_context_accessor_returns_worker_bound_request(tmp_path):
    tracer = make_tracer(tmp_path / "provider-context.jsonl")
    context = tracer.begin_request(
        agent_execution_id=920001,
        agent_id="example/assistant_agent",
        request_type="llm",
    )
    assert current_provider_request_context() is None
    with bind_provider_context(context, "mock", "mock/casp-deterministic-v1"):
        assert current_provider_request_context() is context
    assert current_provider_request_context() is None


def test_agent_submission_schema_accepts_explicit_semantic_context():
    context = {
        "semantic_workflow_id": "workflow-1",
        "semantic_subtask_id": "workflow-1-answer",
        "semantic_dependencies": [],
    }
    declaration = AgentSubmitDeclaration(
        agent_name="example/assistant_agent", task_input="compute", casp_context=context
    )
    assert declaration.casp_context == context


def read_records(path):
    return [__import__("json").loads(line) for line in path.read_text().splitlines()]


def test_trace_completeness_timestamp_order_and_queue_duration(tmp_path):
    trace_path = tmp_path / "complete.jsonl"
    tracer = make_tracer(trace_path)
    context = tracer.begin_request(
        agent_execution_id=321321,
        agent_id="example/assistant_agent",
        request_type="llm",
    )
    context.attach_syscall(str(uuid.uuid4()), 17)
    syscall = SimpleNamespace(casp_trace_context=context)

    q = Queue()
    addMessage(q, syscall)
    dequeued = q.get_nowait()

    class BatchSyscall:
        casp_trace_context = dequeued.casp_trace_context

        def set_status(self, _value):
            pass

        def set_start_time(self, _value):
            pass

        def get_pid(self):
            return 17

    scheduler = FIFOScheduler.__new__(FIFOScheduler)
    scheduler._execute_batch_syscalls([BatchSyscall()], lambda _batch: None, "LLM")

    context.set_provider("mock", "mock/casp-deterministic-v1")
    context.mark_provider_start()
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=2, total_tokens=13),
        _casp_usage_source="mock_provider",
    )
    context.mark_provider_complete(response=response)
    context.finish(response={"response": {"error": None}})

    record = read_records(trace_path)[0]
    required = {
        "run_id", "request_id", "syscall_id", "agent_execution_id", "agent_id",
        "request_type", "provider", "model", "timestamps", "queue_wait_duration_ms",
        "execution_duration_ms", "provider_duration_ms", "input_tokens", "output_tokens",
        "execution_status", "observation",
    }
    assert required <= record.keys()
    assert record["execution_status"] == "completed"
    assert record["input_tokens"] == 11
    assert record["output_tokens"] == 2
    assert record["total_tokens"] == 13
    assert record["token_usage_source"] == "mock_provider"
    assert record["queue_wait_duration_ms"] == 1.0
    assert record["provider_duration_ms"] == 1.0

    order = [
        "request_arrival", "queue_insertion", "dispatch",
        "provider_request_start", "provider_request_completion", "request_completion",
    ]
    offsets = [record["timestamps"][name]["monotonic_offset_ms"] for name in order]
    assert offsets == sorted(offsets)


def test_concurrent_same_agent_requests_keep_execution_correlation(tmp_path, monkeypatch):
    trace_path = tmp_path / "concurrent.jsonl"
    configure_instrumentation({"enabled": True, "trace_path": str(trace_path), "run_id": "concurrent"})
    barrier = threading.Barrier(2)
    captured = []
    captured_lock = threading.Lock()

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": {"response_message": "ok"}}

    def fake_post(_url, json):
        barrier.wait(timeout=5)
        with captured_lock:
            captured.append(json)
        return Response()

    monkeypatch.setattr(communication.requests, "post", fake_post)
    install_agent_execution_transport()

    def issue(execution_id):
        semantic_context = {
            "semantic_workflow_id": f"wf-{execution_id}",
            "semantic_subtask_id": f"wf-{execution_id}/answer",
            "semantic_dependencies": [],
        }
        context = configure_instrumentation({
            "enabled": True, "trace_path": str(trace_path), "run_id": "concurrent"
        }).begin_request(
            agent_execution_id=execution_id,
            agent_id="example/assistant_agent",
            request_type="llm",
            semantic_workflow_id=semantic_context["semantic_workflow_id"],
            semantic_subtask_id=semantic_context["semantic_subtask_id"],
            semantic_dependencies=semantic_context["semantic_dependencies"],
        )
        with bind_agent_execution(execution_id, semantic_context), bind_request_context(context):
            response = communication.send_request(
                "example/assistant_agent",
                LLMQuery(messages=[{"role": "user", "content": "test"}]),
                base_url="http://mock-kernel",
            )
        context.attach_syscall(str(uuid.uuid4()), execution_id)
        context.finish(response=response)
        return execution_id, context.request_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(issue, (111111, 222222)))

    assert {payload["agent_execution_id"] for payload in captured} == {111111, 222222}
    assert {payload["semantic_subtask_id"] for payload in captured} == {"wf-111111/answer", "wf-222222/answer"}
    assert {payload["agent_name"] for payload in captured} == {"example/assistant_agent"}
    records = read_records(trace_path)
    assert {record["agent_execution_id"] for record in records} == {111111, 222222}
    assert len({record["request_id"] for record in records}) == 2
    assert len({record["syscall_id"] for record in records}) == 2
    assert {record["semantic_subtask_id"] for record in records} == {"wf-111111/answer", "wf-222222/answer"}
    assert {request_id for _, request_id in results} == {record["request_id"] for record in records}
    restore_agent_execution_transport()


def test_provider_failure_is_recorded_without_retry_or_secret_leak(tmp_path):
    trace_path = tmp_path / "failure.jsonl"
    context = make_tracer(trace_path).begin_request(
        agent_execution_id=456456,
        agent_id="example/assistant_agent",
        request_type="llm",
    )
    context.attach_syscall(str(uuid.uuid4()), 18)
    context.mark_queue_inserted()
    context.mark_dispatch()
    context.set_provider("mock", "mock/casp-deterministic-v1")
    context.mark_provider_start()
    fake_groq_key = "gsk_" + "a" * 24
    with pytest.raises(MockProviderFailure) as raised:
        mock_completion(
            model="mock/casp-deterministic-v1",
            messages=[{"role": "user", "content": "failure test"}],
            scenario="provider_error",
            failure_message="Authorization: Bearer " + fake_groq_key,
        )
    context.mark_provider_complete(error=raised.value)
    context.finish(response={"error": "wrapped adapter error"})

    record = read_records(trace_path)[0]
    assert record["execution_status"] == "failed"
    assert record["provider_duration_ms"] is not None
    assert record["error"] == "Authorization: Bearer [REDACTED]"
    assert "wrapped adapter error" not in record["error"]
    assert fake_groq_key not in record["error"]
    assert "[REDACTED]" in record["error"]
    org_id = "org_" + "a" * 24
    assert org_id not in sanitize_error("rate limit in organization " + org_id)


def test_instrumentation_disabled_writes_no_trace(tmp_path):
    trace_path = tmp_path / "disabled.jsonl"
    configure_instrumentation({"enabled": False, "trace_path": str(trace_path)})
    tracer = make_tracer(trace_path, enabled=False)
    assert tracer.begin_request(
        agent_execution_id=1,
        agent_id="example/assistant_agent",
        request_type="llm",
    ) is None
    assert not trace_path.exists()


def test_disabled_transport_keeps_legacy_request_payload(monkeypatch):
    captured = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": {"response_message": "ok"}}

    def fake_post(_url, json):
        captured.append(json)
        return Response()

    monkeypatch.setattr(communication.requests, "post", fake_post)
    configure_instrumentation({"enabled": False, "trace_path": "/tmp/aios-casp-disabled-test.jsonl"})
    install_agent_execution_transport()
    with bind_agent_execution(909090):
        communication.send_request(
            "example/assistant_agent",
            LLMQuery(messages=[{"role": "user", "content": "legacy"}]),
            base_url="http://mock-kernel",
        )
    restore_agent_execution_transport()
    assert "agent_execution_id" not in captured[0]


def test_credential_redaction_masks_common_key_formats():
    fake_groq_key = "gsk_" + "a" * 24
    fake_openai_key = "sk-" + "b" * 24
    error = "api_key=" + fake_groq_key + " Authorization: Bearer " + fake_openai_key
    safe = sanitize_error(error)
    assert fake_groq_key not in safe
    assert fake_openai_key not in safe
    assert "[REDACTED]" in safe
