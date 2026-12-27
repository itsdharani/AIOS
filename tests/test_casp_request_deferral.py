"""Offline correctness tests for bounded pre-dispatch LLM request holding."""

from __future__ import annotations

import os
from queue import Empty, Queue
import threading
import time
from types import SimpleNamespace
import uuid
from pathlib import Path

import pytest

os.environ.setdefault("AIOS_CONFIG_PATH", str(Path(__file__).with_name("casp_test_config.yaml")))

from aios.casp_instrumentation import CASPInstrumentation
from aios.hooks.stores.queue import addMessage
from aios.scheduler.fifo_scheduler import FIFOScheduler
from aios.scheduler.request_deferral import RequestDeferralPolicy


class FakeSyscall:
    def __init__(self, context):
        self.casp_trace_context = context
        self.event = threading.Event()
        self.status = "active"
        self.response = None
        self.pid = context.aios_pid
        self.agent_name = context.agent_id

    def set_status(self, value):
        self.status = value

    def set_start_time(self, _value):
        pass

    def set_end_time(self, _value):
        pass

    def set_response(self, value):
        self.response = value

    def get_pid(self):
        return self.pid


class FakeLLM:
    def __init__(self, *, fail_request_ids=()):
        self.executed = []
        self.batches = []
        self.lock = threading.Lock()
        self.fail_request_ids = set(fail_request_ids)

    def execute_llm_syscalls(self, batch):
        with self.lock:
            self.batches.append([item.casp_trace_context.request_id for item in batch])
        for syscall in batch:
            context = syscall.casp_trace_context
            with self.lock:
                self.executed.append(context.request_id)
            context.mark_provider_start()
            if context.request_id in self.fail_request_ids:
                error = RuntimeError("mock provider timeout")
                context.mark_provider_complete(error=error)
                context.finish(error=error)
                syscall.set_status("done")
                syscall.event.set()
                continue
            response = SimpleNamespace(usage=None, error=None)
            context.mark_provider_complete(response=response)
            context.finish(response=response)
            syscall.set_response(response)
            syscall.set_status("done")
            syscall.event.set()


def make_request(tracer, agent_id, execution_id, pid, *, semantic_subtask_id=None):
    context = tracer.begin_request(
        agent_execution_id=execution_id,
        agent_id=agent_id,
        request_type="llm",
        semantic_workflow_id="wf-test" if semantic_subtask_id else None,
        semantic_subtask_id=semantic_subtask_id,
        semantic_dependencies=[],
    )
    context.attach_syscall(str(uuid.uuid4()), pid)
    syscall = FakeSyscall(context)
    queue = Queue()
    addMessage(queue, syscall)
    return context, syscall, queue


def make_scheduler(queue, *, deferral=None, llm=None, batch_interval=0.005):
    scheduler = FIFOScheduler.__new__(FIFOScheduler)
    scheduler.batch_interval = batch_interval
    scheduler.request_deferral = RequestDeferralPolicy(deferral)
    scheduler._deferral_condition = threading.Condition()
    scheduler._deferral_heap = []
    from collections import deque
    import itertools
    scheduler._released_deferrals = deque()
    scheduler._deferral_sequence = itertools.count()
    scheduler.get_llm_syscall = queue.get_nowait
    scheduler.llm = llm or FakeLLM()
    scheduler.active = True
    scheduler.processing_threads = {}
    return scheduler


def run_scheduler_threads(scheduler):
    processors = [scheduler.process_llm_requests]
    if scheduler.request_deferral.enabled:
        processors.append(scheduler.process_deferred_llm_requests)
    scheduler.start_processing_threads(processors)


def stop_scheduler_threads(scheduler):
    scheduler.active = False
    with scheduler._deferral_condition:
        scheduler._deferral_condition.notify_all()
    scheduler.stop_processing_threads()


def wait_for(events, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(event.is_set() for event in events):
            return
        time.sleep(0.002)
    assert all(event.is_set() for event in events)


def test_disabled_mode_keeps_existing_fifo_order_and_does_not_hold(tmp_path):
    tracer = CASPInstrumentation(True, tmp_path / "disabled.jsonl", run_id="disabled")
    queue = Queue()
    requests = [make_request(tracer, f"agent-{index}", index + 1, index + 1)
                for index in range(3)]
    for _, _, request_queue in requests:
        queue.put(request_queue.get_nowait())
    llm = FakeLLM()
    scheduler = make_scheduler(queue, deferral={"enabled": False}, llm=llm)
    run_scheduler_threads(scheduler)
    try:
        wait_for([syscall.event for _, syscall, _ in requests])
    finally:
        stop_scheduler_threads(scheduler)
    contexts = [context for context, _, _ in requests]
    assert llm.executed == [context.request_id for context in contexts]
    assert len(llm.batches) == 1
    assert all(context._deferral_status == "not_deferred" for context in contexts)
    assert all(context._assigned_deferral_duration_ms is None for context in contexts)


def test_one_request_is_held_while_same_type_and_other_agent_progress(tmp_path):
    tracer = CASPInstrumentation(True, tmp_path / "concurrent.jsonl", run_id="concurrent")
    queue = Queue()
    held = make_request(tracer, "example/assistant_agent", 101, 11)
    same_type_peer = make_request(tracer, "example/assistant_agent", 202, 12)
    other_agent = make_request(tracer, "example/language_tutor", 303, 13)
    for _, syscall, request_queue in (held, same_type_peer, other_agent):
        queue.put(request_queue.get_nowait())
    llm = FakeLLM()
    scheduler = make_scheduler(queue, deferral={
        "enabled": True,
        "agent_ids": ["example/assistant_agent"],
        "hold_ms": 100,
        "max_hold_ms": 250,
        "max_requests_per_selector": 1,
    }, llm=llm)
    run_scheduler_threads(scheduler)
    try:
        wait_for([same_type_peer[1].event, other_agent[1].event])
        assert not held[1].event.wait(0.025)
        wait_for([held[1].event])
    finally:
        stop_scheduler_threads(scheduler)

    record = held[0].to_record()
    timestamps = record["timestamps"]
    assert held[0].request_id in llm.executed
    assert same_type_peer[0].request_id in llm.executed
    assert other_agent[0].request_id in llm.executed
    assert len(llm.executed) == len(set(llm.executed)) == 3
    assert held[0].syscall_id != same_type_peer[0].syscall_id
    assert held[0].agent_execution_id == 101
    assert same_type_peer[0].agent_execution_id == 202
    assert timestamps["queue_insertion"]["monotonic_offset_ms"] <= timestamps["eligibility"]["monotonic_offset_ms"]
    assert timestamps["eligibility"]["monotonic_offset_ms"] <= timestamps["deferral_start"]["monotonic_offset_ms"]
    assert timestamps["deferral_start"]["monotonic_offset_ms"] < timestamps["deferral_release"]["monotonic_offset_ms"]
    assert timestamps["deferral_release"]["monotonic_offset_ms"] <= timestamps["dispatch"]["monotonic_offset_ms"]
    assert record["assigned_deferral_duration_ms"] == 100
    assert 90 <= record["actual_deferral_duration_ms"] <= 180
    assert record["queue_wait_duration_ms"] < 90
    assert record["deferral_selector"] == "agent_id:example/assistant_agent"
    assert record["deferral_status"] == "released"


@pytest.mark.parametrize("terminal_hook", ["set_start_time", "set_status"])
def test_request_that_becomes_terminal_before_adapter_handoff_is_not_dispatched(tmp_path, terminal_hook):
    tracer = CASPInstrumentation(
        True, tmp_path / f"terminal-before-handoff-{terminal_hook}.jsonl",
        run_id=f"terminal-before-handoff-{terminal_hook}",
    )
    context, syscall, _ = make_request(tracer, "example/assistant_agent", 808, 18)

    def finish_before_handoff(_value):
        context.finish(error="request timed out before adapter handoff", terminal_status="timed_out")

    setattr(syscall, terminal_hook, finish_before_handoff)
    scheduler = make_scheduler(Queue(), deferral={"enabled": False}, llm=FakeLLM())
    handed_off = []
    scheduler._execute_batch_syscalls(
        [syscall], lambda batch: handed_off.extend(batch), "LLM"
    )

    record = context.to_record()
    assert handed_off == []
    assert record["execution_status"] == "timed_out"
    assert "dispatch" not in record["timestamps"]
    assert syscall.response.status_code == 504
    assert syscall.event.is_set()


def test_later_batch_preparation_cannot_dispatch_an_earlier_terminal_request(tmp_path):
    tracer = CASPInstrumentation(True, tmp_path / "batch-preparation-race.jsonl", run_id="batch-preparation-race")
    first_context, first_syscall, _ = make_request(tracer, "example/assistant_agent", 809, 19)
    second_context, second_syscall, _ = make_request(tracer, "example/language_tutor", 810, 20)

    def terminalize_first_during_second_preparation(_value):
        first_context.finish(error="first request timed out before batch handoff", terminal_status="timed_out")

    second_syscall.set_start_time = terminalize_first_during_second_preparation
    scheduler = make_scheduler(Queue(), deferral={"enabled": False}, llm=FakeLLM())
    handed_off = []
    scheduler._execute_batch_syscalls(
        [first_syscall, second_syscall], lambda batch: handed_off.extend(batch), "LLM"
    )

    assert handed_off == [second_syscall]
    assert "dispatch" not in first_context.to_record()["timestamps"]
    assert first_syscall.response.status_code == 504
    assert first_syscall.event.is_set()
    assert "dispatch" in second_context.to_record()["timestamps"]


def test_cancellation_cleanup_finishes_before_dispatch_commit(tmp_path):
    tracer = CASPInstrumentation(True, tmp_path / "cleanup-before-dispatch.jsonl", run_id="cleanup-before-dispatch")
    first_context, first_syscall, _ = make_request(tracer, "example/assistant_agent", 811, 21)
    second_context, second_syscall, _ = make_request(tracer, "example/language_tutor", 812, 22)

    def terminalize_first_during_preparation(_value):
        first_context.finish(error="first request timed out", terminal_status="timed_out")

    first_syscall.set_start_time = terminalize_first_during_preparation
    original_set_response = first_syscall.set_response

    def terminalize_second_during_cancellation(_response):
        second_context.finish(error="second request timed out before adapter handoff", terminal_status="timed_out")
        original_set_response(_response)

    first_syscall.set_response = terminalize_second_during_cancellation
    scheduler = make_scheduler(Queue(), deferral={"enabled": False}, llm=FakeLLM())
    handed_off = []
    scheduler._execute_batch_syscalls(
        [first_syscall, second_syscall], lambda batch: handed_off.extend(batch), "LLM"
    )

    assert handed_off == []
    assert "dispatch" not in first_context.to_record()["timestamps"]
    assert "dispatch" not in second_context.to_record()["timestamps"]
    assert second_context.to_record()["execution_status"] == "timed_out"
    assert second_syscall.response.status_code == 504
    assert second_syscall.event.is_set()


def test_immediate_nonselected_request_and_provider_failure_are_recorded(tmp_path):
    tracer = CASPInstrumentation(True, tmp_path / "failure.jsonl", run_id="failure")
    context, syscall, request_queue = make_request(tracer, "example/language_tutor", 404, 14)
    queue = Queue()
    queue.put(request_queue.get_nowait())
    llm = FakeLLM(fail_request_ids={context.request_id})
    scheduler = make_scheduler(queue, deferral={
        "enabled": True,
        "agent_ids": ["example/assistant_agent"],
        "hold_ms": 50,
        "max_hold_ms": 100,
    }, llm=llm)
    run_scheduler_threads(scheduler)
    try:
        wait_for([syscall.event])
    finally:
        stop_scheduler_threads(scheduler)
    record = context.to_record()
    assert record["execution_status"] == "failed"
    assert record["deferral_status"] == "not_deferred"
    assert record["assigned_deferral_duration_ms"] is None
    assert record["provider_duration_ms"] is not None
    assert record["error"] == "mock provider timeout"


def test_dispatch_timestamp_is_not_recorded_when_timer_releases_request(tmp_path):
    tracer = CASPInstrumentation(True, tmp_path / "dispatch-boundary.jsonl", run_id="dispatch-boundary")
    context, syscall, _ = make_request(tracer, "example/assistant_agent", 450, 145)
    scheduler = make_scheduler(Queue(), deferral={
        "enabled": True,
        "agent_ids": ["example/assistant_agent"],
        "hold_ms": 25,
        "max_hold_ms": 50,
    })
    context.mark_eligible()
    context.begin_deferral(25, "agent_id:example/assistant_agent")
    assert context.release_deferral()
    scheduler._released_deferrals.append(syscall)

    batch, cancelled = scheduler._take_released_deferrals()
    assert not cancelled
    assert batch == [syscall]
    assert not context.has_timestamp("dispatch")

    scheduler._execute_batch_syscalls(batch, scheduler.llm.execute_llm_syscalls, "LLM")
    record = context.to_record()
    assert record["timestamps"]["deferral_release"]["monotonic_offset_ms"] <= record["timestamps"]["dispatch"]["monotonic_offset_ms"]
    assert record["timestamps"]["dispatch"]["monotonic_offset_ms"] <= record["timestamps"]["provider_request_start"]["monotonic_offset_ms"]


@pytest.mark.parametrize("terminal_status, expected_code", [("timed_out", 504), ("cancelled", 503)])
def test_terminal_request_while_held_is_not_dispatched(tmp_path, terminal_status, expected_code):
    tracer = CASPInstrumentation(True, tmp_path / f"{terminal_status}.jsonl", run_id=terminal_status)
    context, syscall, request_queue = make_request(tracer, "example/assistant_agent", 606, 16)
    queue = Queue()
    queue.put(request_queue.get_nowait())
    llm = FakeLLM()
    scheduler = make_scheduler(queue, deferral={
        "enabled": True,
        "agent_ids": ["example/assistant_agent"],
        "hold_ms": 60,
        "max_hold_ms": 100,
    }, llm=llm)
    run_scheduler_threads(scheduler)
    try:
        deadline = time.monotonic() + 1
        while context._deferral_status != "held" and time.monotonic() < deadline:
            time.sleep(0.002)
        assert context._deferral_status == "held"
        context.finish(error=f"mock request {terminal_status}", terminal_status=terminal_status)
        wait_for([syscall.event])
    finally:
        stop_scheduler_threads(scheduler)

    record = context.to_record()
    assert llm.executed == []
    assert record["execution_status"] == terminal_status
    assert record["deferral_status"] == terminal_status
    assert "dispatch" not in record["timestamps"]
    assert syscall.response.status_code == expected_code


def test_shutdown_cancels_a_held_request_and_wakes_waiter(tmp_path):
    tracer = CASPInstrumentation(True, tmp_path / "shutdown.jsonl", run_id="shutdown")
    context, syscall, request_queue = make_request(tracer, "example/assistant_agent", 505, 15)
    queue = Queue()
    queue.put(request_queue.get_nowait())
    llm = FakeLLM()
    scheduler = make_scheduler(queue, deferral={
        "enabled": True,
        "agent_ids": ["example/assistant_agent"],
        "hold_ms": 500,
        "max_hold_ms": 1000,
    }, llm=llm)
    run_scheduler_threads(scheduler)
    try:
        deadline = time.monotonic() + 1
        while context._deferral_status != "held" and time.monotonic() < deadline:
            time.sleep(0.002)
        assert context._deferral_status == "held"
    finally:
        stop_scheduler_threads(scheduler)
    record = context.to_record()
    assert syscall.event.is_set()
    assert syscall.response.error.startswith("LLM request cancelled")
    assert record["execution_status"] == "cancelled"
    assert record["deferral_status"] == "cancelled"
    assert record["timestamps"]["deferral_cancelled"]["monotonic_offset_ms"] <= record["timestamps"]["request_completion"]["monotonic_offset_ms"]
    assert context.request_id not in llm.executed


@pytest.mark.parametrize("config", [
    [],
    {"enabled": "false"},
    {"enabled": True, "hold_ms": 1},
    {"enabled": True, "agent_ids": ["x"], "hold_ms": 0},
    {"enabled": True, "agent_ids": ["x"], "hold_ms": 5, "max_hold_ms": 4},
    {"enabled": True, "agent_ids": ["x"], "hold_ms": float("inf")},
    {"enabled": True, "agent_ids": ["x"], "hold_ms": "5"},
    {"enabled": True, "agent_ids": ["x"], "hold_ms": 5, "max_requests_per_selector": 0},
])
def test_invalid_deferral_configuration_is_rejected(config):
    with pytest.raises(ValueError):
        RequestDeferralPolicy(config)


def test_exact_execution_id_selector_is_one_shot_and_does_not_match_agent_name_alone(tmp_path):
    tracer = CASPInstrumentation(True, tmp_path / "selector.jsonl", run_id="selector")
    policy = RequestDeferralPolicy({
        "enabled": True,
        "agent_execution_ids": [707],
        "hold_ms": 25,
        "max_hold_ms": 50,
    })
    first = make_request(tracer, "same/agent_type", 706, 16)[1]
    selected = make_request(tracer, "same/agent_type", 707, 17)[1]
    repeated = make_request(tracer, "same/agent_type", 707, 18)[1]
    assert policy.select(first) is None
    assert policy.select(selected) == (25, "agent_execution_id:707")
    assert policy.select(repeated) is None


def test_semantic_selector_holds_only_the_designated_subtask_after_eligibility(tmp_path):
    tracer = CASPInstrumentation(True, tmp_path / "semantic-selector.jsonl", run_id="semantic-selector")
    queue = Queue()
    selected = make_request(tracer, "same/agent_type", 801, 21, semantic_subtask_id="wf-a/critical")
    peer = make_request(tracer, "same/agent_type", 802, 22, semantic_subtask_id="wf-a/peer")
    queue.put(selected[1])
    queue.put(peer[1])
    llm = FakeLLM()
    scheduler = make_scheduler(queue, deferral={
        "enabled": True, "semantic_subtask_ids": ["wf-a/critical"],
        "hold_ms": 60, "max_hold_ms": 100,
    }, llm=llm)
    run_scheduler_threads(scheduler)
    try:
        wait_for([peer[1].event])
        assert not selected[1].event.wait(0.01)
        wait_for([selected[1].event])
    finally:
        stop_scheduler_threads(scheduler)
    record = selected[0].to_record()
    assert record["semantic_subtask_id"] == "wf-a/critical"
    assert record["deferral_selector"] == "semantic_subtask_id:wf-a/critical"
    assert record["timestamps"]["eligibility"]["monotonic_offset_ms"] <= record["timestamps"]["deferral_start"]["monotonic_offset_ms"]
    assert record["timestamps"]["deferral_release"]["monotonic_offset_ms"] <= record["timestamps"]["dispatch"]["monotonic_offset_ms"]
    assert len(llm.executed) == 2 and len(set(llm.executed)) == 2
