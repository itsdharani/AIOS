"""Opt-in request tracing for CASP runtime experiments.

The trace records only runtime-observed request/syscall lifecycle data. It does
not assign semantic task IDs, dependencies, deadlines, flexibility labels, or
carbon values.
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator


_REQUEST_CONTEXT: contextvars.ContextVar[TraceContext | None] = contextvars.ContextVar(
    "aios_casp_request_context", default=None
)
_AGENT_EXECUTION_ID: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "aios_casp_agent_execution_id", default=None
)
_AGENT_SEMANTIC_CONTEXT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "aios_casp_agent_semantic_context", default=None
)
_PROVIDER_CONTEXT: contextvars.ContextVar[tuple[TraceContext, str, str] | None] = (
    contextvars.ContextVar("aios_casp_provider_context", default=None)
)

_WRITER_LOCK = threading.Lock()
_CONFIG_LOCK = threading.RLock()
_INSTRUMENTATION: CASPInstrumentation | None = None
_LITELLM_ORIGINAL: Callable[..., Any] | None = None
_CONTEXT_COMPLETION_ORIGINAL: Callable[..., Any] | None = None
_LOCAL_COMPLETION_ORIGINAL: Callable[..., Any] | None = None
_COMMUNICATION_POST_ORIGINAL: Callable[..., Any] | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def sanitize_error(error: BaseException | str | None) -> str | None:
    """Return a short error description with common credential formats masked."""
    if error is None:
        return None
    value = str(error)
    substitutions = (
        (r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+", r"\1[REDACTED]"),
        (r"(?i)(api[_ -]?key|access[_ -]?token|secret|password)\s*[:=]\s*['\"]?[^\s,'\"]+", r"\1=[REDACTED]"),
        (r"\b(?:gsk_[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{20,})\b", "[REDACTED]"),
        (r"\borg_[A-Za-z0-9_-]{12,}\b", "[REDACTED_ORG_ID]"),
        (r"\bBearer\s+[^\s,;]+", "Bearer [REDACTED]"),
    )
    for pattern, replacement in substitutions:
        value = re.sub(pattern, replacement, value)
    return value[:500]


class TraceContext:
    """Mutable, lock-protected lifecycle state for one AIOS request."""

    def __init__(
        self,
        *,
        run_id: str | None,
        agent_execution_id: int | None,
        agent_id: str,
        request_type: str,
        semantic_workflow_id: str | None = None,
        semantic_subtask_id: str | None = None,
        semantic_dependencies: list[str] | None = None,
        origin_monotonic_ns: int,
        origin_wall_time_utc: str,
        writer: Callable[[dict[str, Any]], None],
        clock_ns: Callable[[], int],
        wall_clock: Callable[[], str],
    ) -> None:
        self.run_id = run_id
        self.request_id = str(uuid.uuid4())
        self.syscall_id: str | None = None
        self.aios_pid: int | None = None
        self.agent_execution_id = agent_execution_id
        self.agent_id = agent_id
        self.request_type = request_type
        self.semantic_workflow_id = semantic_workflow_id
        self.semantic_subtask_id = semantic_subtask_id
        self.semantic_dependencies = list(semantic_dependencies or [])
        self.origin_monotonic_ns = origin_monotonic_ns
        self.origin_wall_time_utc = origin_wall_time_utc
        self._writer = writer
        self._clock_ns = clock_ns
        self._wall_clock = wall_clock
        self._lock = threading.RLock()
        self._finished = False
        self._status = "active"
        self._error: str | None = None
        self._assigned_deferral_duration_ms: float | None = None
        self._deferral_selector: str | None = None
        self._deferral_status = "not_deferred"
        self._timestamps: dict[str, tuple[int, str]] = {
            "request_arrival": (clock_ns(), wall_clock())
        }
        self.provider: str | None = None
        self.model: str | None = None
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.total_tokens: int | None = None
        self.token_usage_source: str | None = None

    def _mark(self, name: str) -> None:
        with self._lock:
            self._timestamps.setdefault(name, (self._clock_ns(), self._wall_clock()))

    def attach_syscall(self, syscall_id: str, aios_pid: int | None) -> None:
        with self._lock:
            self.syscall_id = syscall_id
            self.aios_pid = aios_pid

    def mark_queue_inserted(self) -> None:
        self._mark("queue_insertion")

    def mark_eligible(self) -> None:
        """Mark the time the FIFO scheduler first removes this request."""
        self._mark("eligibility")

    def begin_deferral(self, assigned_duration_ms: float, selector: str) -> None:
        with self._lock:
            if self._finished or self._deferral_status != "not_deferred":
                return
            self._timestamps.setdefault("deferral_start", (self._clock_ns(), self._wall_clock()))
            self._assigned_deferral_duration_ms = float(assigned_duration_ms)
            self._deferral_selector = selector
            self._deferral_status = "held"

    def release_deferral(self) -> bool:
        with self._lock:
            # A request may have timed out or been cancelled while it was in
            # the timer heap. Do not make a terminal request ready to dispatch.
            if self._finished or self._deferral_status != "held":
                return False
            self._timestamps.setdefault("deferral_release", (self._clock_ns(), self._wall_clock()))
            self._deferral_status = "released"
            return True

    def mark_dispatch(self) -> bool:
        """Record the dispatch boundary once, unless this request is terminal."""
        with self._lock:
            if self._finished:
                return False
            self._timestamps.setdefault("dispatch", (self._clock_ns(), self._wall_clock()))
            return True

    def terminal_snapshot(self) -> tuple[bool, str, str | None]:
        with self._lock:
            return self._finished, self._status, self._error

    def has_timestamp(self, name: str) -> bool:
        with self._lock:
            return name in self._timestamps

    def set_provider(self, provider: str | None, model: str | None) -> None:
        with self._lock:
            self.provider = provider
            self.model = model

    def mark_provider_start(self) -> None:
        self._mark("provider_request_start")

    def mark_provider_complete(self, response: Any = None, error: BaseException | None = None) -> None:
        self._mark("provider_request_completion")
        with self._lock:
            if error is not None:
                self._status = "failed"
                self._error = sanitize_error(error)
                return
            usage = getattr(response, "usage", None)
            if usage is None and isinstance(response, dict):
                usage = response.get("usage")
            if usage is not None:
                self.input_tokens = self._usage_value(usage, "prompt_tokens", "input_tokens")
                self.output_tokens = self._usage_value(usage, "completion_tokens", "output_tokens")
                total = self._usage_value(usage, "total_tokens")
                if total is None and self.input_tokens is not None and self.output_tokens is not None:
                    total = self.input_tokens + self.output_tokens
                self.total_tokens = total
                self.token_usage_source = getattr(response, "_casp_usage_source", "provider_response")

    @staticmethod
    def _usage_value(usage: Any, *names: str) -> int | None:
        for name in names:
            value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return None

    def finish(
        self,
        response: Any = None,
        error: BaseException | str | None = None,
        *,
        terminal_status: str | None = None,
    ) -> None:
        with self._lock:
            if self._finished:
                return
            if terminal_status in {"cancelled", "timed_out"} and self._deferral_status == "held":
                self._timestamps.setdefault(
                    "deferral_cancelled", (self._clock_ns(), self._wall_clock())
                )
            self._timestamps.setdefault("request_completion", (self._clock_ns(), self._wall_clock()))
            response_error = getattr(response, "error", None)
            if response_error is None and isinstance(response, dict):
                response_error = response.get("error")
            if terminal_status in {"cancelled", "timed_out"}:
                self._status = terminal_status
                self._error = sanitize_error(error) if error is not None else None
                if self._deferral_status == "held":
                    self._deferral_status = terminal_status
            elif error is not None:
                self._status = "failed"
                self._error = sanitize_error(error)
            elif response_error and self._status != "failed":
                self._status = "failed"
                self._error = sanitize_error(response_error)
            elif self._status != "failed":
                self._status = "completed"
            self._finished = True
            self._writer(self.to_record())

    def to_record(self) -> dict[str, Any]:
        with self._lock:
            timestamps = {
                name: {
                    "timestamp_utc": wall,
                    "monotonic_offset_ms": round((mono - self.origin_monotonic_ns) / 1_000_000, 6),
                }
                for name, (mono, wall) in self._timestamps.items()
            }
            mono = {name: pair[0] for name, pair in self._timestamps.items()}
            hold_end = (
                "deferral_release" if "deferral_release" in mono else
                "deferral_cancelled" if "deferral_cancelled" in mono else None
            )
            hold_ns = (
                max(0, mono[hold_end] - mono["deferral_start"])
                if "deferral_start" in mono and hold_end is not None else None
            )
            queue_wait = None
            if "dispatch" in mono and "queue_insertion" in mono:
                queue_ns = mono["dispatch"] - mono["queue_insertion"]
                queue_wait = round(max(0, queue_ns - (hold_ns or 0)) / 1_000_000, 6)
            pre_eligibility_wait = (
                round((mono["eligibility"] - mono["queue_insertion"]) / 1_000_000, 6)
                if "eligibility" in mono and "queue_insertion" in mono else None
            )
            post_release_wait = (
                round((mono["dispatch"] - mono["deferral_release"]) / 1_000_000, 6)
                if "dispatch" in mono and "deferral_release" in mono else None
            )
            arrival_to_dispatch = (
                round((mono["dispatch"] - mono["request_arrival"]) / 1_000_000, 6)
                if "dispatch" in mono else None
            )
            execution_duration = (
                round((mono["request_completion"] - mono["dispatch"]) / 1_000_000, 6)
                if "request_completion" in mono and "dispatch" in mono else None
            )
            request_duration = (
                round((mono["request_completion"] - mono["request_arrival"]) / 1_000_000, 6)
                if "request_completion" in mono else None
            )
            provider_duration = (
                round((mono["provider_request_completion"] - mono["provider_request_start"]) / 1_000_000, 6)
                if "provider_request_completion" in mono and "provider_request_start" in mono else None
            )
            observed = [
                "request_id", "agent_id", "request_type", "request_arrival",
                "queue_insertion", "dispatch", "request_completion", "status",
            ]
            if self.agent_execution_id is not None:
                observed.append("agent_execution_id")
            if self.semantic_subtask_id is not None:
                observed.extend(("semantic_workflow_id", "semantic_subtask_id"))
            if self.semantic_dependencies:
                observed.append("semantic_dependencies")
            if self.syscall_id is not None:
                observed.extend(("syscall_id", "aios_pid"))
            if self.provider is not None:
                observed.extend(("provider", "model"))
            if self.provider is not None and "provider_request_start" in mono:
                observed.extend(("provider_request_start", "provider_request_completion"))
            if self.token_usage_source is not None:
                observed.extend(("token_usage", "token_usage_source"))
            return {
                "trace_schema_version": "1.1",
                "run_id": self.run_id,
                "clock_origin": {
                    "wall_time_utc": self.origin_wall_time_utc,
                    "monotonic_ns": self.origin_monotonic_ns,
                },
                "request_id": self.request_id,
                "syscall_id": self.syscall_id,
                "aios_pid": self.aios_pid,
                "agent_execution_id": self.agent_execution_id,
                "agent_id": self.agent_id,
                "request_type": self.request_type,
                "semantic_workflow_id": self.semantic_workflow_id,
                "semantic_subtask_id": self.semantic_subtask_id,
                "semantic_dependencies": self.semantic_dependencies,
                "provider": self.provider,
                "model": self.model,
                "timestamps": timestamps,
                "queue_wait_duration_ms": queue_wait,
                "pre_eligibility_queue_wait_duration_ms": pre_eligibility_wait,
                "post_release_queue_wait_duration_ms": post_release_wait,
                "assigned_deferral_duration_ms": self._assigned_deferral_duration_ms,
                "actual_deferral_duration_ms": (round(hold_ns / 1_000_000, 6)
                                                 if hold_ns is not None else None),
                "deferral_selector": self._deferral_selector,
                "deferral_status": self._deferral_status,
                "arrival_to_dispatch_duration_ms": arrival_to_dispatch,
                "execution_duration_ms": execution_duration,
                "request_duration_ms": request_duration,
                "provider_duration_ms": provider_duration,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "token_usage_source": self.token_usage_source,
                "execution_status": self._status,
                "error": self._error,
                "observation": {
                    "runtime_observed": observed,
                    "inferred": [],
                    "unavailable": [
                        *([] if self.semantic_subtask_id is not None else ["semantic_subtask_id"]),
                        *([] if self.semantic_dependencies else ["dependencies"]),
                        "deadline", "task_flexibility", "future_workflow", "carbon_intensity",
                    ],
                },
            }


class CASPInstrumentation:
    def __init__(
        self,
        enabled: bool,
        trace_path: str | Path | None,
        run_id: str | None = None,
        *,
        clock_ns: Callable[[], int] | None = None,
        wall_clock: Callable[[], str] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.path = Path(trace_path).expanduser() if trace_path else (
            Path.home() / ".local/share/aios/casp/execution-traces.jsonl"
        )
        self.run_id = run_id
        self.clock_ns = clock_ns or __import__("time").monotonic_ns
        self.wall_clock = wall_clock or _utc_now
        self.origin_monotonic_ns = self.clock_ns()
        self.origin_wall_time_utc = self.wall_clock()

    def begin_request(
        self,
        *,
        agent_execution_id: int | None,
        agent_id: str,
        request_type: str,
        semantic_workflow_id: str | None = None,
        semantic_subtask_id: str | None = None,
        semantic_dependencies: list[str] | None = None,
    ) -> TraceContext | None:
        if not self.enabled:
            return None
        return TraceContext(
            run_id=self.run_id,
            agent_execution_id=agent_execution_id,
            agent_id=agent_id,
            request_type=request_type,
            semantic_workflow_id=semantic_workflow_id,
            semantic_subtask_id=semantic_subtask_id,
            semantic_dependencies=semantic_dependencies,
            origin_monotonic_ns=self.origin_monotonic_ns,
            origin_wall_time_utc=self.origin_wall_time_utc,
            writer=self.write_record,
            clock_ns=self.clock_ns,
            wall_clock=self.wall_clock,
        )

    def write_record(self, record: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with _WRITER_LOCK:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
                stream.flush()


def configure_instrumentation(config: dict[str, Any] | None) -> CASPInstrumentation:
    """Replace the process tracer from the opt-in AIOS configuration."""
    global _INSTRUMENTATION
    config = config or {}
    enabled = bool(config.get("enabled", False))
    trace_path = config.get("trace_path") or os.environ.get("CASP_TRACE_PATH")
    run_id = config.get("run_id") or os.environ.get("CASP_RUN_ID")
    with _CONFIG_LOCK:
        _INSTRUMENTATION = CASPInstrumentation(enabled, trace_path, run_id)
        if enabled:
            install_litellm_completion_hook()
        return _INSTRUMENTATION


def get_instrumentation() -> CASPInstrumentation:
    global _INSTRUMENTATION
    with _CONFIG_LOCK:
        if _INSTRUMENTATION is None:
            _INSTRUMENTATION = CASPInstrumentation(False, None)
        return _INSTRUMENTATION


def current_request_context() -> TraceContext | None:
    return _REQUEST_CONTEXT.get()


def current_provider_request_context() -> TraceContext | None:
    """Return the trace bound to the provider worker, if one is active.

    AIOS provider calls may run in an executor thread where the inbound HTTP
    request ContextVar is not propagated. `bind_provider_context()` carries
    the same TraceContext explicitly across that boundary.
    """
    scope = _PROVIDER_CONTEXT.get()
    return scope[0] if scope is not None else None


@contextmanager
def bind_request_context(context: TraceContext | None) -> Iterator[None]:
    token = _REQUEST_CONTEXT.set(context)
    try:
        yield
    finally:
        _REQUEST_CONTEXT.reset(token)


@contextmanager
def bind_agent_execution(
    execution_id: int, semantic_context: dict[str, Any] | None = None
) -> Iterator[None]:
    token = _AGENT_EXECUTION_ID.set(execution_id)
    semantic_token = _AGENT_SEMANTIC_CONTEXT.set(semantic_context)
    try:
        yield
    finally:
        _AGENT_SEMANTIC_CONTEXT.reset(semantic_token)
        _AGENT_EXECUTION_ID.reset(token)


def current_agent_execution_id() -> int | None:
    return _AGENT_EXECUTION_ID.get()


def current_agent_semantic_context() -> dict[str, Any] | None:
    return _AGENT_SEMANTIC_CONTEXT.get()


def install_agent_execution_transport() -> None:
    """Add the current execution ID to Cerebrum's local `/query` payload."""
    global _COMMUNICATION_POST_ORIGINAL
    with _CONFIG_LOCK:
        if _COMMUNICATION_POST_ORIGINAL is not None:
            return
        from cerebrum.utils import communication

        _COMMUNICATION_POST_ORIGINAL = communication.post

        def post_with_execution_id(base_url: str, endpoint: str, data: dict[str, Any]):
            execution_id = current_agent_execution_id()
            if get_instrumentation().enabled and endpoint == "/query" and execution_id is not None:
                data = dict(data)
                data["agent_execution_id"] = execution_id
                semantic_context = current_agent_semantic_context()
                if semantic_context is not None:
                    data.update(semantic_context)
            return _COMMUNICATION_POST_ORIGINAL(base_url, endpoint, data)

        post_with_execution_id.__name__ = "post_with_casp_execution_id"
        communication.post = post_with_execution_id


def restore_agent_execution_transport() -> None:
    """Restore Cerebrum's original transport (primarily for isolated tests)."""
    global _COMMUNICATION_POST_ORIGINAL
    with _CONFIG_LOCK:
        if _COMMUNICATION_POST_ORIGINAL is None:
            return
        from cerebrum.utils import communication

        communication.post = _COMMUNICATION_POST_ORIGINAL
        _COMMUNICATION_POST_ORIGINAL = None


@contextmanager
def bind_provider_context(context: TraceContext | None, provider: str, model: str) -> Iterator[None]:
    if context is None:
        yield
        return
    context.set_provider(provider, model)
    token = _PROVIDER_CONTEXT.set((context, provider, model))
    try:
        yield
    finally:
        _PROVIDER_CONTEXT.reset(token)


def install_litellm_completion_hook() -> None:
    """Measure actual LiteLLM completion calls, including SimpleContextManager."""
    global _LITELLM_ORIGINAL, _CONTEXT_COMPLETION_ORIGINAL, _LOCAL_COMPLETION_ORIGINAL
    with _CONFIG_LOCK:
        if _LITELLM_ORIGINAL is not None:
            return
        import litellm

        _LITELLM_ORIGINAL = litellm.completion

        def measured_completion(*args: Any, **kwargs: Any):
            return call_provider(_LITELLM_ORIGINAL, *args, **kwargs)

        measured_completion.__name__ = "casp_measured_litellm_completion"
        litellm.completion = measured_completion
        try:
            from aios.context import simple_context

            _CONTEXT_COMPLETION_ORIGINAL = simple_context.completion
            simple_context.completion = measured_completion
        except Exception:
            _CONTEXT_COMPLETION_ORIGINAL = None
        try:
            from aios.llm_core import local

            _LOCAL_COMPLETION_ORIGINAL = local.completion
            local.completion = measured_completion
        except Exception:
            _LOCAL_COMPLETION_ORIGINAL = None


def call_provider(callback: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Measure one actual provider-boundary call in the current LLM worker."""
    scope = _PROVIDER_CONTEXT.get()
    if scope is None or not get_instrumentation().enabled:
        return callback(*args, **kwargs)
    trace, _provider, _model = scope
    trace.mark_provider_start()
    try:
        response = callback(*args, **kwargs)
    except BaseException as error:
        trace.mark_provider_complete(error=error)
        raise
    trace.mark_provider_complete(response=response)
    return response
