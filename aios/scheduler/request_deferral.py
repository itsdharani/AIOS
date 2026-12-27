"""One-shot selectors for bounded native AIOS LLM-request deferral.

This is an opt-in experiment gate, not a scheduler policy. It selects requests
before provider dispatch and never pauses an active provider call.
"""

from __future__ import annotations

import math
import threading
from typing import Any


class RequestDeferralPolicy:
    """Validate and consume exact, one-shot request selectors."""

    MAX_HOLD_MS = 300_000.0

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise ValueError("request_deferral must be an object")
        enabled = config.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        self.enabled = enabled
        self.hold_ms = config.get("hold_ms", 0.0)
        self.max_hold_ms = config.get("max_hold_ms", self.MAX_HOLD_MS)
        self.max_requests_per_selector = config.get("max_requests_per_selector", 1)
        self.agent_ids = self._string_set(config.get("agent_ids", []), "agent_ids")
        self.agent_execution_ids = self._integer_set(
            config.get("agent_execution_ids", []), "agent_execution_ids"
        )
        self.semantic_subtask_ids = self._string_set(
            config.get("semantic_subtask_ids", []), "semantic_subtask_ids"
        )
        self._consumed: dict[tuple[str, Any], int] = {}
        self._lock = threading.Lock()
        if not self.enabled:
            return
        if not self.agent_ids and not self.agent_execution_ids and not self.semantic_subtask_ids:
            raise ValueError(
                "enabled request deferral requires agent_ids, agent_execution_ids, or semantic_subtask_ids"
            )
        if (isinstance(self.hold_ms, bool) or not isinstance(self.hold_ms, (int, float))
                or not math.isfinite(self.hold_ms) or not 0 < self.hold_ms <= self.MAX_HOLD_MS):
            raise ValueError(f"hold_ms must be finite and within (0, {self.MAX_HOLD_MS}] ")
        if (isinstance(self.max_hold_ms, bool) or not isinstance(self.max_hold_ms, (int, float))
                or not math.isfinite(self.max_hold_ms)
                or not 0 < self.max_hold_ms <= self.MAX_HOLD_MS):
            raise ValueError(f"max_hold_ms must be finite and within (0, {self.MAX_HOLD_MS}] ")
        if self.hold_ms > self.max_hold_ms:
            raise ValueError("hold_ms cannot exceed max_hold_ms")
        if (isinstance(self.max_requests_per_selector, bool)
                or not isinstance(self.max_requests_per_selector, int)
                or self.max_requests_per_selector < 1):
            raise ValueError("max_requests_per_selector must be a positive integer")

    @staticmethod
    def _string_set(value: Any, name: str) -> frozenset[str]:
        if not isinstance(value, (list, tuple, set, frozenset)):
            raise ValueError(f"{name} must be a list of non-empty strings")
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError(f"{name} must contain only non-empty strings")
        return frozenset(item.strip() for item in value)

    @staticmethod
    def _integer_set(value: Any, name: str) -> frozenset[int]:
        if not isinstance(value, (list, tuple, set, frozenset)):
            raise ValueError(f"{name} must be a list of positive integers")
        if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in value):
            raise ValueError(f"{name} must contain only positive integers")
        return frozenset(value)

    def select(self, syscall: Any) -> tuple[float, str] | None:
        """Return one configured selector for this request, at most once per cap."""
        if not self.enabled:
            return None
        context = getattr(syscall, "casp_trace_context", None)
        if context is None:
            return None
        candidates = []
        semantic_subtask_id = getattr(context, "semantic_subtask_id", None)
        if semantic_subtask_id in self.semantic_subtask_ids:
            candidates.append(("semantic_subtask_id", semantic_subtask_id))
        execution_id = getattr(context, "agent_execution_id", None)
        if execution_id in self.agent_execution_ids:
            candidates.append(("agent_execution_id", execution_id))
        agent_id = getattr(context, "agent_id", None)
        if agent_id in self.agent_ids:
            candidates.append(("agent_id", agent_id))
        with self._lock:
            for candidate in candidates:
                count = self._consumed.get(candidate, 0)
                if count < self.max_requests_per_selector:
                    self._consumed[candidate] = count + 1
                    return self.hold_ms, f"{candidate[0]}:{candidate[1]}"
        return None
