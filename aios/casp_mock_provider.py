"""Deterministic LiteLLM-boundary mock used by offline CASP experiments."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


class MockProviderFailure(RuntimeError):
    """Raised by the configured deterministic failure scenario."""


def _messages_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    return " ".join(
        str(item.get("content", ""))
        for item in messages
        if isinstance(item, dict)
    ).lower()


def _response_text(messages: Any) -> str:
    content = _messages_text(messages)
    if "19 × 23" in content or "19x23" in content or "19 * 23" in content:
        return "437"
    if "buenos días" in content or "buenos dias" in content:
        return "Good morning."
    return "Good morning is a morning greeting."


def mock_completion(
    *args: Any,
    scenario: str = "success",
    failure_message: str = "deterministic mock provider failure",
    **kwargs: Any,
):
    """Return a stable OpenAI-compatible completion or raise a stable error."""
    if scenario == "provider_error":
        raise MockProviderFailure(failure_message)
    if scenario != "success":
        raise ValueError(f"unknown mock provider scenario: {scenario}")

    messages = kwargs.get("messages", [])
    content = _response_text(messages)
    prompt_text = _messages_text(messages)
    prompt_tokens = max(1, len(prompt_text) // 4)
    completion_tokens = max(1, len(content) // 4)
    response = SimpleNamespace(
        model=kwargs.get("model", "casp-deterministic-v1"),
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
    response._casp_usage_source = "mock_provider"
    return response


def install_mock_provider(scenario: str = "success") -> None:
    """Replace LiteLLM's completion boundary for this process only."""
    import litellm

    def completion(*args: Any, **kwargs: Any):
        return mock_completion(*args, scenario=scenario, **kwargs)

    completion.__name__ = "casp_deterministic_mock_completion"
    completion._casp_mock_provider = True
    litellm.completion = completion
