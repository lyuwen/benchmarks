"""Context-budget management for mini-swe-agent rollouts.

mini-swe-agent resends the full transcript on every model call and has no
compaction of its own, so long rollouts or one huge command output can exceed
the backend's prompt-token limit (e.g. ``max_prompt_tokens``). This module adds
two guards without changing the recorded transcript:

- :func:`truncate_observation` caps a single command observation (head + tail
  kept, middle elided) before it is appended to the agent's messages.
- :class:`BudgetedMiniModel` trims the *request* messages when the estimated
  prompt size exceeds the configured budget. Roles, tool-call structure and the
  first instruction are preserved; only the text content of older messages is
  replaced with a short placeholder, and the most recent turns are kept intact.

The agent's own ``messages`` stay untouched, so the exported history still
contains the full trajectory.
"""

from __future__ import annotations

import os
from typing import Any

from openhands.sdk.context.tool_result_pruner import (
    PRUNE_MARKER,
    ToolResultPruneConfig,
    config_from_env,
)


DEFAULT_CONTEXT_BUDGET_TOKENS = 800_000
"""Fallback request budget; leaves headroom for tool schemas + completion."""

DEFAULT_MAX_OBSERVATION_CHARS = 20_000
"""Fallback per-command observation cap (about 5k tokens of tool output)."""

CONTEXT_LIMIT_ENV = "HARBOR_MINI_CONTEXT_LIMIT_TOKENS"
OBSERVATION_CHARS_ENV = "HARBOR_MINI_MAX_OUTPUT_CHARS"
TOOL_RESULT_PRUNING_ENV = "HARBOR_MINI_TOOL_RESULT_PRUNING"

TOOL_RESULT_PRUNING_NOTE = """
Tool outputs may be pruned for the model request: when a tool result is very
large, a middle span is replaced with `[... tool result middle pruned ...]`.
The stored transcript keeps the full output; treat pruned spans as omitted, not
as a failed command.
"""
"""System-prompt note recording that request-time tool-result pruning is active.

Mirrors OpenHands recording the pruning policy on the system prompt event so the
model knows oversized tool results can be elided.
"""

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSEY = frozenset({"0", "false", "no", "off"})

_PLACEHOLDER = "[... earlier output omitted to fit the model context window ...]"
_TRUNCATION_TEMPLATE = (
    "\n[... {omitted} chars truncated to fit the rollout context budget ...]\n"
)


def _env_int(name: str) -> int | None:
    raw = os.getenv(name)
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def resolve_context_budget(llm: Any = None, override: int | None = None) -> int:
    """Resolve the per-request prompt budget in tokens.

    Precedence: explicit override, environment variable, the LLM config's
    ``max_prompt_tokens`` (leaving headroom), then the default.
    """
    if override is not None and override > 0:
        return int(override)
    env_value = _env_int(CONTEXT_LIMIT_ENV)
    if env_value is not None:
        return env_value
    configured = getattr(llm, "max_prompt_tokens", None) if llm is not None else None
    if isinstance(configured, int) and configured > 0:
        # Leave room for the completion and tool schema overhead.
        return max(int(configured * 0.75), 1_000)
    return DEFAULT_CONTEXT_BUDGET_TOKENS


def resolve_max_output_chars(override: int | None = None) -> int:
    """Resolve the per-command observation cap; 0/None disables truncation."""
    if override is not None:
        return int(override)
    env_value = _env_int(OBSERVATION_CHARS_ENV)
    if env_value is not None:
        return env_value
    return DEFAULT_MAX_OBSERVATION_CHARS


def truncate_observation(text: str, max_chars: int) -> str:
    """Cap one observation, keeping the head and tail (where results appear)."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    half = max(max_chars // 2, 1)
    omitted = len(text) - 2 * half
    return f"{text[:half]}{_TRUNCATION_TEMPLATE.format(omitted=max(omitted, 0))}{text[-half:]}"


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _message_text(message: dict[str, Any]) -> str:
    """Text carried by a message (chat content or tool-output payload)."""
    if "content" in message:
        return _content_text(message.get("content"))
    if "output" in message:
        return _content_text(message.get("output"))
    return ""


def _with_text(message: dict[str, Any], text: str) -> dict[str, Any]:
    """Return a copy of ``message`` with its text payload replaced."""
    if "content" in message:
        return {**message, "content": text}
    if "output" in message:
        return {**message, "output": text}
    return message


def estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    """Cheap prompt-size estimate (chars/4 plus per-message overhead)."""
    chars = 0
    for message in messages:
        chars += len(_message_text(message))
        chars += len(str(message.get("tool_calls") or ""))
    return chars // 4 + len(messages) * 8


def trim_messages(
    messages: list[dict[str, Any]],
    budget_tokens: int,
    *,
    keep_recent: int = 8,
) -> list[dict[str, Any]]:
    """Return a request-sized view of ``messages`` without mutating the input.

    Keeps the first message (the task instruction) and the latest
    ``keep_recent`` messages intact; replaces the content of older messages with
    a placeholder until the estimated prompt size fits. This preserves roles and
    tool-call ids, which providers validate structurally.
    """
    if budget_tokens <= 0 or estimate_prompt_tokens(messages) <= budget_tokens:
        return list(messages)

    result = [dict(message) for message in messages]
    older_end = max(1, len(result) - keep_recent)
    for index in range(1, older_end):
        message = result[index]
        if _message_text(message):
            result[index] = _with_text(message, _PLACEHOLDER)
        if estimate_prompt_tokens(result) <= budget_tokens:
            return result

    # Still over budget: progressively cap the remaining message contents.
    cap = max(budget_tokens // max(len(result) - 1, 1) * 4, 256)
    for index in range(1, len(result) - 1):
        if estimate_prompt_tokens(result) <= budget_tokens:
            break
        message = result[index]
        text = _message_text(message)
        if len(text) > cap:
            result[index] = _with_text(message, truncate_observation(text, max(cap, 1)))
    return result


def tool_result_prune_config() -> ToolResultPruneConfig:
    """Resolved pruning budgets (shared ``OH_TOOL_RESULT_PRUNER_*`` envs)."""
    return config_from_env()


def resolve_tool_result_pruning(override: bool | None = None) -> bool:
    """Whether request-time tool-result pruning is active for a mini rollout.

    Precedence: explicit override, ``HARBOR_MINI_TOOL_RESULT_PRUNING``. The
    mini adapter enables pruning by default because mini has no compaction and
    a single huge observation can otherwise exceed the provider's prompt limit.
    """
    if override is not None:
        return bool(override)
    raw = os.getenv(TOOL_RESULT_PRUNING_ENV)
    if raw:
        value = raw.strip().lower()
        if value in _FALSEY:
            return False
        if value in _TRUTHY:
            return True
    return True


def is_tool_result_message(message: dict[str, Any]) -> bool:
    """Whether a mini message carries a tool execution result."""
    return (
        message.get("type") == "function_call_output" or message.get("role") == "tool"
    )


def prune_tool_result_text(text: str, config: ToolResultPruneConfig) -> str:
    """Deterministically replace an oversized tool-result middle with the marker.

    Same head/marker/tail shape as the SDK pruner, so the model sees one familiar
    marker across OpenHands and mini rollouts. Idempotent: the pruned text is at
    most ``threshold_chars`` long, so a second pass is a no-op.
    """
    if len(text) <= config.threshold_chars:
        return text
    head = text[: config.head_chars]
    tail = text[-config.tail_chars :] if config.tail_chars else ""
    return f"{head}{PRUNE_MARKER}{tail}"


def prune_tool_results(
    messages: list[dict[str, Any]],
    config: ToolResultPruneConfig,
) -> list[dict[str, Any]]:
    """Return a request view with oversized tool results pruned (input untouched).

    Only the request payload (`output` for ``function_call_output`` messages, or
    `content` for tool-role messages) is shortened. Every other field is copied
    verbatim, so mini's ``extra.raw_output`` (and the agent's stored transcript)
    keep the full command output for history export and debugging.
    """
    result: list[dict[str, Any]] = []
    for message in messages:
        if is_tool_result_message(message):
            text = _message_text(message)
            pruned = prune_tool_result_text(text, config)
            if pruned != text:
                message = _with_text(message, pruned)
        result.append(message)
    return result


class BudgetedMiniModel:
    """Proxy around mini's model that trims oversized requests.

    Attributes and methods other than :meth:`query` are delegated to the wrapped
    model, so mini's agent sees the normal model protocol.
    """

    def __init__(
        self,
        model: Any,
        budget_tokens: int | None = None,
        prune_config: ToolResultPruneConfig | None = None,
    ) -> None:
        self._model = model
        self._budget_tokens = int(budget_tokens) if budget_tokens else None
        self._prune_config = prune_config

    @property
    def budget_tokens(self) -> int | None:
        return self._budget_tokens

    @property
    def prune_config(self) -> ToolResultPruneConfig | None:
        return self._prune_config

    def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        request = messages
        if self._prune_config is not None:
            request = prune_tool_results(request, self._prune_config)
        if self._budget_tokens:
            request = trim_messages(request, self._budget_tokens)
        return self._model.query(request, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)
