"""Tests for mini-swe-agent context/output guards (no mini/LLM required)."""

from __future__ import annotations

from types import SimpleNamespace

from benchmarks.utils.miniswe.context import (
    DEFAULT_CONTEXT_BUDGET_TOKENS,
    DEFAULT_MAX_OBSERVATION_CHARS,
    BudgetedMiniModel,
    estimate_prompt_tokens,
    resolve_context_budget,
    resolve_max_output_chars,
    trim_messages,
    truncate_observation,
)


def test_truncate_observation_keeps_head_and_tail() -> None:
    text = "HEAD" + "x" * 10_000 + "TAIL"
    truncated = truncate_observation(text, 200)
    assert truncated.startswith("HEAD")
    assert truncated.endswith("TAIL")
    assert "truncated" in truncated
    assert len(truncated) < len(text)
    assert truncate_observation("short", 200) == "short"


def test_trim_messages_preserves_structure_and_latest_turns() -> None:
    messages: list[dict] = [{"role": "user", "content": "task instruction"}]
    for index in range(20):
        messages.append(
            {"role": "assistant", "content": f"step {index} " + "y" * 2_000}
        )
        messages.append(
            {"role": "tool", "content": "z" * 2_000, "tool_call_id": f"c{index}"}
        )

    original = [dict(message) for message in messages]
    estimated_before = estimate_prompt_tokens(messages)
    trimmed = trim_messages(messages, budget_tokens=estimated_before // 4)

    assert trimmed[0]["content"] == "task instruction"
    assert trimmed[-1] == messages[-1]  # latest turn intact
    assert trimmed[-2] == messages[-2]
    assert len(trimmed) == len(messages)
    assert {message["role"] for message in trimmed} == {
        message["role"] for message in messages
    }
    assert all(
        "tool_call_id" in message for message in trimmed if message["role"] == "tool"
    )
    assert estimate_prompt_tokens(trimmed) < estimated_before
    assert messages == original  # input not mutated


def test_trim_messages_noop_under_budget() -> None:
    messages = [{"role": "user", "content": "hi"}]
    assert trim_messages(messages, 10_000) == messages


class _FakeModel:
    def __init__(self) -> None:
        self.seen: list[list[dict]] = []
        self.config = SimpleNamespace(model_name="fake")

    def query(self, messages, **kwargs):  # noqa: ANN001, ANN201 - test fake
        self.seen.append(messages)
        return {"messages": messages, "extra": {}}

    def get_template_vars(self):  # noqa: ANN201 - test fake
        return {"model_name": "fake"}


def test_budgeted_model_trims_query_and_delegates_attributes() -> None:
    inner = _FakeModel()
    model = BudgetedMiniModel(inner, budget_tokens=50)
    messages = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "a" * 10_000},
        {"role": "tool", "content": "b" * 10_000, "tool_call_id": "c1"},
        {"role": "assistant", "content": "recent"},
        {"role": "tool", "content": "recent observation", "tool_call_id": "c2"},
    ]
    model.query(messages)
    sent = inner.seen[0]
    assert len(sent) == len(messages)
    assert sent[0]["content"] == "task"
    assert sent[-1] == messages[-1]
    assert len(str(sent[1]["content"])) < len(messages[1]["content"])
    assert model.config.model_name == "fake"
    assert model.get_template_vars() == {"model_name": "fake"}


def test_resolve_context_budget_precedence(monkeypatch) -> None:
    monkeypatch.delenv("HARBOR_MINI_CONTEXT_LIMIT_TOKENS", raising=False)
    assert resolve_context_budget(None, None) == DEFAULT_CONTEXT_BUDGET_TOKENS
    assert resolve_context_budget(None, 12_345) == 12_345
    llm = SimpleNamespace(max_prompt_tokens=1_000_000)
    assert resolve_context_budget(llm, None) == 750_000
    monkeypatch.setenv("HARBOR_MINI_CONTEXT_LIMIT_TOKENS", "4321")
    assert resolve_context_budget(None, None) == 4321


def test_resolve_max_output_chars(monkeypatch) -> None:
    monkeypatch.delenv("HARBOR_MINI_MAX_OUTPUT_CHARS", raising=False)
    assert resolve_max_output_chars(None) == DEFAULT_MAX_OBSERVATION_CHARS
    assert resolve_max_output_chars(0) == 0
    monkeypatch.setenv("HARBOR_MINI_MAX_OUTPUT_CHARS", "777")
    assert resolve_max_output_chars(None) == 777
