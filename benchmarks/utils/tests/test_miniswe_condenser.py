"""Tests for the mini-swe-agent replay-style request condenser."""

from __future__ import annotations

import json
from typing import Any

import pytest

from benchmarks.utils.miniswe.cli import (
    add_mini_common_args,
    parse_mini_condenser_config,
)
from benchmarks.utils.miniswe.condenser import (
    CHECKPOINT_PREAMBLE,
    SUMMARY_CLOSE_TAG,
    SUMMARY_OPEN_TAG,
    CondensingMiniModel,
    MiniReplayCondenser,
    MiniReplayCondenserConfig,
    SummaryResult,
    resolve_replay_config,
)
from benchmarks.utils.miniswe.history import build_history_dump


def _conversation(bulk: int = 600, turns: int = 6) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix the failing test in repo.py"},
    ]
    for index in range(turns):
        messages.append(
            {
                "role": "assistant",
                "content": f"step {index} " + "x" * bulk,
                "tool_calls": [
                    {
                        "id": f"call_{index}",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": f"echo {index}"}),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "type": "function_call_output",
                "call_id": f"call_{index}",
                "output": f"output {index} " + "y" * bulk,
            }
        )
    return messages


def _config(**overrides) -> MiniReplayCondenserConfig:
    values = {
        "max_tokens": 300,
        "retain_ratio": None,
        "retain_tokens": 40,
        "keep_first": 2,
        "compaction_retries": 1,
        "context_window_tokens": None,
    }
    values.update(overrides)
    return MiniReplayCondenserConfig(**values)


def _summarizer(text: str = "- earlier work: fixed the test") -> tuple[list, list[str]]:
    calls: list[list[dict]] = []
    prompts: list[str] = []

    def summarize(messages: list[dict], prompt: str) -> SummaryResult:
        calls.append(messages)
        prompts.append(prompt)
        return SummaryResult(text=text, response_id="resp-1")

    return calls, prompts  # type: ignore[return-value]


def test_replay_condenser_compacts_and_frames_checkpoint() -> None:
    messages = _conversation()
    calls: list[list[dict]] = []
    prompts: list[str] = []

    def summarize(msgs: list[dict], prompt: str) -> SummaryResult:
        calls.append(msgs)
        prompts.append(prompt)
        return SummaryResult(text="summary")

    condenser = MiniReplayCondenser(_config(), summarize)
    view = condenser.prepare(messages)

    assert len(calls) == 1
    assert len(view) < len(messages)
    # Pinned front and framed checkpoint.
    assert view[:2] == messages[:2]
    checkpoint = view[2]
    assert checkpoint["role"] == "user"
    assert CHECKPOINT_PREAMBLE in checkpoint["content"]
    assert SUMMARY_OPEN_TAG in checkpoint["content"]
    assert SUMMARY_CLOSE_TAG in checkpoint["content"]
    # The summarizer replayed real messages (tool call arguments + output).
    replay = calls[0]
    assert any(message.get("tool_calls") for message in replay)
    assert any(message.get("type") == "function_call_output" for message in replay)
    assert "compaction engine" in prompts[0].lower()
    # The stored transcript is not mutated.
    assert messages != view
    assert condenser.report["compactions"]
    assert condenser.report["compactions"][0]["forgotten_messages"] > 0

    entries = condenser.trajectory_entries(messages)
    assert [entry["type"] for entry in entries] == [
        "trajectory",
        "compaction",
        "trajectory",
    ]
    # Each continuous trace is one trajectory; the segment before the
    # compaction is the full pre-compaction model view.
    assert entries[0]["messages"] == messages
    compaction = entries[1]
    assert compaction["trigger"] == "pressure"
    assert compaction["response"]["content"] == "summary"
    assert (
        compaction["request"][-1]["content"]
        .lower()
        .startswith("you are now acting as a compaction engine")
    )
    assert entries[-1]["messages"] == view


def test_replay_condenser_noop_below_threshold() -> None:
    messages = _conversation(bulk=1, turns=1)
    summaries: list[SummaryResult] = []
    condenser = MiniReplayCondenser(
        _config(max_tokens=1_000_000),
        lambda m, p: summaries.append(SummaryResult(text="x")) or summaries[-1],
    )
    view = condenser.prepare(messages)
    assert view == messages
    assert summaries == []
    assert condenser.report["compactions"] == []


def test_replay_condenser_keeps_tool_call_pairs_in_retained_tail() -> None:
    messages = _conversation()
    condenser = MiniReplayCondenser(
        _config(retain_tokens=1), lambda m, p: SummaryResult(text="summary")
    )
    view = condenser.prepare(messages)
    tail = view[3:]  # after pinned front + checkpoint
    assert tail, "expected a retained tail"
    assert not (
        tail[0].get("type") == "function_call_output" or tail[0].get("role") == "tool"
    ), f"retained tail starts with an orphan tool result: {tail[0]}"
    # If the tail contains a tool result, its assistant tool call is retained too.
    for index, message in enumerate(tail):
        if message.get("type") == "function_call_output":
            assert any(
                earlier.get("tool_calls")
                and any(
                    call.get("id") == message.get("call_id")
                    for call in earlier["tool_calls"]
                )
                for earlier in tail[:index]
            )


def test_replay_condenser_multiple_compactions_advance_cutoff() -> None:
    messages = _conversation(bulk=600, turns=4)
    condenser = MiniReplayCondenser(
        _config(max_tokens=250, retain_tokens=20),
        lambda m, p: SummaryResult(text="summary"),
    )
    condenser.prepare(messages)
    first_cutoff = condenser.cutoff
    messages = messages + [
        {"role": "assistant", "content": "z" * 1500},
        {"role": "user", "content": "continue"},
    ]
    second = condenser.prepare(messages)
    assert condenser.cutoff is not None and first_cutoff is not None
    assert condenser.cutoff > first_cutoff
    assert second[:2] == messages[:2]
    assert any(message.get("content") == condenser.summary for message in second)
    entries = condenser.trajectory_entries(messages)
    # Alternating continuous segments and compaction records; one segment per
    # inter-compaction trace, closing with the final model view.
    assert entries[0]["type"] == "trajectory"
    assert entries[-1]["type"] == "trajectory"
    assert len(entries) % 2 == 1
    assert all(entry["type"] == "trajectory" for entry in entries[0::2])
    assert all(entry["type"] == "compaction" for entry in entries[1::2])
    assert len(condenser.report["compactions"]) == (len(entries) - 1) // 2


def test_replay_condenser_rejects_non_shrinking_summary() -> None:
    messages = _conversation()
    view_text = "z" * 100_000
    condenser = MiniReplayCondenser(
        _config(compaction_retries=0), lambda m, p: SummaryResult(text=view_text)
    )
    view = condenser.prepare(messages)
    # A summary bigger than the forgotten span is rejected; the request view
    # falls back to the full transcript instead of growing.
    assert view == messages
    assert condenser.report["compactions"] == []


def test_condensing_model_delegates_query_and_keeps_transcript() -> None:
    messages = _conversation()
    seen: list[list[dict]] = []

    class FakeModel:
        def query(self, request, **kwargs):  # noqa: ANN001, ANN003
            seen.append(request)
            return "response"

    condenser = MiniReplayCondenser(
        _config(max_tokens=300), lambda m, p: SummaryResult(text="summary")
    )
    model = CondensingMiniModel(FakeModel(), condenser)
    assert model.query(messages) == "response"
    assert seen and len(seen[0]) < len(messages)
    assert model.model_view == seen[0]


def test_replay_config_requires_pressure_source() -> None:
    with pytest.raises(ValueError, match="context window"):
        resolve_replay_config({"threshold_ratio": 0.8}, context_window_tokens=None)
    config = resolve_replay_config(
        {"threshold_ratio": 0.5}, context_window_tokens=128_000
    )
    assert config.pressure_tokens() == 64_000


def test_condenser_config_validates_retain_budget() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        MiniReplayCondenserConfig(retain_tokens=10)


def test_mini_condenser_cli_flags() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_mini_common_args(parser)
    args = parser.parse_args(
        [
            "--mini-condenser",
            "replay",
            "--mini-condenser-config",
            '{"max_tokens": 1000}',
        ]
    )
    assert args.mini_condenser == "replay"
    assert args.mini_condenser_config == {"max_tokens": 1000}
    assert parse_mini_condenser_config('{"retain_tokens": 20}') == {"retain_tokens": 20}
    with pytest.raises(ValueError, match="JSON object"):
        parse_mini_condenser_config("[]")


def test_history_uses_model_view_for_trajectories() -> None:
    raw = _conversation(bulk=1, turns=1)
    condensed = raw[:2] + [{"role": "user", "content": "checkpoint"}]
    dump = build_history_dump(
        instance_id="i",
        model="m",
        temperature=None,
        top_p=None,
        messages=raw,
        model_view_messages=condensed,
        tools=[],
        git_patch="",
    )
    assert len(dump["messages"]) == 4  # tool outputs are normalized to role=tool
    trajectory = dump["trajectories"][0]["messages"]
    assert len(trajectory) == 3


def test_history_exports_all_trajectory_segments() -> None:
    messages = _conversation(bulk=600, turns=4)
    condenser = MiniReplayCondenser(
        _config(max_tokens=250, retain_tokens=20),
        lambda m, p: SummaryResult(text="summary"),
    )
    condenser.prepare(messages)
    entries = condenser.trajectory_entries(messages)
    dump = build_history_dump(
        instance_id="i",
        model="m",
        temperature=None,
        top_p=None,
        messages=messages,
        trajectories=entries,
        tools=[],
        git_patch="",
    )
    kinds = [entry["type"] for entry in dump["trajectories"]]
    assert kinds == ["trajectory", "compaction", "trajectory"]
    # Raw transcript keeps everything (plus the OH-style context marker at the
    # compaction position), while each segment is a continuous model view
    # ending at its compaction boundary / the final request.
    assert len(dump["messages"]) == len(messages) + 1
    assert any(message["role"] == "context" for message in dump["messages"])
    assert any(
        message.get("loss_mask") == 1 and message["role"] == "assistant"
        for message in dump["messages"]
    )
    assert all(
        isinstance(entry["messages"], list)
        for entry in dump["trajectories"]
        if entry["type"] == "trajectory"
    )
    result = dump["trajectories"][1]["result"]
    assert result["forgotten_messages"] > 0
    assert result["id"] and result["timestamp"] and result["source"]
    assert result["forgotten_event_ids"]


def test_summarizer_failure_falls_back_to_full_view() -> None:
    messages = _conversation()

    def failing_summarize(messages, prompt):  # noqa: ANN001, ANN202
        raise RuntimeError("provider exploded")

    condenser = MiniReplayCondenser(_config(), failing_summarize)
    view = condenser.prepare(messages)
    # A failed summarizer must not fail the rollout: the request falls back to
    # the uncondensed transcript and no compaction is recorded.
    assert view == messages
    assert condenser.report["compactions"] == []
