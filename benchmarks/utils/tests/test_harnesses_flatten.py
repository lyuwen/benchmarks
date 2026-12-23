"""Tests for the harness-history flattening tool (no network, no Docker)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from benchmarks.utils.harnesses import flatten, history_io, streamline


TOOL = {
    "type": "function",
    "function": {
        "name": "Bash",
        "description": "run a command",
        "parameters": {"type": "object", "properties": {}},
    },
}

SYSTEM = {"role": "system", "content": "system prompt"}
USER = {"role": "user", "content": "fix the bug"}
ASSISTANT_1_VERBATIM = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "cd /testbed && ls"}',
            },
        }
    ],
}
ASSISTANT_1_REPLAYED = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "Bash", "arguments": '{"command": "ls"}'},
        }
    ],
}
TOOL_RESULT = {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
ASSISTANT_2 = {"role": "assistant", "content": "done"}


def make_turn(turn_index: int, message_index: int, trained: bool, tool_set: int = 0):
    return {
        "turn_index": turn_index,
        "message_index": message_index,
        "trained": trained,
        "tool_set": tool_set,
        "request_class": "main",
        "request": {"messages": [SYSTEM, USER]},
        "response": ASSISTANT_2,
    }


def make_history(*, excluded: bool = False, extra_tools: bool = False) -> dict:
    fragment_one = {
        "trajectory_id": "s:1",
        "trajectory_index": 0,
        "kind": "conversation",
        "parent_trajectory_id": None,
        "branch_message_index": None,
        "branch_turn_index": None,
        "first_turn_index": 1,
        "leaf_turn_index": 1,
        "contains_compaction": False,
        "exclude_from_training": False,
        "path_turn_indices": [1],
        "messages": [SYSTEM, USER, ASSISTANT_1_REPLAYED],
        "loss_mask": [0, 0, 1],
        "reasoning_content": [None, None, "thinking"],
        "tool_sets": [[TOOL]],
        "turns": [make_turn(1, 2, True)],
    }
    tool_sets = [
        [TOOL],
        [{"type": "function", "function": {"name": "Read", "parameters": {}}}],
    ]
    turns = [
        make_turn(1, 2, False),
        make_turn(2, 4, True, tool_set=1 if extra_tools else 0),
    ]
    fragment_two = {
        "trajectory_id": "s:2",
        "trajectory_index": 1,
        "kind": "conversation",
        "parent_trajectory_id": "s:1",
        "branch_message_index": 3,
        "branch_turn_index": 1,
        "first_turn_index": 1,
        "leaf_turn_index": 2,
        "contains_compaction": False,
        "exclude_from_training": excluded,
        "path_turn_indices": [1, 2],
        "messages": [SYSTEM, USER, ASSISTANT_1_REPLAYED, TOOL_RESULT, ASSISTANT_2],
        "loss_mask": [0, 0, 0, 0, 1],
        "reasoning_content": [None, None, None, None, None],
        "tool_sets": tool_sets,
        "turns": turns,
    }
    return {
        "instance_id": "owner__repo-1",
        "attempt": 1,
        "harness": "claude-code",
        "harness_version": "2.1.331",
        "model": "openai/test-model",
        "upstream_model": "test-model",
        "harness_model": "test-model",
        "instruction": "fix the bug",
        "test_result": {"git_patch": "diff --git a/x b/x\n"},
        "evaluation": True,
        "store": {"instance_id": "owner__repo-1"},
        "rollout_export": "rollout/owner__repo-1.attempt1.json",
        "stats": {"requests": 2},
        "tools": tool_sets,
        "trajectories": [fragment_one, fragment_two],
        "request_log": [make_turn(1, 2, True), make_turn(2, 4, True)],
    }


def make_retry_history() -> dict:
    history = make_history()
    dead_reply = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_dead",
                "type": "function",
                "function": {"name": "Bash", "arguments": '{"command": "bad"}'},
            }
        ],
    }
    dead_only_reply = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_dead_2",
                "type": "function",
                "function": {"name": "Bash", "arguments": '{"command": "worse"}'},
            }
        ],
    }
    accepted_reply = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "Bash", "arguments": '{"command": "pytest"}'},
            }
        ],
    }
    tool_result_2 = {"role": "tool", "tool_call_id": "call_2", "content": "ok"}
    dead_leaf = {
        "trajectory_id": "s:dead",
        "trajectory_index": 1,
        "kind": "conversation",
        "parent_trajectory_id": "s:1",
        "branch_message_index": 4,
        "branch_turn_index": 1,
        "first_turn_index": 1,
        "leaf_turn_index": 2,
        "contains_compaction": False,
        "exclude_from_training": False,
        "path_turn_indices": [1, 2],
        "messages": [
            SYSTEM,
            USER,
            ASSISTANT_1_REPLAYED,
            TOOL_RESULT,
            dead_reply,
        ],
        "loss_mask": [0, 0, 1, 0, 1],
        "reasoning_content": [None, None, None, None, None],
        "tool_sets": [[TOOL]],
        "turns": [
            make_turn(1, 2, True),
            make_turn(2, 4, True),
        ],
    }
    dead_only_leaf = {
        **dead_leaf,
        "trajectory_id": "s:dead-only",
        "trajectory_index": 2,
        "leaf_turn_index": 3,
        "path_turn_indices": [3],
        "messages": [
            SYSTEM,
            USER,
            ASSISTANT_1_REPLAYED,
            TOOL_RESULT,
            dead_only_reply,
        ],
        "loss_mask": [0, 0, 0, 0, 1],
        "turns": [make_turn(3, 4, True)],
    }
    accepted = {
        "trajectory_id": "s:accepted",
        "trajectory_index": 3,
        "kind": "conversation",
        "parent_trajectory_id": "s:1",
        "branch_message_index": 4,
        "branch_turn_index": 1,
        "first_turn_index": 1,
        "leaf_turn_index": 4,
        "contains_compaction": False,
        "exclude_from_training": False,
        "path_turn_indices": [2, 4],
        "messages": [
            SYSTEM,
            USER,
            ASSISTANT_1_REPLAYED,
            TOOL_RESULT,
            accepted_reply,
            tool_result_2,
            ASSISTANT_2,
        ],
        "loss_mask": [0, 0, 0, 0, 1, 0, 1],
        "reasoning_content": [None] * 7,
        "tool_sets": [[TOOL]],
        "turns": [
            make_turn(2, 4, True),
            make_turn(4, 6, True),
        ],
    }
    history["trajectories"] = [dead_leaf, dead_only_leaf, accepted]
    return history


def test_iter_json_documents_handles_jsonl_and_pretty_cat(tmp_path: Path) -> None:
    jsonl = tmp_path / "rows.jsonl"
    jsonl.write_text(json.dumps({"a": 1}) + "\n" + json.dumps({"a": 2}) + "\n")
    assert [doc["a"] for doc in flatten.iter_json_documents(jsonl)] == [1, 2]

    pretty = tmp_path / "concat.json"
    pretty.write_text(
        json.dumps({"a": 1}, indent=2) + "\n" + json.dumps({"a": 2}, indent=2) + "\n"
    )
    assert [doc["a"] for doc in flatten.iter_json_documents(pretty)] == [1, 2]


def test_iter_json_documents_rejects_truncated(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text('{"a": 1}{"b": ')
    with pytest.raises(ValueError, match="invalid JSON"):
        list(flatten.iter_json_documents(path))


def with_loss_mask(messages: list[dict], loss_mask: list[int]) -> list[dict]:
    """Expected messages with the per-message assistant loss_mask folded in."""
    return [
        {**message, "loss_mask": int(bool(value))}
        if message.get("role") == "assistant"
        else message
        for message, value in zip(messages, loss_mask)
    ]


def test_flatten_trajectories_mode_has_messages_and_tools() -> None:
    records = list(flatten.iter_records(iter([make_history()])))
    assert len(records) == 2
    first = records[0]
    assert first["source"] == "trajectory"
    assert first["messages"][:2] == [SYSTEM, USER]
    assert first["messages"][2] == {
        **ASSISTANT_1_REPLAYED,
        "reasoning_content": "thinking",
        "loss_mask": 1,
    }
    assert first["tools"] == [TOOL]
    assert first["loss_mask"] == [0, 0, 1]
    assert first["reasoning_content"] == [None, None, "thinking"]
    assert first["trajectory_id"] == "s:1"
    assert first["test_result"]["git_patch"].startswith("diff --git")
    assert first["evaluation"] is True
    assert flatten.validate_record(first) == []


def test_flatten_drops_uncommitted_retry_tail() -> None:
    records = list(flatten.iter_records(iter([make_retry_history()])))
    assert [record["trajectory_id"] for record in records] == [
        "s:dead",
        "s:accepted",
    ]
    dead = records[0]
    assert len(dead["messages"]) == 4
    assert dead["messages"][-1] == TOOL_RESULT
    assert dead["loss_mask"] == [0, 0, 1, 0]
    assert dead["trained_turns"] == [1]
    assert dead["dropped_uncommitted_tail"] == {
        "message_index": 4,
        "role": "assistant",
    }
    assert flatten.validate_record(dead) == []
    assert records[1]["trajectory_id"] == "s:accepted"
    assert flatten.validate_record(records[1]) == []


def test_flatten_can_keep_dead_branches() -> None:
    records = list(
        flatten.iter_records(iter([make_retry_history()]), drop_dead_branches=False)
    )
    assert [record["trajectory_id"] for record in records] == [
        "s:dead",
        "s:dead-only",
        "s:accepted",
    ]
    assert len(records[0]["messages"]) == 5
    assert records[0]["loss_mask"] == [0, 0, 1, 0, 1]


def test_flatten_streamlined_lite_drops_dead_branch_tail() -> None:
    history = make_retry_history()
    full = streamline.streamline_history(history)
    lite = streamline.build_streamlined_lite(full)
    full_records = list(flatten.iter_records(iter([full])))
    lite_records = list(flatten.iter_records(iter([lite])))
    assert len(full_records) == len(lite_records) == 2
    for full_record, lite_record in zip(full_records, lite_records):
        assert lite_record["messages"] == full_record["messages"]
        assert lite_record["loss_mask"] == full_record["loss_mask"]
        assert lite_record.get("dropped_uncommitted_tail") == full_record.get(
            "dropped_uncommitted_tail"
        )


def test_excluded_trajectories_are_skipped_by_default() -> None:
    history = make_history(excluded=True)
    default = list(flatten.iter_records(iter([history])))
    assert [record["trajectory_id"] for record in default] == ["s:1"]
    included = list(flatten.iter_records(iter([history]), include_excluded=True))
    assert [record["trajectory_id"] for record in included] == ["s:1", "s:2"]


def test_projects_total_turn_set_into_single_stitched_record() -> None:
    records = list(flatten.iter_records(iter([make_history()]), mode="stitch"))
    assert len(records) == 1
    record = records[0]
    assert record["stitched"] is True
    assert record["fragmented"] is True
    assert record["num_fragments"] == 2
    assert record["messages"] == with_loss_mask(
        [SYSTEM, USER, ASSISTANT_1_REPLAYED, TOOL_RESULT, ASSISTANT_2],
        [0, 0, 1, 0, 1],
    )
    assert record["loss_mask"] == [0, 0, 1, 0, 1]
    assert record["tools"] == [TOOL]
    assert record["turn_indices"] == [1, 2]
    assert flatten.validate_record(record) == []


def test_train_excluded_recomputes_loss_mask() -> None:
    history = make_history(excluded=True)
    default = list(flatten.iter_records(iter([history])))
    assert [record["trajectory_id"] for record in default] == ["s:1"]

    included = list(flatten.iter_records(iter([history]), train_excluded=True))
    assert [record["trajectory_id"] for record in included] == ["s:1", "s:2"]
    masked = included[1]
    assert masked["exclude_from_training"] is True
    assert masked["loss_mask_recomputed"] is True
    # s:2 messages: system, user, assistant(tool call), tool, assistant
    assert masked["loss_mask"] == [0, 0, 1, 0, 1]
    assert flatten.validate_record(masked) == []


def test_stitch_verbatim_restores_original_tool_arguments() -> None:
    history = make_history()
    # The captured response (turn 1) kept the original cd-prefixed command.
    history["trajectories"][0]["turns"][0]["response"] = ASSISTANT_1_VERBATIM
    plain = flatten.stitch_row(history)
    assert plain is not None
    assert (
        "cd /testbed"
        not in plain["messages"][2]["tool_calls"][0]["function"]["arguments"]
    )
    verbatim = flatten.stitch_row(history, verbatim=True)
    assert verbatim is not None
    assert (
        verbatim["messages"][2]["tool_calls"][0]["function"]["arguments"]
        == '{"command": "cd /testbed && ls"}'
    )


def test_resolve_tools_uses_last_turn_tool_set() -> None:
    history = make_history(extra_tools=True)
    trajectory = history["trajectories"][1]
    tools = flatten.resolve_tools(trajectory, history)
    assert tools[0]["function"]["name"] == "Read"


def test_resolve_tools_falls_back_to_top_level_tools() -> None:
    history = make_history()
    trajectory = {
        "trajectory_id": "s:x",
        "messages": [SYSTEM],
        "turns": [],
        "tool_sets": None,
    }
    assert flatten.resolve_tools(trajectory, history) == [TOOL]
    # New-format history dumps already resolve the root tools field.
    assert flatten.resolve_tools({}, {"tools": [TOOL]}) == [TOOL]
    assert flatten.resolve_tools({"tool_sets": []}, {"tools": []}) == []


def test_resolve_tools_respects_explicitly_empty_tool_sets() -> None:
    history = make_history()
    tool_less = {
        "trajectory_id": "s:aux",
        "messages": [SYSTEM, USER, ASSISTANT_2],
        "tool_sets": [],
        "turns": [
            {
                "turn_index": 3,
                "message_index": 2,
                "trained": False,
                "tool_set": None,
            }
        ],
    }
    assert flatten.resolve_tools(tool_less, history) == []

    record = flatten.flatten_trajectory(history, tool_less)
    assert record["tools"] == []
    assert flatten.validate_record(record) == []


def test_stitch_ignores_excluded_trajectories() -> None:
    history = make_history()
    # Give the auxiliary (excluded) fragment the highest leaf turn index so a
    # naive "longest conversation" pick would choose it.
    auxiliary = {
        "trajectory_id": "s:aux",
        "trajectory_index": 2,
        "kind": "conversation",
        "exclude_from_training": True,
        "leaf_turn_index": 99,
        "messages": [SYSTEM, USER, ASSISTANT_2],
        "loss_mask": [0, 0, 0],
        "tool_sets": [],
        "turns": [{"turn_index": 99, "message_index": 2, "trained": False}],
    }
    history["trajectories"].append(auxiliary)
    record = flatten.stitch_row(history)
    assert record is not None
    main = [t for t in history["trajectories"] if not t.get("exclude_from_training")][
        -1
    ]
    assert record["messages"] == with_loss_mask(main["messages"], record["loss_mask"])
    assert record["tools"] == [TOOL]


def test_validate_record_reports_problems() -> None:
    record = {
        "instance_id": "i",
        "trajectory_id": "s:1",
        "messages": [
            SYSTEM,
            {"role": "tool", "tool_call_id": "missing", "content": "x"},
            {"role": "assistant", "tool_calls": [{"id": "c", "function": {}}]},
        ],
        "tools": "nope",
        "loss_mask": [0, 1],
    }
    problems = flatten.validate_record(record)
    assert any("tools is not a list" in problem for problem in problems)
    assert any("has no preceding call" in problem for problem in problems)
    assert any("loss_mask is not aligned" in problem for problem in problems)


def test_validate_accepts_fragment_with_trailing_tool_call() -> None:
    records = list(flatten.iter_records(iter([make_history()])))
    # s:1 ends in an assistant tool call whose result lives in the next fragment.
    assert flatten.validate_record(records[0]) == []


def test_main_writes_jsonl_and_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    history = make_history()
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(history) + "\n" + json.dumps(history) + "\n")
    output = tmp_path / "flat.jsonl"
    exit_code = flatten.main([str(source), "-o", str(output)])
    assert exit_code == 0
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 4
    # HuggingFace-friendly normalized schema.
    assert all(
        set(row) == {"instance_id", "messages", "tools", "metadata"} for row in rows
    )
    assert all(isinstance(row["metadata"], str) for row in rows)
    stderr = capsys.readouterr().err
    assert "histories=2" in stderr
    assert "emitted=4" in stderr
    assert "emitted_main=4" in stderr
    assert "emitted_classifier=0" in stderr
    assert "warnings=0" in stderr


def test_main_stitch_mode_and_strict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(make_history()) + "\n")
    output = tmp_path / "flat.jsonl"
    exit_code = flatten.main(
        [str(source), "-o", str(output), "--mode", "stitch", "--strict"]
    )
    assert exit_code == 0
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 1
    assert json.loads(rows[0]["metadata"])["stitched"] is True

    broken = make_history()
    broken["trajectories"] = []
    broken["tools"] = []
    source.write_text(json.dumps(broken) + "\n")
    assert flatten.main([str(source), "-o", str(output), "--strict"]) == 1


TOOL_B = {
    "type": "function",
    "function": {
        "name": "Read",
        "description": "read a file",
        "parameters": {"type": "object", "properties": {}},
    },
}


def make_multi_tool_history() -> dict:
    history = make_history()
    call_1 = {
        "id": "call_a",
        "type": "function",
        "function": {"name": "Bash", "arguments": '{"command": "ls"}'},
    }
    call_2 = {
        "id": "call_b",
        "type": "function",
        "function": {"name": "Bash", "arguments": '{"command": "pwd"}'},
    }
    messages = [
        SYSTEM,
        USER,
        {"role": "assistant", "content": "", "tool_calls": [call_1]},
        {"role": "tool", "tool_call_id": "call_a", "content": "a"},
        {"role": "assistant", "content": "", "tool_calls": [call_2]},
        {"role": "tool", "tool_call_id": "call_b", "content": "b"},
        ASSISTANT_2,
    ]
    trajectory = {
        "trajectory_id": "s:multi",
        "trajectory_index": 0,
        "kind": "conversation",
        "exclude_from_training": False,
        "leaf_turn_index": 3,
        "path_turn_indices": [1, 2, 3],
        "messages": messages,
        "loss_mask": [0, 0, 1, 0, 1, 0, 1],
        "reasoning_content": [None] * len(messages),
        "tool_sets": [[TOOL], [TOOL, TOOL_B]],
        "turns": [
            {
                "turn_index": 1,
                "message_index": 2,
                "trained": True,
                "tool_set": 0,
                "request_class": "main",
            },
            {
                "turn_index": 2,
                "message_index": 4,
                "trained": True,
                "tool_set": 0,
                "request_class": "main",
            },
            {
                "turn_index": 3,
                "message_index": 6,
                "trained": True,
                "tool_set": 1,
                "request_class": "main",
            },
        ],
    }
    history["trajectories"] = [trajectory]
    return history


def test_split_tool_sets_emits_segment_per_tool_phase() -> None:
    history = make_multi_tool_history()
    records = list(flatten.iter_records(iter([history]), split_tool_sets=True))
    assert len(records) == 2

    first, second = records
    assert first["source"] == "trajectory-split"
    assert first["tools"] == [TOOL]
    assert first["tool_set_index"] == 0
    assert first["split_index"] == 0
    assert first["split_count"] == 2
    assert first["turn_indices"] == [1, 2]
    assert first["trained_turns"] == [1, 2]
    # Context up to the last turn of the phase, only its turns are targets.
    assert first["messages"] == with_loss_mask(
        history["trajectories"][0]["messages"][:5], first["loss_mask"]
    )
    assert first["loss_mask"] == [0, 0, 1, 0, 1]

    assert second["tools"] == [TOOL, TOOL_B]
    assert second["tool_set_index"] == 1
    assert second["split_index"] == 1
    assert second["turn_indices"] == [3]
    assert second["messages"] == with_loss_mask(
        history["trajectories"][0]["messages"], second["loss_mask"]
    )
    assert second["loss_mask"] == [0, 0, 0, 0, 0, 0, 1]
    for record in records:
        assert flatten.validate_record(record) == []


def test_split_tool_sets_is_noop_for_single_phase() -> None:
    history = make_history()
    split = list(flatten.iter_records(iter([history]), split_tool_sets=True))
    plain = list(flatten.iter_records(iter([history])))
    assert [record["tools"] for record in split] == [
        record["tools"] for record in plain
    ]
    assert all(record.get("source") == "trajectory" for record in split)


def test_split_tool_sets_respects_excluded_and_train_excluded() -> None:
    history = make_history(excluded=True)
    masked = list(
        flatten.iter_records(
            iter([history]), split_tool_sets=True, include_excluded=True
        )
    )
    assert masked[1]["loss_mask"] == [0, 0, 0, 0, 0]

    recomputed = list(
        flatten.iter_records(iter([history]), split_tool_sets=True, train_excluded=True)
    )
    # Single-phase trajectory: all of its assistant messages become targets.
    assert recomputed[1]["loss_mask"] == [0, 0, 1, 0, 1]
    assert recomputed[1]["loss_mask_recomputed"] is True


def test_split_tool_sets_requires_trajectories_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(make_history()) + "\n")
    with pytest.raises(SystemExit):
        flatten.main([str(source), "--mode", "stitch", "--split-tool-sets"])


def test_main_split_tool_sets_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(make_multi_tool_history()) + "\n")
    output = tmp_path / "flat.jsonl"
    assert flatten.main([str(source), "-o", str(output), "--split-tool-sets"]) == 0
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2
    assert [len(row["tools"]) for row in rows] == [1, 2]
    assert [json.loads(row["metadata"])["split_index"] for row in rows] == [0, 1]
    assert "emitted_main=2" in capsys.readouterr().err


def make_aux_stop_history(
    *,
    content: str = "<block>no",
    stop: object = ["</block>"],
    finish_reason: str = "stop",
) -> dict:
    history = make_history()
    turn = {
        "turn_index": 3,
        "message_index": 2,
        "trained": False,
        "tool_set": None,
        "request_class": "auxiliary",
        "finish_reason": finish_reason,
        "request": {
            "model": "m",
            "max_tokens": 256,
            "messages": [],
            "stop": stop,
        },
    }
    trajectory = {
        "trajectory_id": "s:aux",
        "trajectory_index": 1,
        "kind": "conversation",
        "exclude_from_training": True,
        "leaf_turn_index": 3,
        "messages": [SYSTEM, USER, {"role": "assistant", "content": content}],
        "loss_mask": [0, 0, 0],
        "tool_sets": [],
        "turns": [turn],
    }
    history["trajectories"] = [trajectory]
    return history


def test_auxiliary_stop_sequence_is_reattached() -> None:
    history = make_aux_stop_history()
    records = list(flatten.iter_records(iter([history]), include_excluded=True))
    record = records[0]
    assert record["messages"][2]["content"] == "<block>no</block>"
    assert record["restored_stop_sequences"] == [
        {"message_index": 2, "turn_index": 3, "stop_sequence": "</block>"}
    ]
    assert flatten.validate_record(record) == []


def test_stop_sequence_restoration_is_conservative() -> None:
    # Already terminated: nothing to do.
    record = list(
        flatten.iter_records(
            iter([make_aux_stop_history(content="<block>no</block>")]),
            include_excluded=True,
        )
    )[0]
    assert record["messages"][2]["content"] == "<block>no</block>"
    assert "restored_stop_sequences" not in record

    # Truncated by max_tokens: the model never emitted the stop sequence.
    record = list(
        flatten.iter_records(
            iter([make_aux_stop_history(finish_reason="length")]),
            include_excluded=True,
        )
    )[0]
    assert record["messages"][2]["content"] == "<block>no"
    assert "restored_stop_sequences" not in record

    # Multiple stop sequences are ambiguous (the API does not say which one hit).
    record = list(
        flatten.iter_records(
            iter([make_aux_stop_history(stop=["</block>", "\n\n"])]),
            include_excluded=True,
        )
    )[0]
    assert record["messages"][2]["content"] == "<block>no"
    assert "restored_stop_sequences" not in record

    # A string stop is a valid single stop sequence.
    record = list(
        flatten.iter_records(
            iter([make_aux_stop_history(stop="</verdict>")]),
            include_excluded=True,
        )
    )[0]
    assert record["messages"][2]["content"] == "<block>no</verdict>"


def test_restore_stop_sequences_can_be_disabled() -> None:
    history = make_aux_stop_history()
    record = list(
        flatten.iter_records(
            iter([history]),
            include_excluded=True,
            restore_stop_sequences=False,
        )
    )[0]
    assert record["messages"][2]["content"] == "<block>no"
    assert "restored_stop_sequences" not in record


def test_stop_sequence_restoration_skips_tool_calls() -> None:
    history = make_aux_stop_history()
    history["trajectories"][0]["messages"][2] = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_x",
                "type": "function",
                "function": {"name": "Bash", "arguments": "{}"},
            }
        ],
    }
    record = list(flatten.iter_records(iter([history]), include_excluded=True))[0]
    assert record["messages"][2]["content"] == ""
    assert "restored_stop_sequences" not in record


def test_main_cli_no_restore_stop_sequences(tmp_path: Path) -> None:
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(make_aux_stop_history()) + "\n")
    output = tmp_path / "flat.jsonl"
    assert (
        flatten.main(
            [
                str(source),
                "-o",
                str(output),
                "--include-excluded",
                "--no-restore-stop-sequences",
            ]
        )
        == 0
    )
    classifier_output = tmp_path / "flat.classifier.jsonl"
    assert classifier_output.is_file()
    row = json.loads(classifier_output.read_text())
    assert row["classifier"] == "no"
    assert row["messages"][2]["content"] == "<block>no"


def make_compaction_trajectory() -> dict:
    return {
        "trajectory_id": "s:comp",
        "trajectory_index": 2,
        "kind": "compaction",
        "exclude_from_training": False,
        "leaf_turn_index": 9,
        "messages": [
            SYSTEM,
            USER,
            {"role": "assistant", "content": "Summary of the work."},
        ],
        "loss_mask": [0, 0, 1],
        "tool_sets": [],
        "turns": [{"turn_index": 9, "message_index": 2, "trained": True}],
    }


def make_classifier_trajectory() -> dict:
    history = make_aux_stop_history()
    trajectory = history["trajectories"][0]
    trajectory["exclude_from_training"] = True
    trajectory["loss_mask"] = [0, 0, 0]
    return trajectory


def test_flatten_splits_classifier_and_keeps_compactions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    history = make_history()
    history["trajectories"].append(make_compaction_trajectory())
    history["trajectories"].append(make_classifier_trajectory())
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(history) + "\n")
    output = tmp_path / "flat.jsonl"

    assert flatten.main([str(source), "-o", str(output)]) == 0
    main_rows = [json.loads(line) for line in output.read_text().splitlines()]
    classifier_path = tmp_path / "flat.classifier.jsonl"
    classifier_rows = [
        json.loads(line) for line in classifier_path.read_text().splitlines()
    ]

    # Main JSONL: the two main fragments + compaction, no classifier.
    assert len(main_rows) == 3
    assert all("classifier" not in row for row in main_rows)
    kinds = [json.loads(row["metadata"])["kind"] for row in main_rows]
    assert "compaction" in kinds

    # Classifier JSONL: exported even though the trajectory is capture-excluded.
    assert len(classifier_rows) == 1
    assert classifier_rows[0]["classifier"] == "no"
    assert classifier_rows[0]["messages"][-1]["content"] == "<block>no</block>"
    stderr = capsys.readouterr().err
    assert "emitted_main=3" in stderr
    assert "emitted_classifier=1" in stderr
    assert "classifier_output=" in stderr


def test_normalized_schema_is_huggingface_loadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = make_history()
    history["trajectories"].append(make_compaction_trajectory())
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(history) + "\n")
    output = tmp_path / "flat.jsonl"
    assert flatten.main([str(source), "-o", str(output)]) == 0

    row = json.loads(output.read_text().splitlines()[0])
    assert set(row) == {"instance_id", "messages", "tools", "metadata"}
    metadata = json.loads(row["metadata"])
    assert "trajectory_id" in metadata
    assert "test_result" in metadata

    tool = row["tools"][0]
    assert tool["type"] == "function"
    assert isinstance(tool["function"]["name"], str)
    assert isinstance(tool["function"]["description"], str)
    assert isinstance(tool["function"]["parameters"], str)
    assert isinstance(tool["function"]["required"], list)
    assert isinstance(tool["function"]["strict"], bool)
    json.loads(row["tools"][0]["function"]["parameters"])

    assistant = [
        message for message in row["messages"] if message["role"] == "assistant"
    ][0]
    assert isinstance(assistant["content"], str)
    if "tool_calls" in assistant:
        assert isinstance(assistant["tool_calls"][0]["function"]["arguments"], str)
    assert isinstance(assistant["loss_mask"], int)

    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf" / "datasets"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    datasets = pytest.importorskip("datasets")
    # Other tests may already have imported datasets with the default (possibly
    # read-only) cache; point the resolved config at the writable tmp dir.
    datasets.config.HF_DATASETS_CACHE = str(tmp_path / "hf" / "datasets")
    datasets.config.HF_MODULES_CACHE = str(tmp_path / "hf" / "modules")
    datasets.config.HF_HUB_CACHE = str(tmp_path / "hf" / "hub")
    from datasets import load_dataset

    dataset = cast(Any, load_dataset("json", data_files=str(output), split="train"))
    assert dataset.num_rows == 3
    assert "messages" in dataset.features
    assert "metadata" in dataset.features


def test_classifier_output_can_be_explicit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(make_aux_stop_history()) + "\n")
    output = tmp_path / "flat.jsonl"
    classifier = tmp_path / "labels.jsonl"
    assert (
        flatten.main(
            [
                str(source),
                "-o",
                str(output),
                "--classifier-output",
                str(classifier),
            ]
        )
        == 0
    )
    assert classifier.is_file()
    assert not (tmp_path / "flat.classifier.jsonl").exists()


def test_classifier_samples_need_a_file_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(make_aux_stop_history()) + "\n")
    assert flatten.main([str(source)]) == 1
    assert "classifier" in capsys.readouterr().err


def test_no_normalize_keeps_raw_records(tmp_path: Path) -> None:
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(make_history()) + "\n")
    output = tmp_path / "flat.jsonl"
    assert flatten.main([str(source), "-o", str(output), "--no-normalize-for-hf"]) == 0
    row = json.loads(output.read_text().splitlines()[0])
    assert "trajectory_id" in row
    assert "metadata" not in row


def test_flatten_progress_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "histories.jsonl"
    source.write_text(json.dumps(make_history()) + "\n")
    output = tmp_path / "flat.jsonl"
    assert (
        flatten.main(
            [
                str(source),
                "-o",
                str(output),
                "--progress",
                "--progress-interval",
                "0.01",
            ]
        )
        == 0
    )
    assert "[flatten]" in capsys.readouterr().err


def _write_corpus(tmp_path: Path, histories: list[dict]) -> Path:
    source = tmp_path / "histories.jsonl"
    source.write_text("".join(json.dumps(h) + "\n" for h in histories))
    return source


def make_corpus() -> list[dict]:
    histories = []
    for index in range(6):
        history = make_history()
        history["instance_id"] = f"i{index}"
        history["attempt"] = 1
        histories.append(history)
    histories.append(make_aux_stop_history())
    return histories


def test_workers_match_serial_output(tmp_path: Path) -> None:
    source = _write_corpus(tmp_path, make_corpus())
    serial = tmp_path / "serial.jsonl"
    assert flatten.main([str(source), "-o", str(serial)]) == 0

    parallel = tmp_path / "parallel.jsonl"
    assert (
        flatten.main(
            [
                str(source),
                "-o",
                str(parallel),
                "--workers",
                "3",
                "--merge-parts",
            ]
        )
        == 0
    )
    assert [json.loads(line) for line in serial.read_text().splitlines()] == [
        json.loads(line) for line in parallel.read_text().splitlines()
    ]
    classifier_serial = tmp_path / "serial.classifier.jsonl"
    classifier_parallel = tmp_path / "parallel.classifier.jsonl"
    assert [
        json.loads(line) for line in classifier_serial.read_text().splitlines()
    ] == [json.loads(line) for line in classifier_parallel.read_text().splitlines()]


def test_workers_write_parts_by_default(tmp_path: Path) -> None:
    source = _write_corpus(tmp_path, make_corpus())
    output = tmp_path / "flat.jsonl"
    assert flatten.main([str(source), "-o", str(output), "--workers", "2"]) == 0
    parts = sorted(tmp_path.glob("flat.part*.jsonl"))
    classifier_parts = sorted(tmp_path.glob("flat.classifier.part*.jsonl"))
    assert len(parts) == 2
    assert len(classifier_parts) == 1
    assert not output.exists()
    rows = [
        json.loads(line) for part in parts for line in part.read_text().splitlines()
    ]
    assert len(rows) == 12
    classifier_rows = [
        json.loads(line)
        for part in classifier_parts
        for line in part.read_text().splitlines()
    ]
    assert len(classifier_rows) == 1
    assert classifier_rows[0]["classifier"] == "no"


def test_workers_require_jsonl_input(tmp_path: Path) -> None:
    source = tmp_path / "pretty.json"
    source.write_text(json.dumps(make_history(), indent=2))
    with pytest.raises(SystemExit):
        flatten.main(
            [str(source), "-o", str(tmp_path / "flat.jsonl"), "--workers", "2"]
        )


def test_workers_require_file_output(tmp_path: Path) -> None:
    source = _write_corpus(tmp_path, [make_history()])
    with pytest.raises(SystemExit):
        flatten.main([str(source), "--workers", "2"])


def test_workers_tqdm_progress_bar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _write_corpus(tmp_path, make_corpus())
    output = tmp_path / "flat.jsonl"
    assert (
        flatten.main(
            [
                str(source),
                "-o",
                str(output),
                "--workers",
                "2",
                "--merge-parts",
                "--progress",
                "--total-rows",
                "7",
            ]
        )
        == 0
    )
    stderr = capsys.readouterr().err
    assert "flatten" in stderr
    assert "7/7" in stderr


def test_iter_json_documents_reads_gzip(tmp_path: Path) -> None:
    history = make_history()
    source = tmp_path / "histories.jsonl.gz"
    history_io.write_json_atomic(source, history)
    assert source.read_bytes()[:2] == b"\x1f\x8b"
    documents = list(flatten.iter_json_documents(source))
    assert documents == [history]


def test_flatten_streamlined_lite_matches_full_records() -> None:
    history = make_history()
    full = streamline.streamline_history(history)
    lite = streamline.build_streamlined_lite(full)

    full_records = list(flatten.iter_records(iter([full])))
    lite_records = list(flatten.iter_records(iter([lite])))
    assert len(lite_records) == len(full_records)
    for full_record, lite_record in zip(full_records, lite_records):
        assert lite_record["messages"] == full_record["messages"]
        assert lite_record["tools"] == full_record["tools"]
        assert lite_record["loss_mask"] == full_record["loss_mask"]
        assert flatten.validate_record(lite_record) == []


def test_flatten_recovers_arrays_from_folded_message_fields() -> None:
    history = make_history()
    trajectory = {
        "trajectory_id": "s:lite",
        "kind": "conversation",
        "exclude_from_training": False,
        "messages": [
            SYSTEM,
            USER,
            {
                "role": "assistant",
                "reasoning_content": "thought",
                "content": "done",
                "loss_mask": 1,
            },
        ],
        "tool_sets": [[TOOL]],
    }
    history["trajectories"] = [trajectory]
    record = flatten.flatten_trajectory(history, trajectory)
    assert record["loss_mask"] == [0, 0, 1]
    assert record["reasoning_content"] == [None, None, "thought"]
    assert record["messages"][2]["loss_mask"] == 1
    assert flatten.validate_record(record) == []
