"""Tests for pairing audit/solve Harbor histories and flattening both passes."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, relative: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


collect = _load(
    "collect_harbor_audit_solve_histories_under_test",
    "scripts/collect_harbor_audit_solve_histories.py",
)
extract = _load(
    "extract_trajectories_jsonl_under_test",
    "scripts/extract_trajectories_jsonl.py",
)

AUDIT_TOOLS = ["terminal", "file_editor"]
SOLVE_TOOLS = ["str_replace_editor", "execute_bash"]


def _history(
    instance_id: str,
    *,
    stage: str,
    marker: str = "v1",
    tools: list[str] | None = None,
    reward: float | None = None,
) -> dict[str, Any]:
    tools = tools or (AUDIT_TOOLS if stage == "audit" else SOLVE_TOOLS)
    messages = [
        {"role": "system", "content": "system", "loss_mask": 0},
        {
            "role": "user",
            "content": f"{stage} task {instance_id}",
            "loss_mask": 0,
        },
        {
            "role": "assistant",
            "content": f"{stage} answer {marker}",
            "loss_mask": 1,
            "tool_calls": [
                {
                    "id": f"{stage}-call",
                    "type": "function",
                    "function": {"name": tools[0], "arguments": "{}"},
                }
            ],
        },
    ]
    history: dict[str, Any] = {
        "instance_id": instance_id,
        "messages": copy.deepcopy(messages),
        "tools": [{"type": "function", "function": {"name": name}} for name in tools],
        "trajectories": [{"type": "trajectory", "messages": copy.deepcopy(messages)}],
    }
    if reward is not None:
        history["test_result"] = {
            "verifier": {
                "status": "scored",
                "reward": reward,
                "rewards": {"reward": reward},
            }
        }
    return history


def _write(
    root: Path,
    index: str,
    stage: str,
    instance_id: str,
    history: dict[str, Any],
    *,
    execution: str = "20260101T000000-aaaaaaaa",
) -> Path:
    path = (
        root
        / index
        / stage
        / instance_id
        / "openai"
        / "cfg"
        / "trials"
        / instance_id
        / "attempt-1"
        / execution
        / "history.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    if stage == "solve":
        reward = None
        test_result = history.get("test_result")
        if isinstance(test_result, dict):
            verifier = test_result.get("verifier")
            if isinstance(verifier, dict):
                reward = verifier.get("reward")
        if isinstance(reward, (int, float)) and not isinstance(reward, bool):
            verifier_dir = path.parent / "verifier"
            verifier_dir.mkdir(parents=True, exist_ok=True)
            (verifier_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
            (verifier_dir / "meta.json").write_text(
                json.dumps({"reward": reward, "status": "scored"}),
                encoding="utf-8",
            )
    return path


def _pattern(root: Path, stage: str) -> str:
    return str(
        root
        / "[00000-00009]"
        / stage
        / "**"
        / "trials"
        / "*"
        / "attempt-*"
        / "*"
        / "history.json"
    )


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_expand_index_ranges_preserves_zero_padding() -> None:
    assert collect.expand_index_ranges("[00000-00002]/x") == [
        "00000/x",
        "00001/x",
        "00002/x",
    ]


def test_expand_stage_patterns() -> None:
    audit, solve = collect.expand_stage_patterns(
        ["logs/[00000-00009]/{stage}/**/history.json"]
    )
    assert audit == ["logs/[00000-00009]/audit/**/history.json"]
    assert solve == ["logs/[00000-00009]/solve/**/history.json"]


def test_collect_pairs_and_filters_by_solve_reward(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write(root, "00000", "audit", "passed", _history("passed", stage="audit"))
    _write(
        root,
        "00000",
        "solve",
        "passed",
        _history("passed", stage="solve", reward=1.0),
    )
    _write(root, "00001", "audit", "failed", _history("failed", stage="audit"))
    _write(
        root,
        "00001",
        "solve",
        "failed",
        _history("failed", stage="solve", reward=0.0),
    )
    _write(root, "00002", "audit", "audit-only", _history("audit-only", stage="audit"))
    _write(
        root,
        "00003",
        "solve",
        "solve-only",
        _history("solve-only", stage="solve", reward=0.5),
    )

    all_output = tmp_path / "all.jsonl"
    failed_output = tmp_path / "failed.jsonl"
    passed_output = tmp_path / "passed.jsonl"
    stats = collect.collect_histories(
        [_pattern(root, "audit")],
        [_pattern(root, "solve")],
        output=all_output,
        failed_output=failed_output,
        passed_output=passed_output,
    )

    assert stats == collect.CollectStats(
        expanded_audit_patterns=10,
        expanded_solve_patterns=10,
        matched_audit_paths=3,
        matched_solve_paths=3,
        audit_histories=3,
        solve_histories=3,
        audit_duplicates_dropped=0,
        solve_duplicates_dropped=0,
        instances=4,
        paired_instances=2,
        audit_only_instances=1,
        solve_only_instances=1,
        audit_written=3,
        solve_written=3,
        failed_written=4,
        passed_written=2,
        passed_instances=1,
        skipped=0,
    )

    all_records = _records(all_output)
    assert [(r["instance_id"], r["stage"]) for r in all_records] == [
        ("audit-only", "audit"),
        ("failed", "audit"),
        ("failed", "solve"),
        ("passed", "audit"),
        ("passed", "solve"),
        ("solve-only", "solve"),
    ]
    by_key = {(r["instance_id"], r["stage"]): r for r in all_records}
    assert by_key[("passed", "audit")]["solve_reward"] == 1.0
    assert by_key[("passed", "audit")]["solve_passed"] is True
    assert by_key[("failed", "solve")]["solve_reward"] == 0.0
    assert by_key[("failed", "solve")]["solve_passed"] is False
    assert by_key[("audit-only", "audit")]["solve_reward"] is None
    assert by_key[("audit-only", "audit")]["solve_passed"] is False
    assert by_key[("audit-only", "audit")]["solve_history_path"] is None
    assert by_key[("solve-only", "solve")]["audit_history_path"] is None
    assert by_key[("passed", "audit")]["solve_history_path"].endswith("history.json")
    assert by_key[("passed", "audit")]["tools"][0]["function"]["name"] == "terminal"
    assert by_key[("passed", "solve")]["tools"][0]["function"]["name"] == (
        "str_replace_editor"
    )

    failed_records = _records(failed_output)
    assert [(r["instance_id"], r["stage"]) for r in failed_records] == [
        ("audit-only", "audit"),
        ("failed", "audit"),
        ("failed", "solve"),
        ("solve-only", "solve"),
    ]
    passed_records = _records(passed_output)
    assert [(r["instance_id"], r["stage"]) for r in passed_records] == [
        ("passed", "audit"),
        ("passed", "solve"),
    ]


def test_collect_selects_latest_history_per_stage(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    old = _write(
        root,
        "00000",
        "audit",
        "task-a",
        _history("task-a", stage="audit", marker="old"),
        execution="20260101T000000-old",
    )
    new = _write(
        root,
        "00000",
        "audit",
        "task-a",
        _history("task-a", stage="audit", marker="new"),
        execution="20260102T000000-new",
    )
    os.utime(old, ns=(1_000_000_000, 1_000_000_000))
    os.utime(new, ns=(2_000_000_000, 2_000_000_000))
    _write(
        root,
        "00000",
        "solve",
        "task-a",
        _history("task-a", stage="solve", reward=0.0),
    )

    all_output = tmp_path / "all.jsonl"
    stats = collect.collect_histories(
        [_pattern(root, "audit")],
        [_pattern(root, "solve")],
        output=all_output,
        failed_output=tmp_path / "failed.jsonl",
        passed_output=tmp_path / "passed.jsonl",
    )

    assert stats.audit_duplicates_dropped == 1
    audit_records = [
        record for record in _records(all_output) if record["stage"] == "audit"
    ]
    assert len(audit_records) == 1
    assert "audit answer new" in json.dumps(audit_records[0]["messages"])


def test_flatten_keeps_passes_separate_and_unique(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write(
        root,
        "00000",
        "audit",
        "inst",
        _history("inst", stage="audit", tools=AUDIT_TOOLS),
    )
    _write(
        root,
        "00000",
        "solve",
        "inst",
        _history("inst", stage="solve", tools=SOLVE_TOOLS, reward=0.0),
    )
    all_output = tmp_path / "all.jsonl"
    collect.collect_histories(
        [_pattern(root, "audit")],
        [_pattern(root, "solve")],
        output=all_output,
        failed_output=tmp_path / "failed.jsonl",
        passed_output=tmp_path / "passed.jsonl",
    )

    rows = [
        row
        for history in _records(all_output)
        for row in extract.extract_trajectory_rows(history)
    ]
    assert len(rows) == 2
    rows_by_id = {row["trajectory_id"]: row for row in rows}
    assert set(rows_by_id) == {
        "inst-audit-trajectory-0",
        "inst-solve-trajectory-0",
    }
    audit_row = rows_by_id["inst-audit-trajectory-0"]
    solve_row = rows_by_id["inst-solve-trajectory-0"]
    assert audit_row["tools"][0]["function"]["name"] == "terminal"
    assert solve_row["tools"][0]["function"]["name"] == "str_replace_editor"
    audit_metadata = json.loads(audit_row["metadata"])
    solve_metadata = json.loads(solve_row["metadata"])
    assert audit_metadata["stage"] == "audit"
    assert solve_metadata["stage"] == "solve"
    assert audit_metadata["solve_passed"] is False
    assert solve_metadata["solve_passed"] is False
    assert "audit answer v1" in json.dumps(audit_row["messages"])
    assert "solve answer v1" in json.dumps(solve_row["messages"])


def test_collect_skips_malformed_history(tmp_path: Path, capsys) -> None:
    root = tmp_path / "runs"
    _write(root, "00000", "audit", "valid", _history("valid", stage="audit"))
    broken = (
        root
        / "00001"
        / "audit"
        / "broken"
        / "openai"
        / "cfg"
        / "trials"
        / "broken"
        / "attempt-1"
        / "exec"
        / "history.json"
    )
    broken.parent.mkdir(parents=True)
    broken.write_text("{not json", encoding="utf-8")
    _write(
        root,
        "00000",
        "solve",
        "valid",
        _history("valid", stage="solve", reward=1.0),
    )

    stats = collect.collect_histories(
        [_pattern(root, "audit")],
        [_pattern(root, "solve")],
        output=tmp_path / "all.jsonl",
        failed_output=tmp_path / "failed.jsonl",
        passed_output=tmp_path / "passed.jsonl",
    )

    assert stats.skipped == 1
    assert stats.audit_histories == 1
    assert "skipping unreadable audit history" in capsys.readouterr().err


def test_collect_falls_back_to_older_readable_history(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    old = _write(
        root,
        "00000",
        "audit",
        "inst",
        _history("inst", stage="audit", marker="old"),
        execution="20260101T000000-old",
    )
    broken = (
        root
        / "00000"
        / "audit"
        / "inst"
        / "openai"
        / "cfg"
        / "trials"
        / "inst"
        / "attempt-1"
        / "20260102T000000-new"
        / "history.json"
    )
    broken.parent.mkdir(parents=True)
    broken.write_text("{not json", encoding="utf-8")
    os.utime(old, ns=(1_000_000_000, 1_000_000_000))
    os.utime(broken, ns=(2_000_000_000, 2_000_000_000))
    _write(
        root,
        "00000",
        "solve",
        "inst",
        _history("inst", stage="solve", reward=0.0),
    )

    all_output = tmp_path / "all.jsonl"
    stats = collect.collect_histories(
        [_pattern(root, "audit")],
        [_pattern(root, "solve")],
        output=all_output,
        failed_output=tmp_path / "failed.jsonl",
        passed_output=tmp_path / "passed.jsonl",
    )

    assert stats.skipped == 1
    assert stats.audit_histories == 1
    audit_records = [
        record for record in _records(all_output) if record["stage"] == "audit"
    ]
    assert len(audit_records) == 1
    assert "audit answer old" in json.dumps(audit_records[0]["messages"])


def test_solve_reward_is_read_from_verifier_path(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write(root, "00000", "audit", "inst", _history("inst", stage="audit"))
    solve_path = _write(root, "00000", "solve", "inst", _history("inst", stage="solve"))
    verifier_dir = solve_path.parent / "verifier"
    verifier_dir.mkdir(parents=True)
    (verifier_dir / "meta.json").write_text(
        json.dumps({"reward": 1.0, "status": "scored"}),
        encoding="utf-8",
    )

    all_output = tmp_path / "all.jsonl"
    stats = collect.collect_histories(
        [_pattern(root, "audit")],
        [_pattern(root, "solve")],
        output=all_output,
        failed_output=tmp_path / "failed.jsonl",
        passed_output=tmp_path / "passed.jsonl",
    )

    assert stats.passed_instances == 1
    solve_record = next(
        record for record in _records(all_output) if record["stage"] == "solve"
    )
    assert solve_record["solve_reward"] == 1.0
    assert solve_record["solve_passed"] is True


def test_main_accepts_stage_pattern(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write(root, "00000", "audit", "inst", _history("inst", stage="audit"))
    _write(
        root,
        "00000",
        "solve",
        "inst",
        _history("inst", stage="solve", reward=0.0),
    )
    all_output = tmp_path / "all.jsonl"
    exit_code = collect.main(
        [
            "--pattern",
            _pattern(root, "{stage}"),
            "-o",
            str(all_output),
            "--failed-output",
            str(tmp_path / "failed.jsonl"),
            "--passed-output",
            str(tmp_path / "passed.jsonl"),
        ]
    )

    assert exit_code == 0
    assert [(r["instance_id"], r["stage"]) for r in _records(all_output)] == [
        ("inst", "audit"),
        ("inst", "solve"),
    ]


def test_main_rejects_same_output_files(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc_info:
        collect.main(
            [
                "--audit-pattern",
                str(tmp_path / "audit.jsonl"),
                "--solve-pattern",
                str(tmp_path / "solve.jsonl"),
                "--output",
                str(tmp_path / "same.jsonl"),
                "--failed-output",
                str(tmp_path / "same.jsonl"),
            ]
        )
    assert exc_info.value.code == 2
