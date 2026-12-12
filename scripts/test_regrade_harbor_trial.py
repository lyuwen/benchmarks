"""Regression tests for selecting the attempt a replay regrade targets."""

from __future__ import annotations

import json
from pathlib import Path

import regrade_harbor_trial as regrade


def _record(instance_id: str, attempt: int, reward: float) -> dict:
    return {
        "instance_id": instance_id,
        "attempt": attempt,
        "test_result": {
            "verifier": {
                "status": "scored",
                "reward": reward,
                "rewards": {"reward": reward},
            },
            "agent": {"status": "completed"},
            "trial": {"trial_dir": f"trials/{instance_id}/attempt-{attempt}/exec"},
            "task": {"relative_path": instance_id},
        },
        "error": None,
    }


def _write_attempt(run_dir: Path, attempt: int, records: list[dict]) -> None:
    (run_dir / f"output.critic_attempt_{attempt}.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def test_select_record_matches_harbor_eval_best_attempt(tmp_path: Path) -> None:
    _write_attempt(tmp_path, 1, [_record("task-a", 1, 0.0)])
    _write_attempt(tmp_path, 2, [_record("task-a", 2, 1.0)])

    record = regrade.select_record(tmp_path, None, "reward")

    # harbor-eval reports attempt 2; the replay must grade that same trial.
    assert record["_attempt"] == 2
    assert record["test_result"]["trial"]["trial_dir"].endswith("attempt-2/exec")


def test_select_record_honors_explicit_instance(tmp_path: Path) -> None:
    _write_attempt(tmp_path, 1, [_record("task-a", 1, 1.0), _record("task-b", 1, 0.0)])
    _write_attempt(tmp_path, 2, [_record("task-b", 2, 1.0)])

    record = regrade.select_record(tmp_path, "task-b", "reward")
    assert record["instance_id"] == "task-b"
    assert record["_attempt"] == 2
