"""Unit tests for ``harbor-infer-miniswe`` (no Docker/mini-agent required)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from benchmarks.harbor.run_infer_miniswe import (
    HarborMiniEvaluation,
    build_harbor_mini_parser,
)
from benchmarks.harbor.tests.conftest import write_task
from benchmarks.utils.models import EvalInstance, EvalMetadata
from openhands.sdk import LLM
from openhands.sdk.critic import PassCritic
from openhands.sdk.workspace import RemoteWorkspace


def _metadata(output_dir: Path) -> EvalMetadata:
    return EvalMetadata(
        llm=LLM(model="gpt-4o-mini", api_key="test-key", usage_id="harbor-mini-test"),
        dataset="unit-test",
        dataset_split="test",
        max_iterations=5,
        eval_output_dir=str(output_dir),
        critic=PassCritic(),
        max_attempts=1,
        max_retries=0,
        workspace_type="docker",
    )


def _mini_evaluation(tmp_path: Path, tasks_path: Path) -> HarborMiniEvaluation:
    return HarborMiniEvaluation(
        metadata=_metadata(tmp_path / "run"),
        num_workers=1,
        tasks_path=str(tasks_path),
        docker_image_prefix=None,
        agent_plugin_image="openhands/agent-plugin",
        verifier_enabled=True,
        primary_reward_key="reward",
        workspace_memory_limit="14g",
        agent_timeout_override=None,
        verifier_timeout_override=None,
        detach_docker_logs=False,
    )


def _rollout(status: str = "Submitted", *, submission: str = "diff --git a b"):
    return SimpleNamespace(
        status=status,
        submission=submission,
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "bash"}}],
        metrics=None,
        model=SimpleNamespace(model_dump=lambda: {"model_name": "m"}),
        n_calls=2,
        cost=0.0,
        duration_seconds=1.5,
        trace_path="traces/x.json",
        tool_result_pruning={"enabled": False},
    )


def _phase_inputs(tmp_path: Path):
    dataset = tmp_path / "dataset"
    write_task(dataset, "task-a")
    evaluator = _mini_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    task = evaluator._task_set.tasks[0]  # type: ignore[union-attr]
    instance = EvalInstance(id=task.id, data=task.to_instance_data())
    evaluator._trial_settings[instance.id] = {
        "workdir": "/app",
        "image": "task-image:tag",
    }
    workspace = SimpleNamespace(working_dir="/app")
    return evaluator, task, instance, workspace


def test_mini_preflight_allows_no_network_agent(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    write_task(
        dataset,
        "offline",
        task_toml=(
            'schema_version = "1.3"\n\n'
            '[agent]\nnetwork_mode = "no-network"\n\n'
            '[environment]\ndocker_image = "img"\n'
        ),
    )
    evaluator = _mini_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    evaluator._validate_task_capabilities()


def test_mini_agent_phase_maps_submitted(tmp_path: Path, monkeypatch) -> None:
    import benchmarks.harbor.run_infer_miniswe as module

    evaluator, task, instance, workspace = _phase_inputs(tmp_path)
    monkeypatch.setattr(module, "run_mini_rollout", lambda **kwargs: _rollout())

    phase = evaluator._run_agent_phase(
        task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
    )
    assert phase.status == "completed"
    assert phase.error is None
    assert phase.messages and phase.tools
    assert phase.history_extra["git_patch"] == "diff --git a b"
    assert phase.history_extra["miniswe"]["n_calls"] == 2


@pytest.mark.parametrize(
    ("status", "expected", "error_part"),
    [
        ("TimeExceeded", "timeout", "budget"),
        ("Unfinished", "error", "Unfinished"),
        ("RepeatedFormatError", "error", "RepeatedFormatError"),
    ],
)
def test_mini_agent_phase_status_mapping(
    tmp_path: Path, monkeypatch, status: str, expected: str, error_part: str
) -> None:
    import benchmarks.harbor.run_infer_miniswe as module

    evaluator, task, instance, workspace = _phase_inputs(tmp_path)
    monkeypatch.setattr(module, "run_mini_rollout", lambda **kwargs: _rollout(status))

    phase = evaluator._run_agent_phase(
        task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
    )
    assert phase.status == expected
    assert error_part in (phase.error or "")


def test_mini_parser_has_mini_args() -> None:
    parser = build_harbor_mini_parser()
    args = parser.parse_args(
        ["cfg.json", "--tasks-path", "/tmp/tasks", "--mini-cost-limit", "1.5"]
    )
    assert args.mini_cost_limit == 1.5
    assert args.tasks_path == "/tmp/tasks"
    assert args.workspace == "docker"


def test_mini_uses_baseline_aware_shared_finalization(tmp_path, monkeypatch):
    import benchmarks.harbor.run_infer as base

    dataset = tmp_path / "dataset"
    write_task(
        dataset,
        "based",
        task_toml=(
            'schema_version = "1.3"\n\n'
            "[metadata]\n"
            'base_commit_hash = "deadbeef"\n\n'
            "[environment]\n"
            'docker_image = "img"\n'
        ),
    )
    evaluator = _mini_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    task = evaluator._task_set.tasks[0]  # type: ignore[union-attr]
    instance = EvalInstance(id=task.id, data=task.to_instance_data())
    settings = {"workdir": "/app"}
    workspace = SimpleNamespace(
        working_dir="/app", execute_command=lambda *a, **k: None
    )

    monkeypatch.setattr(
        base, "record_baseline_untracked", lambda ws, wd: {"build/out.so"}
    )
    assert evaluator._capture_baseline_untracked(
        task, cast(RemoteWorkspace, workspace), settings
    ) == {"build/out.so"}

    seen: dict[str, object] = {}

    def fake_finalize(ws, wd, trial_dir, baseline_untracked=None):
        seen.update(
            wd=wd,
            trial_dir=str(trial_dir),
            baseline=sorted(baseline_untracked or ()),
        )
        return {"status": "finalized"}

    monkeypatch.setattr(base, "finalize_git_worktree", fake_finalize)
    result = evaluator._finalize_before_collect(
        task,
        cast(RemoteWorkspace, workspace),
        instance,
        str(tmp_path / "trial"),
        settings,
        {"build/out.so"},
    )
    assert result["status"] == "finalized"
    assert seen == {
        "wd": "/app",
        "trial_dir": str(tmp_path / "trial"),
        "baseline": ["build/out.so"],
    }
