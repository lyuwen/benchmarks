"""Tests for the DeNovoSWE implementation -> review -> fix workflow."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from benchmarks.denovoswe import run_infer_harnesses as harness_runner
from benchmarks.denovoswe.review import DEFAULT_REVIEW_PROMPT_PATH
from benchmarks.utils.harnesses import HarnessConfig, HarnessRunRequest
from benchmarks.utils.harnesses.runner import HarnessRunResult
from benchmarks.utils.harnesses.workspace import (
    CommandResult,
    DockerContainerWorkspace,
)
from benchmarks.utils.models import EvalInstance, EvalMetadata
from openhands.sdk.critic import PassCritic
from openhands.sdk.llm import LLM


_PROMPT_DIR = Path(harness_runner.__file__).parent / "prompts"


class VerdictWorkspace(DockerContainerWorkspace):
    """Fake workspace that serves a scripted reviewer verdict file."""

    def __init__(self, verdicts: list[str | None]) -> None:
        super().__init__(
            image="test-image",
            container_name="test-container",
            container_id="test-container",
            working_dir="/",
            host_alias="host.docker.internal",
            gateway_ip="172.17.0.1",
        )
        self.verdicts = list(verdicts)
        self.reads: list[str] = []
        self.calls: list[str] = []

    def execute_command(
        self,
        command: str,
        cwd: str | Path | None = None,
        timeout: float = 60.0,
    ) -> CommandResult:
        del cwd, timeout
        self.calls.append(command)
        return CommandResult()

    def read_text(self, remote_path: str) -> str:
        self.reads.append(remote_path)
        if not self.verdicts:
            return ""
        return self.verdicts.pop(0) or ""


def _make_llm() -> LLM:
    return LLM(
        model="litellm_proxy/anthropic/claude-sonnet-4",
        base_url="http://127.0.0.1:9999",
        api_key="secret",
    )


def _make_metadata(tmp_path: Path) -> EvalMetadata:
    return EvalMetadata(
        llm=_make_llm(),
        dataset="thirdparty/DeNovoSWE/denovoswe_public-sample100.jsonl",
        dataset_split="train",
        max_iterations=30,
        eval_output_dir=str(tmp_path / "out"),
        details={},
        prompt_path=str((_PROMPT_DIR / "harness-default.j2").resolve()),
        conversation_timeout=900,
        critic=PassCritic(),
        condenser="none",
        workspace_type="docker",
    )


def _make_instance() -> EvalInstance:
    return EvalInstance(
        id="owner_repo_pr1",
        data={
            "instance_id": "owner_repo_pr1",
            "repo_path": "/workspace/repo/",
            "repo": "owner/repo",
            "document": "# Specification\n\nImplement `pkg.mod.func`.",
            "installed_packages": "pytest==8.4.2",
            "base_commit": "base000",
        },
    )


def _make_evaluator(
    tmp_path: Path,
    *,
    max_rounds: int = 1,
    harness_config: HarnessConfig | None = None,
) -> harness_runner.DeNovoSWEHarnessEvaluation:
    return harness_runner.DeNovoSWEHarnessEvaluation(
        metadata=_make_metadata(tmp_path),
        num_workers=1,
        harness_config=harness_config
        or HarnessConfig(cache_dir=str(tmp_path / "cache")),
        review_enabled=True,
        review_prompt_path=str(DEFAULT_REVIEW_PROMPT_PATH),
        review_max_rounds=max_rounds,
    )


def _patch_workflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    heads: list[str],
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], Any]:
    calls: list[dict[str, Any]] = []
    diffs: list[tuple[str, str, str]] = []
    installed = SimpleNamespace(version="1")

    def fake_run(request: HarnessRunRequest, **kwargs: Any) -> HarnessRunResult:
        calls.append(
            {
                "request": request,
                "config": kwargs["config"],
                "installed": kwargs["installed"],
            }
        )
        trajectory_id = f"{request.label}-trace:1"
        return HarnessRunResult(
            git_patch=f"patch-{request.label}",
            instruction=request.instruction,
            history={
                "run": {"exit_code": 0},
                "messages": [{"role": "user", "content": request.instruction}],
                "root_trajectory_id": trajectory_id,
                "trajectories": [
                    {
                        "trajectory_id": trajectory_id,
                        "kind": "conversation",
                        "messages": [
                            {"role": "user", "content": request.instruction},
                            {"role": "assistant", "content": "ok", "loss_mask": 1},
                        ],
                        "loss_mask": [0, 1],
                        "leaf_turn_index": 1,
                    }
                ],
            },
            history_path=str(tmp_path / "unused.history.json.gz"),
            evaluation=None,
            metrics=None,
            warnings=[],
            installed=kwargs["installed"] or installed,
        )

    def fake_head(workspace: Any, repo_path: str) -> str:
        del workspace, repo_path
        return heads.pop(0)

    def fake_diff(
        workspace: Any, repo_path: str, base_commit: str, head_commit: str
    ) -> str:
        del workspace, repo_path
        diffs.append((base_commit, head_commit, "diff"))
        return "FINAL PATCH"

    monkeypatch.setattr(harness_runner, "run_harness_instance", fake_run)
    monkeypatch.setattr(harness_runner, "_git_head", fake_head)
    monkeypatch.setattr(
        harness_runner,
        "_git_reset_hard",
        lambda workspace, repo_path, commit: None,
    )
    monkeypatch.setattr(harness_runner, "_git_diff", fake_diff)
    return calls, diffs, installed


def test_stage_labels_cover_review_and_fix_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluator = _make_evaluator(tmp_path, max_rounds=2)
    assert evaluator._stage_labels() == [
        "implement",
        "review1",
        "fix1",
        "review2",
        "fix2",
    ]
    evaluator.review_enabled = False
    assert evaluator._stage_labels() == [""]


def test_review_clean_skips_fix_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, diffs, installed = _patch_workflow(
        monkeypatch, tmp_path, heads=["impl-commit"]
    )
    evaluator = _make_evaluator(tmp_path)
    workspace = VerdictWorkspace(
        ['{"passed": true, "summary": "complete", "issues": []}']
    )
    result, patch, workflow = evaluator._run_review_workflow(
        instance=_make_instance(),
        workspace=workspace,
        managers={},
        repo_path="/workspace/repo/",
        base_commit="base000",
        instruction="implement it",
        extra_env={},
    )

    assert [call["request"].label for call in calls] == ["implement", "review1"]
    assert calls[0]["request"].base_commit == "base000"
    assert calls[1]["request"].base_commit == "impl-commit"
    assert calls[1]["installed"] is installed
    assert workflow["final_implementation_label"] == "implement"
    assert workflow["final_commit"] == "impl-commit"
    assert workflow["rounds"][0]["verdict"]["status"] == "clean"
    assert workflow["rounds"][0]["fix_stage_label"] is None
    assert [stage["label"] for stage in workflow["stages"]] == [
        "implement",
        "review1",
    ]
    assert workflow["root_trajectory_id"] == "implement-trace:1"
    assert [
        (trajectory["trajectory_id"], trajectory["workflow_stage_label"])
        for trajectory in result.history["trajectories"]
    ] == [
        ("implement-trace:1", "implement"),
        ("review1-trace:1", "review1"),
    ]
    assert patch == "FINAL PATCH"
    assert diffs == [("base000", "impl-commit", "diff")]
    assert result.instruction == "implement it"


def test_review_flaws_trigger_fix_with_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, diffs, installed = _patch_workflow(
        monkeypatch, tmp_path, heads=["impl-commit", "fix-commit"]
    )
    memory_path = "/tmp/denovoswe-memory.md"
    evaluator = _make_evaluator(
        tmp_path,
        harness_config=HarnessConfig(
            cache_dir=str(tmp_path / "cache"),
            memory_file=memory_path,
        ),
    )
    workspace = VerdictWorkspace(
        [
            '{"passed": false, "summary": "one issue", '
            '"issues": ["pkg.mod.func is missing"]}'
        ]
    )
    result, patch, workflow = evaluator._run_review_workflow(
        instance=_make_instance(),
        workspace=workspace,
        managers={},
        repo_path="/workspace/repo/",
        base_commit="base000",
        instruction="implement it",
        extra_env={},
    )

    assert [call["request"].label for call in calls] == [
        "implement",
        "review1",
        "fix1",
    ]
    assert calls[1]["request"].base_commit == "impl-commit"
    assert calls[2]["request"].base_commit == "impl-commit"
    assert "pkg.mod.func is missing" in calls[2]["request"].instruction
    assert "one issue" in calls[2]["request"].instruction
    assert "implement it" in calls[2]["request"].instruction
    assert calls[1]["config"].memory_file is None
    assert calls[2]["config"].memory_file == memory_path
    assert calls[1]["installed"] is installed
    assert calls[2]["installed"] is installed
    assert workflow["final_implementation_label"] == "fix1"
    assert workflow["final_commit"] == "fix-commit"
    assert workflow["rounds"][0]["verdict"]["status"] == "needs_fix"
    assert workflow["rounds"][0]["fix_stage_label"] == "fix1"
    assert [stage["label"] for stage in workflow["stages"]] == [
        "implement",
        "review1",
        "fix1",
    ]
    assert workflow["root_trajectory_id"] == "fix1-trace:1"
    assert [
        (trajectory["trajectory_id"], trajectory["workflow_stage_label"])
        for trajectory in result.history["trajectories"]
    ] == [
        ("implement-trace:1", "implement"),
        ("review1-trace:1", "review1"),
        ("fix1-trace:1", "fix1"),
    ]
    assert patch == "FINAL PATCH"
    assert diffs == [("base000", "fix-commit", "diff")]
    assert result.instruction == calls[2]["request"].instruction


def test_review_prompt_uses_verdict_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, _, _ = _patch_workflow(monkeypatch, tmp_path, heads=["impl-commit"])
    evaluator = _make_evaluator(tmp_path)
    workspace = VerdictWorkspace(
        ['{"passed": true, "summary": "complete", "issues": []}']
    )
    evaluator._run_review_workflow(
        instance=_make_instance(),
        workspace=workspace,
        managers={},
        repo_path="/workspace/repo/",
        base_commit="base000",
        instruction="implement it",
        extra_env={},
    )
    review_prompt = calls[1]["request"].instruction
    assert "pkg.mod.func" in review_prompt
    assert "/tmp/denovoswe-review/verdict.json" in review_prompt
    assert "{{" not in review_prompt
    assert "{%" not in review_prompt


def test_evaluate_instance_writes_final_history_with_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluator = _make_evaluator(tmp_path)
    instance = _make_instance()
    final_result = HarnessRunResult(
        git_patch="stage patch",
        instruction="final instruction",
        history={
            "repository": {"base_commit": "impl-commit", "path": "/workspace/repo/"},
            "warnings": [],
        },
        history_path=str(tmp_path / "unused.history.json.gz"),
        evaluation=None,
        metrics=None,
        installed=None,
    )
    workflow = {
        "kind": "implement-review-fix",
        "final_commit": "impl-commit",
        "final_implementation_label": "implement",
        "final_patch_bytes": 11,
        "rounds": [
            {
                "round": 1,
                "verdict": {"status": "clean", "passed": True, "issues": []},
                "review_stage_label": "review1",
                "fix_stage_label": None,
            }
        ],
        "stages": [],
        "warnings": ["[review1] note"],
    }
    written: dict[str, Any] = {}

    monkeypatch.setattr(
        evaluator,
        "_run_review_workflow",
        lambda **kwargs: (final_result, "FINAL PATCH", workflow),
    )

    def fake_write(**kwargs: Any) -> Any:
        written.update(kwargs)
        return SimpleNamespace(history_path="unused")

    monkeypatch.setattr(harness_runner, "write_finalized_history", fake_write)

    output = evaluator.evaluate_instance(instance, VerdictWorkspace([]))

    assert output.test_result["git_patch"] == "FINAL PATCH"
    assert output.test_result["workflow"]["review"]["status"] == "clean"
    assert output.instruction == "final instruction"
    assert written["history"]["test_result"]["git_patch"] == "FINAL PATCH"
    assert written["history"]["workflow"] == workflow
    assert written["history"]["repository"]["base_commit"] == "base000"
    assert written["history"]["repository"]["stage_base_commit"] == "impl-commit"
    assert written["history"]["repository"]["final_commit"] == "impl-commit"
    assert written["history"]["warnings"] == ["[review1] note"]
    assert written["attempt"] == 1
