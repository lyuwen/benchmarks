"""Tests for the Scale-SWE blackbox-harness evaluation entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from benchmarks.scaleswe import run_infer_harnesses as harness_runner
from benchmarks.utils.harnesses.config import HarnessConfig
from benchmarks.utils.harnesses.distribution import HarnessDistribution
from benchmarks.utils.harnesses.workspace import CommandResult
from benchmarks.utils.models import EvalInstance, EvalMetadata
from benchmarks.utils.tests.harness_fakes import FakeWorkspace
from openhands.sdk.critic import PassCritic
from openhands.sdk.llm import LLM


@pytest.fixture(autouse=True)
def _fake_rollout_manager(monkeypatch: pytest.MonkeyPatch):
    """Keep entry tests daemon-free: prepare_workspace may start a manager."""

    class FakeManager:
        port = 43123

        def stop(self) -> None:
            pass

    manager = FakeManager()
    monkeypatch.setattr(
        harness_runner,
        "prepare_rollout_manager",
        lambda **kwargs: (manager, "172.17.0.1"),
    )
    return manager


def _make_llm() -> LLM:
    return LLM(
        model="litellm_proxy/anthropic/claude-sonnet-4",
        base_url="http://127.0.0.1:9999",
        api_key="secret",
    )


def _make_metadata(tmp_path: Path) -> EvalMetadata:
    prompt_path = (
        Path(harness_runner.__file__).parent / "prompts" / "harness-default.j2"
    )
    return EvalMetadata(
        llm=_make_llm(),
        dataset="thirdparty/Scale-SWE/scale-swe-batch1.jsonl",
        dataset_split="train",
        max_iterations=30,
        eval_output_dir=str(tmp_path / "out"),
        details={"harness": {}},
        prompt_path=str(prompt_path.resolve()),
        env_setup_commands=["export PIP_CACHE_DIR=~/.cache/pip"],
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
            "workdir": "/workspace/repo",
            "parent_commit": "abc123",
            "problem_statement": "Fix the bug.",
            "image_url": "aweaiteam/scaleswe:owner_repo_pr1",
            "repo": "repo",
            "user": "owner",
            "pre_commands": "git checkout abc123 -f",
        },
    )


def _prep_workspace() -> FakeWorkspace:
    def result_for(command: str) -> CommandResult:
        if command.startswith("git --no-pager log"):
            return CommandResult(stdout="abc123 first commit\n")
        return CommandResult()

    return FakeWorkspace(result_for=result_for)


def test_prepare_workspace_resolves_image_and_prepares_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[dict[str, Any]] = []
    workspace = _prep_workspace()
    distribution = HarnessDistribution(
        harness="claude-code",
        version="2.1.331",
        platform="linux-x64",
        directory=tmp_path / "dist",
        binary_path=tmp_path / "dist" / "claude",
        sha256="x",
        size_bytes=1,
    )
    monkeypatch.setattr(
        harness_runner, "ensure_distribution", lambda config: distribution
    )
    monkeypatch.setattr(
        harness_runner.DockerContainerWorkspace,
        "start",
        staticmethod(lambda **kwargs: started.append(kwargs) or workspace),
    )

    evaluation = harness_runner.ScaleSWEHarnessEvaluation(
        metadata=_make_metadata(tmp_path),
        num_workers=1,
        harness_config=HarnessConfig(cache_dir=str(tmp_path / "cache")),
        docker_image_prefix="mirror.example.org/team",
    )
    instance = _make_instance()
    evaluation.prepare_workspace(instance)

    assert started[0]["image"] == "mirror.example.org/team/scaleswe:owner_repo_pr1"
    assert started[0]["working_dir"] == "/"
    assert instance.data["base_commit"] == "abc123"
    assert instance.data["repo_path"] == "/workspace/repo/"
    assert instance.data["repo"] == "owner/repo"
    assert any("git checkout abc123 -f" in command for command in workspace.calls)
