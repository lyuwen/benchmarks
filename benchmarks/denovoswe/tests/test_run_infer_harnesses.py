"""Tests for the DeNovoSWE blackbox-harness evaluation entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from benchmarks.denovoswe import run_infer_harnesses as harness_runner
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
        dataset="thirdparty/DeNovoSWE/denovoswe_public-sample100.jsonl",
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
            "document": "# Specification\nBuild it.",
            "image_url": "aweaiteam/denovoswe:owner_repo_pr1",
            "repo": "repo",
            "user": "owner",
            "passed_ptp": ["tests/test_a.py::test_ok"],
        },
    )


def _prep_workspace() -> FakeWorkspace:
    def result_for(command: str) -> CommandResult:
        if command.startswith("git rev-parse HEAD"):
            return CommandResult(stdout="postclean123\n", stderr="", exit_code=0)
        if command.startswith("pip freeze"):
            return CommandResult(stdout="pytest==8.4.2\n", stderr="", exit_code=0)
        if command.startswith("git --no-pager log"):
            return CommandResult(stdout="postclean123 cleaned workspace\n")
        return CommandResult()

    return FakeWorkspace(result_for=result_for)


def test_prepare_workspace_resolves_image_and_cleans(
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

    evaluation = harness_runner.DeNovoSWEHarnessEvaluation(
        metadata=_make_metadata(tmp_path),
        num_workers=1,
        harness_config=HarnessConfig(cache_dir=str(tmp_path / "cache")),
        docker_image_prefix="mirror.example.org/team",
    )
    instance = _make_instance()
    evaluation.prepare_workspace(instance)

    assert started[0]["image"] == "mirror.example.org/team/denovoswe:owner_repo_pr1"
    assert started[0]["working_dir"] == "/"
    # The clean step mutated the instance with the post-clean baseline.
    assert instance.data["base_commit"] == "postclean123"
    assert instance.data["repo_path"] == "/workspace/repo/"
    assert "pytest==8.4.2" in instance.data["installed_packages"]
    assert "/workspace/repo/README.md" in workspace.written
