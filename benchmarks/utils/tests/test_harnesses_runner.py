"""Tests for the task-independent per-instance harness pipeline."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import Field

from benchmarks.utils.execution_judge import ExecutionBasedJudge
from benchmarks.utils.harnesses import history_io, runner
from benchmarks.utils.harnesses.claude_code import HarnessRun
from benchmarks.utils.harnesses.config import HarnessConfig
from benchmarks.utils.harnesses.distribution import HarnessDistribution
from benchmarks.utils.harnesses.rollout import (
    RolloutManagerError,
    rollout_manager_command,
)
from benchmarks.utils.harnesses.workspace import ProcessOutcome
from benchmarks.utils.models import EvalInstance
from benchmarks.utils.tests.harness_fakes import (
    PATCH,
    FakeWorkspace,
    command_result,
    repo_workspace,
)
from openhands.sdk.llm import LLM


EXPORT = {
    "type": "rollout_session",
    "version": 2,
    "session_id": "i1-attempt1",
    "finished": True,
    "finish_reason": "explicit",
    "model": "served",
    "stats": {
        "requests": 2,
        "turns": 2,
        "trajectories": 1,
        "compaction_requests": 0,
        "excluded_turns": 0,
        "request_classes": {"main": 2},
    },
    "request_log": [{"turn_index": 1}, {"turn_index": 2}],
    "trajectories": [
        {
            "trajectory_id": "s:1",
            "kind": "conversation",
            "leaf_turn_index": 2,
            "messages": [
                {"role": "user", "content": "fix it"},
                {"role": "assistant", "content": "done"},
            ],
            "reasoning_content": [None, "thought about it"],
            "loss_mask": [0, 1],
            "tool_sets": [[{"type": "function", "function": {"name": "Bash"}}]],
            "turns": [
                {
                    "turn_index": 1,
                    "model": "served",
                    "response_id": "r1",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                },
                {
                    "turn_index": 2,
                    "model": "served",
                    "response_id": "r2",
                    "usage": {"prompt_tokens": 20, "completion_tokens": 3},
                },
            ],
        }
    ],
}


class FakeHarness:
    failed = False
    timed_out = False

    def __init__(self) -> None:
        self.ran: list[dict[str, Any]] = []

    def install(self, workspace, distribution, config):
        return SimpleNamespace(
            binary_path="/opt/harness/claude",
            version="2.1.331 (Claude Code)",
        )

    def run(self, workspace, config, installed, **kwargs: Any) -> HarnessRun:
        self.ran.append(kwargs)
        outcome = ProcessOutcome(
            exit_code=1 if self.failed else 0,
            duration_seconds=1.5,
            timed_out=self.timed_out,
            log_path=kwargs["log_path"],
            tail="",
        )
        return HarnessRun(
            argv=["claude"],
            env={},
            outcome=outcome,
            result_event={"type": "result", "is_error": False},
        )


class FakeManager:
    def __init__(self) -> None:
        self.port = 34567
        self.finished = 0
        self.stopped = 0
        self.finish_error: Exception | None = None
        self.finish_timeouts: list[float | None] = []

    def finish(self, timeout=None):
        self.finished += 1
        self.finish_timeouts.append(timeout)
        if self.finish_error is not None:
            raise self.finish_error
        return {"session_id": "i1", "turns": 2, "trajectories": 1}

    def stop(self) -> None:
        self.stopped += 1


class RecordingJudge(ExecutionBasedJudge):
    result: bool | None = True
    error: Any = None
    calls: list[dict[str, Any]] = Field(default_factory=list)

    def judge(self, instance_id, git_patch, instance_data):
        self.calls.append(
            {
                "instance_id": instance_id,
                "git_patch": git_patch,
                "instance_data": instance_data,
            }
        )
        if self.error is not None:
            raise self.error
        return self.result


def make_llm() -> LLM:
    return cast(
        LLM,
        SimpleNamespace(
            model="litellm_proxy/anthropic/claude-sonnet-4",
            base_url="http://127.0.0.1:9999",
            api_key="secret",
        ),
    )


def make_distribution(tmp_path: Path) -> HarnessDistribution:
    binary = tmp_path / "dist" / "claude"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"binary")
    return HarnessDistribution(
        harness="claude-code",
        version="2.1.331",
        platform="linux-x64",
        directory=binary.parent,
        binary_path=binary,
        sha256="x",
        size_bytes=6,
    )


def patch_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    workspace: FakeWorkspace | None = None,
) -> tuple[FakeHarness, FakeManager, FakeWorkspace]:
    harness = FakeHarness()
    manager = FakeManager()
    ws = workspace or repo_workspace()
    monkeypatch.setattr(
        runner, "ensure_distribution", lambda config: make_distribution(tmp_path)
    )
    monkeypatch.setattr(runner, "create_harness", lambda name: harness)
    monkeypatch.setattr(runner, "_start_rollout_manager", lambda **kwargs: manager)
    monkeypatch.setattr(runner, "load_rollout_export", lambda path: EXPORT)
    return harness, manager, ws


def make_request(tmp_path: Path, **overrides: Any) -> runner.HarnessRunRequest:
    defaults: dict[str, Any] = dict(
        instance=EvalInstance(id="i1", data={"repo": "o/r"}),
        attempt=1,
        repo_path="/testbed",
        base_commit="base123",
        instruction="fix it",
        output_dir=str(tmp_path / "out"),
        max_iterations=50,
        conversation_timeout=600.0,
    )
    defaults.update(overrides)
    return runner.HarnessRunRequest(**defaults)


def test_env_from_setup_commands() -> None:
    env = runner.env_from_setup_commands(
        [
            "export PIP_CACHE_DIR=~/.cache/pip",
            "export FOO='bar baz'\nexport EMPTY=",
            "echo not-an-export",
            "export WEIRD=unterminated'",
        ]
    )
    assert env["PIP_CACHE_DIR"] == "~/.cache/pip"
    assert env["FOO"] == "bar baz"
    assert env["EMPTY"] == ""
    assert "not-an-export" not in env


def test_prepare_repository_resets_and_collects_baseline() -> None:
    workspace = repo_workspace(base_commit="abc123", untracked="build/out.so\n")
    commit, baseline = runner.prepare_repository(
        cast(Any, workspace), "/testbed", "abc123"
    )
    assert commit == "abc123"
    assert baseline == {"build/out.so"}
    assert any("git reset --hard" in call for call in workspace.calls)
    assert any("safe.directory" in call for call in workspace.calls)


def test_prepare_repository_rejects_unknown_base_commit() -> None:
    workspace = FakeWorkspace(
        result_for=lambda command: (
            command_result(stderr="unknown revision", exit_code=128)
            if "rev-parse" in command
            else command_result()
        )
    )
    with pytest.raises(RuntimeError, match="not present"):
        runner.prepare_repository(cast(Any, workspace), "/testbed", "deadbeef")


def test_collect_patch_filters_baseline_untracked() -> None:
    patch = (
        "diff --git a/build/out.so b/build/out.so\n"
        "Binary files a/build/out.so and b/build/out.so differ\n"
        "diff --git a/pkg/module.py b/pkg/module.py\n"
        "--- a/pkg/module.py\n"
        "+++ b/pkg/module.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
    )
    workspace = repo_workspace(diff=patch)
    result = runner.collect_patch(
        cast(Any, workspace),
        "/testbed",
        "base123",
        baseline_untracked={"build/out.so"},
    )
    assert "build/out.so" not in result
    assert "pkg/module.py" in result
    # The artifact must also be removed from the committed index, otherwise
    # Harbor's independent base..HEAD collect hook would include it.
    assert any(
        "git rm --cached" in command and "build/out.so" in command
        for command in workspace.calls
    )


def test_collect_patch_reports_stage_failure() -> None:
    workspace = FakeWorkspace(
        result_for=lambda command: (
            command_result(stderr="index locked", exit_code=1)
            if "git add -A" in command
            else command_result()
        )
    )
    with pytest.raises(RuntimeError, match="stage changes"):
        runner.collect_patch(cast(Any, workspace), "/testbed", "base123")


def test_run_harness_instance_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness, manager, workspace = patch_runner(monkeypatch, tmp_path)
    judge = RecordingJudge(result=True)
    request = make_request(tmp_path)

    result = runner.run_harness_instance(
        request,
        workspace=cast(Any, workspace),
        config=HarnessConfig(cache_dir=str(tmp_path / "cache")),
        llm=make_llm(),
        judge=judge,
    )

    assert result.git_patch.strip() == PATCH.strip()
    assert result.evaluation is True
    assert result.metrics is not None
    assert result.metrics.accumulated_token_usage is not None
    assert result.metrics.accumulated_token_usage.prompt_tokens == 30
    history_path = Path(result.history_path)
    assert history_path.is_file()
    assert history_path.parent.name == "attempts"
    assert history_path.name.endswith(".history.json.gz")
    assert history_path.read_bytes()[:2] == b"\x1f\x8b"
    history = history_io.read_json(history_path)
    assert history["instance_id"] == "i1"
    assert history["test_result"]["git_patch"].strip() == PATCH.strip()
    assert history["messages"][0]["role"] == "user"
    assert list(history["messages"][1].keys()) == [
        "role",
        "reasoning_content",
        "content",
        "loss_mask",
    ]
    assert history["messages"][1]["reasoning_content"] == "thought about it"
    assert history["messages"][1]["loss_mask"] == 1
    assert history["stats"]["requests"] == 2
    # Root history tools is a resolved OpenAI tool list; raw variants are kept
    # separately for provenance.
    assert history["tools"] == EXPORT["trajectories"][0]["tool_sets"][0]
    assert history["tool_sets"] == EXPORT["trajectories"][0]["tool_sets"]
    assert all(isinstance(tool, dict) for tool in history["tools"])
    assert history["run"]["exit_code"] == 0
    assert history["evaluation"] is True
    assert history["repository"]["base_commit"] == "base123"
    assert history["root_trajectory_id"] == "s:1"
    assert judge.calls[0]["git_patch"].strip() == PATCH.strip()
    # The harness ran inside the container, pointed at the proxy.
    # Finalization also writes a one-line streamlined companion.
    assert result.streamlined_history_path is not None
    streamlined_path = Path(result.streamlined_history_path)
    assert streamlined_path.name.endswith(".history.streamlined.json.gz")
    assert streamlined_path.parent.name == "attempts"
    streamlined = history_io.read_json(streamlined_path)
    assert streamlined["streamlined"]["fragments_before"] == 1
    assert streamlined["streamlined"]["trajectories_after"] == 1
    assert list(streamlined["trajectories"][0]["messages"][1].keys()) == [
        "role",
        "reasoning_content",
        "content",
        "loss_mask",
    ]
    # New-format marker used to distinguish finalized output from stale files.
    assert "reasoning_embedded_messages" in streamlined["streamlined"]
    assert history["streamlined_history"] == (
        "attempts/i1.attempt1.history.streamlined.json.gz"
    )
    assert history["streamlined_lite_history"] == (
        "attempts/i1.attempt1.history.streamlined-lite.json"
    )
    lite_path = history_path.parent / "i1.attempt1.history.streamlined-lite.json"
    assert lite_path.parent.name == "attempts"
    assert lite_path.read_bytes()[:2] != b"\x1f\x8b"
    lite = json.loads(lite_path.read_text())
    assert lite["streamlined_lite"]["omitted_trajectory_fields"] == [
        "turns",
        "reasoning_content",
        "loss_mask",
        "path_turn_indices",
    ]
    assert "turns" not in lite["trajectories"][0]
    assert "loss_mask" not in lite["trajectories"][0]
    assert "reasoning_content" not in lite["trajectories"][0]

    run_kwargs = harness.ran[0]
    assert run_kwargs["proxy_url"] == "http://host.docker.internal:34567"
    assert run_kwargs["max_turns"] == 50
    assert manager.finished == 1
    assert manager.stopped == 1


def test_run_harness_instance_warns_when_export_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    patch_runner(monkeypatch, tmp_path)

    def missing(path):
        raise RolloutManagerError("Rollout export not found")

    monkeypatch.setattr(runner, "load_rollout_export", missing)
    result = runner.run_harness_instance(
        make_request(tmp_path),
        workspace=cast(Any, repo_workspace()),
        config=HarnessConfig(cache_dir=str(tmp_path / "cache")),
        llm=make_llm(),
    )
    assert result.rollout_export_path is None
    assert result.metrics is None
    assert any("rollout export unavailable" in warning for warning in result.warnings)
    assert result.git_patch.strip() == PATCH.strip()


def test_write_finalized_history_keeps_explicit_root_across_stages(
    tmp_path: Path,
) -> None:
    implemented = {
        "trajectory_id": "stage:implement",
        "kind": "conversation",
        "leaf_turn_index": 10,
        "messages": [{"role": "user", "content": "implement"}],
        "loss_mask": [0],
    }
    fixed = {
        "trajectory_id": "stage:fix",
        "kind": "conversation",
        "leaf_turn_index": 1,
        "messages": [
            {"role": "user", "content": "fix"},
            {"role": "assistant", "content": "done"},
        ],
        "loss_mask": [0, 1],
    }
    history = {
        "instance_id": "i1",
        "attempt": 1,
        "messages": [{"role": "user", "content": "fix"}],
        "root_trajectory_id": "stage:fix",
        "trajectories": [implemented, fixed],
    }

    runner.write_finalized_history(
        output_dir=str(tmp_path),
        instance_id="i1",
        attempt=1,
        history=history,
        config=HarnessConfig(cache_dir=str(tmp_path / "cache")),
    )

    raw = history_io.read_json(runner.history_file_path(str(tmp_path), "i1", 1))
    assert len(raw["trajectories"]) == 2
    assert raw["messages"][0]["content"] == "fix"
    assert raw["messages"][1]["role"] == "assistant"
    lite = json.loads(
        (
            tmp_path / "attempts" / "i1.attempt1.history.streamlined-lite.json"
        ).read_text()
    )
    assert [item["trajectory_id"] for item in lite["trajectories"]] == [
        "stage:implement",
        "stage:fix",
    ]
    assert lite["messages"][0]["content"] == "fix"


def test_run_harness_instance_handles_timeout_and_finish_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness, manager, workspace = patch_runner(monkeypatch, tmp_path)
    harness.timed_out = True
    manager.finish_error = RolloutManagerError("finish timed out")
    result = runner.run_harness_instance(
        make_request(tmp_path),
        workspace=cast(Any, workspace),
        config=HarnessConfig(cache_dir=str(tmp_path / "cache")),
        llm=make_llm(),
    )
    assert any("timed out" in warning for warning in result.warnings)
    assert any("finish failed" in warning for warning in result.warnings)
    assert manager.stopped == 1
    assert manager.finish_timeouts == [180.0]


def test_judge_exception_is_not_fatal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    patch_runner(monkeypatch, tmp_path)
    judge = RecordingJudge(error=RuntimeError("judge exploded"))
    result = runner.run_harness_instance(
        make_request(tmp_path),
        workspace=cast(Any, repo_workspace()),
        config=HarnessConfig(cache_dir=str(tmp_path / "cache")),
        llm=make_llm(),
        judge=judge,
    )
    assert result.evaluation is None


def test_publish_canonical_histories(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    output_path = output_dir / "output.jsonl"
    output_path.write_text(
        json.dumps({"instance_id": "i1", "attempt": 1})
        + "\n"
        + json.dumps({"instance_id": "i2", "attempt": 2})
        + "\n"
    )
    for instance_id, attempt in (("i1", 1), ("i2", 2)):
        runner.write_json_atomic(
            runner.history_file_path(str(output_dir), instance_id, attempt),
            {"instance_id": instance_id},
        )
    runner.publish_canonical_histories(str(output_dir), str(output_path))
    canonical = history_io.read_json(output_dir / "i1.history.json.gz")
    assert canonical == {
        "instance_id": "i1",
        "streamlined_history": "i1.history.streamlined.json.gz",
        "streamlined_lite_history": "i1.history.streamlined-lite.json",
    }
    canonical_two = history_io.read_json(output_dir / "i2.history.json.gz")
    assert canonical_two == {
        "instance_id": "i2",
        "streamlined_history": "i2.history.streamlined.json.gz",
        "streamlined_lite_history": "i2.history.streamlined-lite.json",
    }
    streamlined = history_io.read_json(output_dir / "i1.history.streamlined.json.gz")
    assert streamlined["streamlined"]["fragments_before"] == 0
    assert streamlined["trajectories"] == []
    lite = json.loads((output_dir / "i1.history.streamlined-lite.json").read_text())
    assert lite["trajectories"] == []
    assert (output_dir / "i1.history.json.gz").read_bytes()[:2] == b"\x1f\x8b"


def test_start_rollout_manager_passes_request_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    class FakeRolloutManager:
        def __init__(self, config: Any) -> None:
            captured["config"] = config

        def start(self) -> None:
            captured["started"] = True

    monkeypatch.setattr(runner, "RolloutManager", FakeRolloutManager)
    workspace = SimpleNamespace(
        gateway_ip="172.17.0.1", host_alias="host.docker.internal"
    )
    config = HarnessConfig(
        request_params={"temperature": 0.4, "reasoning_effort": "high"},
        rollout_log_upstream="full",
        rollout_log_upstream_max_chars=5000,
        rollout_log_client_requests="full",
        rollout_log_client_max_chars=7000,
    )
    runner._start_rollout_manager(
        workspace=cast(Any, workspace),
        config=config,
        instance_id="i1",
        attempt=1,
        output_path=str(tmp_path / "rollout.json"),
        log_path=str(tmp_path / "rollout.log"),
        upstream_url="http://127.0.0.1:9999/v1",
        upstream_api_key=None,
        upstream_model="served-model",
        harness_name="claude-code",
        harness_version="2.1.331",
    )
    assert captured["started"] is True
    manager_config = captured["config"]
    assert manager_config.request_params == {
        "temperature": 0.4,
        "reasoning_effort": "high",
    }
    assert manager_config.model == "served-model"
    assert manager_config.host == "172.17.0.1"
    assert manager_config.log_upstream_requests == "full"
    assert manager_config.log_upstream_max_chars == 5000
    assert manager_config.log_client_requests == "full"
    assert manager_config.log_client_max_chars == 7000


def test_prepare_rollout_manager_uses_rollout_routing_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in (
        "OH_ROUTING_KEY_ENABLED",
        "OH_ROUTING_KEY_PREFIX",
        "OH_ROUTING_KEY_HEADERS",
    ):
        monkeypatch.delenv(name, raising=False)
    captured: dict[str, Any] = {}

    class FakeRolloutManager:
        def __init__(self, config: Any) -> None:
            captured["config"] = config

        def start(self) -> None:
            captured["started"] = True

    monkeypatch.setattr(runner, "RolloutManager", FakeRolloutManager)
    config = HarnessConfig(rollout_bind_host="172.17.0.1")
    llm = LLM(
        model="openai/served-model",
        base_url="http://127.0.0.1:9999",
        api_key="secret",
    )

    runner.prepare_rollout_manager(
        instance_id="i1",
        attempt=2,
        output_dir=str(tmp_path),
        config=config,
        llm=llm,
        routing_key="eval-fixed-key",
    )

    assert captured["started"] is True
    manager_config = captured["config"]
    assert manager_config.routing_key == "eval-fixed-key"
    assert manager_config.routing_enabled is True
    assert manager_config.routing_headers == (
        "X-SMG-Routing-Key",
        "X-Session-ID",
    )


def test_prepare_rollout_manager_respects_routing_disable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in (
        "OH_ROUTING_KEY_ENABLED",
        "OH_ROUTING_KEY_PREFIX",
        "OH_ROUTING_KEY_HEADERS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OH_ROUTING_KEY_ENABLED", "0")
    captured: dict[str, Any] = {}

    class FakeRolloutManager:
        def __init__(self, config: Any) -> None:
            captured["config"] = config

        def start(self) -> None:
            captured["started"] = True

    monkeypatch.setattr(runner, "RolloutManager", FakeRolloutManager)
    config = HarnessConfig(rollout_bind_host="172.17.0.1")
    llm = LLM(
        model="openai/served-model",
        base_url="http://127.0.0.1:9999",
        api_key="secret",
    )

    runner.prepare_rollout_manager(
        instance_id="i1",
        attempt=2,
        output_dir=str(tmp_path),
        config=config,
        llm=llm,
        routing_key=None,
    )

    manager_config = captured["config"]
    assert manager_config.routing_key is None
    assert manager_config.routing_enabled is False
    assert "--no-routing" in rollout_manager_command(manager_config)


def test_untracked_project_memory_paths_skips_tracked_memory_files() -> None:
    def result_for(command: str):
        # AGENTS.md exists in the base commit; CLAUDE.md is new/untracked.
        if "ls-files --error-unmatch" in command and "AGENTS.md" in command:
            return command_result()
        return command_result(exit_code=1)

    workspace = FakeWorkspace(result_for=result_for)
    untracked = runner._untracked_project_memory_paths(
        cast(Any, workspace),
        "/repo",
        ["/repo/AGENTS.md", "/repo/CLAUDE.md"],
    )
    assert untracked == {"/repo/CLAUDE.md"}


class _LocalGitWorkspace:
    """Run harness git commands against a real local repository."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def execute_command(self, command: str, cwd=None, timeout=60.0):  # noqa: ANN001
        result = subprocess.run(
            ["bash", "-lc", command],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        return SimpleNamespace(
            ok=result.returncode == 0,
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip()


def test_tracked_project_memory_survives_baseline_artifact_exclusion(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    memory_path = repo / "CLAUDE.md"
    memory_path.write_text("original project memory\n", encoding="utf-8")
    _git(repo, "add", "CLAUDE.md")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")

    # Memory installation overwrites the tracked file; restoration puts the
    # original content back before patch collection.
    memory_path.write_text("installed harness memory\n", encoding="utf-8")
    memory_path.write_text("original project memory\n", encoding="utf-8")

    workspace = _LocalGitWorkspace(repo)
    baseline = runner._untracked_project_memory_paths(
        cast(Any, workspace), str(repo), [str(memory_path)]
    )
    assert baseline == set()

    patch = runner.collect_patch(
        cast(Any, workspace), str(repo), base, baseline_untracked=baseline
    )

    # The tracked file must not appear as a deletion or modification, and the
    # committed tree must still contain the original content.
    assert patch == ""
    assert _git(repo, "diff", "--name-status", base, "HEAD") == ""
    assert _git(repo, "show", "HEAD:CLAUDE.md") == "original project memory"


def test_untracked_artifact_is_not_committed_by_patch_collection(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "tracked.py")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")

    artifact = repo / "build" / "out.so"
    artifact.parent.mkdir()
    artifact.write_text("binary artifact\n", encoding="utf-8")
    (repo / "tracked.py").write_text("x = 2\n", encoding="utf-8")

    workspace = _LocalGitWorkspace(repo)
    patch = runner.collect_patch(
        cast(Any, workspace),
        str(repo),
        base,
        baseline_untracked={str(artifact)},
    )

    # The agent change is kept, while the image artifact is never committed
    # into the base..HEAD diff used by Harbor's collect hooks.
    assert "tracked.py" in patch
    assert "artifact" not in patch
    assert _git(repo, "diff", "--name-only", base, "HEAD") == "tracked.py"
    assert artifact.read_text(encoding="utf-8") == "binary artifact\n"


def test_network_policy_provenance_records_effective_endpoints() -> None:
    from ipaddress import ip_network

    from openhands.workspace.docker.network_policy import (
        AllowedEndpoint,
        WorkspaceNetworkPolicy,
    )

    endpoint = AllowedEndpoint(
        destination=ip_network("172.17.0.1/32"),
        protocol="tcp",
        ports=(43123,),
        description="harness-rollout-manager",
    )
    policy = WorkspaceNetworkPolicy(
        mode="no-network", infrastructure_endpoints=(endpoint,)
    )
    provenance = runner.network_policy_provenance(
        policy,
        rollout_manager_host="172.17.0.1",
        rollout_manager_port=43123,
    )
    assert provenance["mode"] == "no-network"
    assert provenance["policy_digest"]
    assert provenance["allowed_endpoint_count"] == 0
    assert provenance["infrastructure_endpoints"][0]["protocol"] == "tcp"
    assert provenance["rollout_manager"] == {"host": "172.17.0.1", "port": 43123}


def test_network_policy_digest_changes_with_trial_manager_port() -> None:
    from ipaddress import ip_network

    from openhands.workspace.docker.network_policy import (
        AllowedEndpoint,
        WorkspaceNetworkPolicy,
    )

    def provenance(port: int) -> dict:
        endpoint = AllowedEndpoint(
            destination=ip_network("172.17.0.1/32"),
            protocol="tcp",
            ports=(port,),
        )
        policy = WorkspaceNetworkPolicy(
            mode="no-network", infrastructure_endpoints=(endpoint,)
        )
        return runner.network_policy_provenance(
            policy,
            rollout_manager_host="172.17.0.1",
            rollout_manager_port=port,
        )

    first = provenance(43123)
    second = provenance(43124)
    assert first["policy_digest"] != second["policy_digest"]
    assert first["rollout_manager"]["port"] == 43123
    assert second["infrastructure_endpoints"][0]["ports"] == [43124]


def _write_history_row(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_attempt_history(
    output_dir: Path, instance_id: str, attempt: int, marker: str
) -> None:
    runner.write_json_atomic(
        runner.history_file_path(str(output_dir), instance_id, attempt),
        {"instance_id": instance_id, "marker": marker},
    )


def _canonical_marker(output_dir: Path, instance_id: str = "task") -> str:
    canonical = history_io.read_json(
        runner.canonical_history_path(str(output_dir), instance_id)
    )
    return str(canonical["marker"])


def test_canonical_selection_prefers_success_over_older_error(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    output_path = output_dir / "output.jsonl"
    _write_history_row(output_path, [{"instance_id": "task", "attempt": 2}])
    _write_history_row(
        output_dir / "output_errors.jsonl",
        [{"instance_id": "task", "attempt": 1, "error": "earlier failure"}],
    )
    _write_attempt_history(output_dir, "task", 1, "attempt 1")
    _write_attempt_history(output_dir, "task", 2, "attempt 2")

    runner.publish_canonical_histories(str(output_dir), str(output_path))

    assert _canonical_marker(output_dir) == "attempt 2"


def test_canonical_selection_does_not_fall_back_when_winner_history_missing(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    output_path = output_dir / "output.jsonl"
    _write_history_row(output_path, [{"instance_id": "task", "attempt": 2}])
    _write_history_row(
        output_dir / "output_errors.jsonl",
        [{"instance_id": "task", "attempt": 1, "error": "earlier failure"}],
    )
    _write_attempt_history(output_dir, "task", 2, "attempt 2")

    runner.publish_canonical_histories(str(output_dir), str(output_path))

    # Attempt 1 has no saved history; the successful attempt 2 must be
    # published rather than being replaced by the older error record.
    assert _canonical_marker(output_dir) == "attempt 2"


def test_canonical_selection_error_only_fallback_is_numeric_and_deterministic(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    output_path = output_dir / "output.jsonl"
    output_path.write_text("", encoding="utf-8")
    # Deliberately out of order, including a two-digit filename-sensitive case.
    _write_history_row(
        output_dir / "output_errors.jsonl",
        [
            {"instance_id": "task", "attempt": 10, "error": "late failure"},
            {"instance_id": "task", "attempt": 2, "error": "early failure"},
            {"instance_id": "task", "attempt": 9, "error": "middle failure"},
        ],
    )
    _write_attempt_history(output_dir, "task", 2, "attempt 2")
    _write_attempt_history(output_dir, "task", 9, "attempt 9")
    _write_attempt_history(output_dir, "task", 10, "attempt 10")

    runner.publish_canonical_histories(str(output_dir), str(output_path))

    assert _canonical_marker(output_dir) == "attempt 10"


def test_canonical_companions_share_selected_history(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    output_path = output_dir / "output.jsonl"
    _write_history_row(output_path, [{"instance_id": "task", "attempt": 2}])
    _write_history_row(
        output_dir / "output_errors.jsonl",
        [{"instance_id": "task", "attempt": 1, "error": "earlier failure"}],
    )
    _write_attempt_history(output_dir, "task", 1, "attempt 1")
    _write_attempt_history(output_dir, "task", 2, "attempt 2")

    runner.publish_canonical_histories(str(output_dir), str(output_path))

    streamlined = history_io.read_json(
        runner.canonical_streamlined_history_path(str(output_dir), "task")
    )
    lite = json.loads(
        Path(
            runner.canonical_streamlined_lite_history_path(str(output_dir), "task")
        ).read_text()
    )
    assert streamlined["marker"] == "attempt 2"
    assert lite["marker"] == "attempt 2"


def test_attempt_file_tag_distinguishes_labeled_stages() -> None:
    assert runner.attempt_file_tag("i1", 2) == "i1.attempt2"
    assert runner.attempt_file_tag("i1", 2, "review") == "i1.attempt2.review"


def test_run_harness_instance_labeled_stage_can_skip_history_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _harness, manager, workspace = patch_runner(monkeypatch, tmp_path)
    captured: dict[str, Any] = {}

    def start(**kwargs: Any) -> FakeManager:
        captured.update(kwargs)
        return manager

    def fail_distribution(config: Any) -> Any:
        raise AssertionError("the installed distribution should be reused")

    monkeypatch.setattr(runner, "_start_rollout_manager", start)
    monkeypatch.setattr(runner, "ensure_distribution", fail_distribution)
    installed = SimpleNamespace(version="2.1.331")
    request = make_request(tmp_path, label="review")

    result = runner.run_harness_instance(
        request,
        workspace=cast(Any, workspace),
        config=HarnessConfig(cache_dir=str(tmp_path / "cache")),
        llm=make_llm(),
        write_files=False,
        installed=installed,
    )

    assert captured["label"] == "review"
    assert captured["output_path"].endswith("i1.attempt1.review.json")
    assert result.installed is installed
    assert result.history["label"] == "review"
    assert not Path(result.history_path).exists()
    assert result.rollout_export_path is not None
    assert result.rollout_export_path.endswith("i1.attempt1.review.json")


def test_prepare_rollout_manager_label_names_session_and_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    class FakeRolloutManager:
        def __init__(self, config: Any) -> None:
            captured["config"] = config

        def start(self) -> None:
            captured["started"] = True

    monkeypatch.setattr(runner, "RolloutManager", FakeRolloutManager)
    config = HarnessConfig(rollout_bind_host="172.17.0.1")
    llm = LLM(
        model="openai/served-model",
        base_url="http://127.0.0.1:9999",
        api_key="secret",
    )

    runner.prepare_rollout_manager(
        instance_id="i1",
        attempt=2,
        output_dir=str(tmp_path),
        config=config,
        llm=llm,
        routing_key="eval-fixed-key",
        label="review",
    )

    manager_config = captured["config"]
    assert manager_config.session_id == "i1-attempt2-review"
    assert manager_config.output_path.endswith("i1.attempt2.review.json")
    assert manager_config.log_path.endswith("i1.attempt2.review.rollout-manager.log")
    assert manager_config.metadata["label"] == "review"
