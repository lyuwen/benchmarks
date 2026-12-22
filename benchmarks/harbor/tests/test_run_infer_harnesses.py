"""Unit tests for ``harbor-infer-harnesses`` (no Docker/LLM required)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from benchmarks.harbor.run_infer import task_base_commit
from benchmarks.harbor.run_infer_harnesses import (
    HarborHarnessEvaluation,
    build_harbor_harness_parser,
)
from benchmarks.harbor.task import HarborTaskError
from benchmarks.harbor.tests.conftest import write_task
from benchmarks.utils.harnesses import HarnessConfig
from benchmarks.utils.models import EvalInstance, EvalMetadata
from openhands.sdk import LLM
from openhands.sdk.critic import PassCritic
from openhands.sdk.workspace import RemoteWorkspace


def _metadata(output_dir: Path) -> EvalMetadata:
    return EvalMetadata(
        llm=LLM(
            model="gpt-4o-mini", api_key="test-key", usage_id="harbor-harness-test"
        ),
        dataset="unit-test",
        dataset_split="test",
        max_iterations=5,
        eval_output_dir=str(output_dir),
        critic=PassCritic(),
        max_attempts=1,
        max_retries=0,
        workspace_type="docker",
    )


def _harness_evaluation(
    tmp_path: Path,
    tasks_path: Path,
    *,
    synthetic_git_baseline: bool = False,
) -> HarborHarnessEvaluation:
    return HarborHarnessEvaluation(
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
        harness_config=HarnessConfig(
            name="claude-code", cache_dir=str(tmp_path / "harness-cache")
        ),
        harness_synthetic_git_baseline=synthetic_git_baseline,
    )


def _base_commit_task_toml(agent_network: str = "public") -> str:
    return (
        'schema_version = "1.3"\n\n'
        "[metadata]\n"
        'base_commit_hash = "deadbeef"\n\n'
        "[agent]\n"
        f'network_mode = "{agent_network}"\n\n'
        "[environment]\n"
        'docker_image = "img"\n'
    )


def _gitless_task_toml() -> str:
    return (
        'schema_version = "1.3"\n\n'
        '[agent]\nnetwork_mode = "public"\n\n'
        '[environment]\ndocker_image = "img"\n'
    )


def test_harness_preflight_accepts_public_task_with_base_commit(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    write_task(dataset, "task-a", task_toml=_base_commit_task_toml())
    evaluator = _harness_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    evaluator._validate_task_capabilities()


def test_harness_preflight_accepts_no_network_agent(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    write_task(
        dataset, "offline", task_toml=_base_commit_task_toml(agent_network="no-network")
    )
    evaluator = _harness_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    # The restricted path adds the rollout-manager endpoint as an
    # infrastructure exception instead of requiring public networking.
    evaluator._validate_task_capabilities()


def test_harness_preflight_accepts_missing_base_commit(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    write_task(dataset, "no-repo")
    evaluator = _harness_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    # SWE-bench Pro-style tasks resolve the baseline from the image HEAD at
    # rollout time; the preflight no longer rejects them.
    evaluator._validate_task_capabilities()


def _phase_inputs(
    tmp_path: Path, task_toml: str, *, synthetic_git_baseline: bool = False
):
    dataset = tmp_path / "dataset"
    write_task(dataset, "task-a", task_toml=task_toml)
    evaluator = _harness_evaluation(
        tmp_path, dataset, synthetic_git_baseline=synthetic_git_baseline
    )
    evaluator.prepare_instances()
    task = evaluator._task_set.tasks[0]  # type: ignore[union-attr]
    instance = EvalInstance(id=task.id, data=task.to_instance_data())
    evaluator._trial_settings[instance.id] = {
        "workdir": "/app",
        "image": "task-image:tag",
    }
    workspace = SimpleNamespace(container_id="container-1", working_dir="/app")
    return evaluator, task, instance, workspace


def _fake_result(*, run: dict, warnings: list[str] | None = None):
    history = {
        "messages": [{"role": "user", "content": "hi"}],
        "trajectories": [{"trajectory_id": "t1"}],
        "tools": [{"type": "function", "function": {"name": "bash"}}],
        "run": run,
        "harness": "claude-code",
        "harness_version": "2.1.331",
        "harness_install_version": "2.1.331",
        "harness_model": "claude-x",
        "upstream_model": "claude-x",
        "stats": {"requests": 3},
        "rollout_export": "rollout/task-a.attempt1.json",
    }
    return SimpleNamespace(
        history=history,
        warnings=warnings or [],
        history_path="attempts/task-a.attempt1.history.json.gz",
        streamlined_history_path=None,
        metrics=None,
        git_patch="diff --git a/x b/x\n",
    )


def test_harness_agent_phase_maps_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import benchmarks.harbor.run_infer_harnesses as module

    evaluator, task, instance, workspace = _phase_inputs(
        tmp_path, _base_commit_task_toml()
    )
    monkeypatch.setattr(
        module,
        "run_harness_instance",
        lambda *a, **k: _fake_result(
            run={"exit_code": 0, "timed_out": False, "duration_seconds": 4.5}
        ),
    )
    monkeypatch.setattr(
        module.DockerContainerWorkspace,
        "attach",
        staticmethod(lambda **kwargs: SimpleNamespace(host_alias="172.17.0.1")),
    )

    phase = evaluator._run_agent_phase(
        task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
    )
    assert phase.status == "completed"
    assert phase.error is None
    assert phase.duration_sec == 4.5
    assert phase.messages and phase.trajectories and phase.tools
    assert phase.history_extra["git_patch"].startswith("diff --git")
    assert phase.history_extra["harness"]["version"] == "2.1.331"
    assert phase.history_extra["harness"]["stats"] == {"requests": 3}


def test_harness_agent_phase_maps_timeout_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import benchmarks.harbor.run_infer_harnesses as module

    evaluator, task, instance, workspace = _phase_inputs(
        tmp_path, _base_commit_task_toml()
    )
    monkeypatch.setattr(
        module.DockerContainerWorkspace,
        "attach",
        staticmethod(lambda **kwargs: SimpleNamespace(host_alias="172.17.0.1")),
    )

    monkeypatch.setattr(
        module,
        "run_harness_instance",
        lambda *a, **k: _fake_result(
            run={"exit_code": 0, "timed_out": True, "duration_seconds": 60.0},
            warnings=["harness timed out after 60s"],
        ),
    )
    timeout_phase = evaluator._run_agent_phase(
        task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
    )
    assert timeout_phase.status == "timeout"
    assert "timed out" in (timeout_phase.error or "")

    monkeypatch.setattr(
        module,
        "run_harness_instance",
        lambda *a, **k: _fake_result(
            run={"exit_code": 2, "timed_out": False, "duration_seconds": 1.0}
        ),
    )
    error_phase = evaluator._run_agent_phase(
        task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
    )
    assert error_phase.status == "error"
    assert "code 2" in (error_phase.error or "")


def test_harness_parser_has_harness_args() -> None:
    parser = build_harbor_harness_parser()
    args = parser.parse_args(
        [
            "cfg.json",
            "--tasks-path",
            "/tmp/tasks",
            "--harness",
            "deepseek-harness",
            "--n-limit",
            "1",
        ]
    )
    assert args.harness == "deepseek-harness"
    assert args.tasks_path == "/tmp/tasks"
    assert args.workspace == "docker"
    assert args.harness_synthetic_git_baseline is False

    args = parser.parse_args(
        [
            "cfg.json",
            "--tasks-path",
            "/tmp/tasks",
            "--harness",
            "deepseek-harness",
            "--harness-synthetic-git-baseline",
        ]
    )
    assert args.harness_synthetic_git_baseline is True


def test_harness_network_hook_returns_manager_endpoint_and_cleans_up(
    tmp_path: Path, monkeypatch
) -> None:
    from ipaddress import ip_network

    import benchmarks.harbor.run_infer_harnesses as module
    from openhands.workspace.docker.network_policy import AllowedEndpoint

    dataset = tmp_path / "dataset"
    write_task(dataset, "task-a", task_toml=_base_commit_task_toml())
    evaluator = _harness_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    task = evaluator._task_set.tasks[0]  # type: ignore[union-attr]
    instance = EvalInstance(id=task.id, data=task.to_instance_data())

    class FakeManager:
        port = 43123
        stopped = 0

        def stop(self):
            self.stopped += 1

    manager = FakeManager()
    endpoint = AllowedEndpoint(
        destination=ip_network("172.17.0.1/32"), protocol="tcp", ports=(43123,)
    )
    monkeypatch.setattr(
        module,
        "prepare_rollout_manager",
        lambda **kwargs: (manager, "172.17.0.1"),
    )
    monkeypatch.setattr(module, "rollout_manager_endpoint", lambda host, port: endpoint)

    endpoints, hosts = evaluator._prepare_network_infrastructure(task, instance)
    assert endpoints == (endpoint,)
    assert hosts == {}
    evaluator._cleanup_network_infrastructure(instance)
    assert manager.stopped == 1


def test_harness_skips_provider_endpoint_egress(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    write_task(dataset, "task-a", task_toml=_base_commit_task_toml())
    evaluator = _harness_evaluation(tmp_path, dataset)
    assert evaluator._include_provider_egress() is False


def test_agent_phase_stops_manager_when_adapter_attachment_fails(
    tmp_path: Path, monkeypatch
) -> None:
    import benchmarks.harbor.run_infer_harnesses as module

    evaluator, task, instance, workspace = _phase_inputs(
        tmp_path, _base_commit_task_toml()
    )
    manager = SimpleNamespace(stopped=0)

    def stop():
        manager.stopped += 1

    manager.stop = stop
    evaluator._prepared_managers[instance.id] = (
        cast(Any, manager),
        "172.17.0.1",
    )

    def fail_attach(**kwargs):
        raise RuntimeError("adapter attach failed")

    monkeypatch.setattr(module.DockerContainerWorkspace, "attach", fail_attach)
    with pytest.raises(RuntimeError, match="adapter attach failed"):
        evaluator._run_agent_phase(task, cast(Any, workspace), instance, "/tmp/trial")

    assert manager.stopped == 1
    assert instance.id not in evaluator._prepared_managers


def test_public_prepare_workspace_ignores_manager_endpoint(
    tmp_path: Path, monkeypatch
) -> None:
    from ipaddress import ip_network

    import benchmarks.harbor.run_infer as base_module
    import benchmarks.harbor.run_infer_harnesses as module
    from openhands.workspace.docker.network_policy import AllowedEndpoint

    dataset = tmp_path / "dataset"
    write_task(dataset, "task-a", task_toml=_base_commit_task_toml())
    evaluator = _harness_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    task = evaluator._task_set.tasks[0]  # type: ignore[union-attr]
    instance = EvalInstance(id=task.id, data=task.to_instance_data())

    class FakeManager:
        port = 43123
        stopped = 0

        def stop(self):
            self.stopped += 1

    manager = FakeManager()
    endpoint = AllowedEndpoint(
        destination=ip_network("172.17.0.1/32"), protocol="tcp", ports=(43123,)
    )
    captured: dict[str, Any] = {}

    class FakeWorkspace:
        image_digest = "digest"
        working_dir = "/app"

        def execute_command(self, command, **kwargs):
            return SimpleNamespace(exit_code=0, stderr="", stdout="")

        def cleanup(self):
            pass

    def fake_workspace(**kwargs):
        captured.update(kwargs)
        return FakeWorkspace()

    monkeypatch.setattr(
        module, "prepare_rollout_manager", lambda **kwargs: (manager, "172.17.0.1")
    )
    monkeypatch.setattr(module, "rollout_manager_endpoint", lambda host, port: endpoint)
    monkeypatch.setattr(
        base_module,
        "resolve_task_image",
        lambda task, prefix, trial_dir: SimpleNamespace(
            reference="img", digest=None, built=False
        ),
    )
    monkeypatch.setattr(base_module, "image_workdir", lambda reference: "/app")
    monkeypatch.setattr(base_module, "HarborDockerWorkspace", fake_workspace)

    evaluator.prepare_workspace(instance)

    assert captured["network_policy"].mode == "public"
    assert captured["network_policy"].infrastructure_endpoints == ()
    assert instance.id in evaluator._prepared_managers
    evaluator._cleanup_network_infrastructure(instance)
    assert manager.stopped == 1


def test_harness_run_metadata_marks_baseline_policy_scope(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    write_task(
        dataset, "offline", task_toml=_base_commit_task_toml(agent_network="no-network")
    )
    evaluator = _harness_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    evaluator._write_run_metadata()
    metadata = json.loads(
        (tmp_path / "run" / "metadata.json").read_text(encoding="utf-8")
    )
    harbor = metadata["details"]["harbor"]
    assert harbor["network_policy_scope"] == "requested-baseline"
    assert harbor["network_policy_digest_scope"] == "requested-baseline"
    assert harbor["provider_egress_in_container"] is False


def test_prepare_workspace_records_effective_infrastructure_policy(
    tmp_path: Path, monkeypatch
) -> None:
    from ipaddress import ip_network

    import benchmarks.harbor.run_infer as base_module
    import benchmarks.harbor.run_infer_harnesses as module
    from openhands.workspace.docker.network_policy import AllowedEndpoint

    dataset = tmp_path / "dataset"
    write_task(
        dataset, "offline", task_toml=_base_commit_task_toml(agent_network="no-network")
    )
    evaluator = _harness_evaluation(tmp_path, dataset)
    evaluator.prepare_instances()
    task = evaluator._task_set.tasks[0]  # type: ignore[union-attr]
    instance = EvalInstance(id=task.id, data=task.to_instance_data())

    class FakeManager:
        port = 43123

        def stop(self):
            pass

    endpoint = AllowedEndpoint(
        destination=ip_network("172.17.0.1/32"), protocol="tcp", ports=(43123,)
    )
    captured: dict[str, Any] = {}

    class FakeWorkspace:
        image_digest = "digest"
        working_dir = "/app"

        def execute_command(self, command, **kwargs):
            return SimpleNamespace(exit_code=0, stderr="", stdout="")

        def cleanup(self):
            pass

    def fake_workspace(**kwargs):
        captured.update(kwargs)
        return FakeWorkspace()

    monkeypatch.setattr(
        module,
        "prepare_rollout_manager",
        lambda **kwargs: (FakeManager(), "172.17.0.1"),
    )
    monkeypatch.setattr(module, "rollout_manager_endpoint", lambda host, port: endpoint)
    monkeypatch.setattr(
        base_module,
        "resolve_task_image",
        lambda task, prefix, trial_dir: SimpleNamespace(
            reference="img", digest=None, built=False
        ),
    )
    monkeypatch.setattr(base_module, "image_workdir", lambda reference: "/app")
    monkeypatch.setattr(base_module, "HarborDockerWorkspace", fake_workspace)

    evaluator.prepare_workspace(instance)

    settings = evaluator._trial_settings[instance.id]
    assert settings["network_policy_mode"] == "no-network"
    assert settings["network_policy_scope"] == "applied"
    assert settings["network_infrastructure_endpoints"] == [
        endpoint.model_dump(mode="json")
    ]
    assert settings["network_extra_hosts_mapping"] == {}
    from openhands.workspace.docker.nftables_renderer import (
        policy_digest,
        render_rules,
    )

    assert settings["network_policy_digest"] == policy_digest(
        render_rules(captured["network_policy"])
    )


def test_prepare_workspace_interrupt_still_releases_workspace_and_manager(
    tmp_path: Path, monkeypatch
) -> None:
    from ipaddress import ip_network

    import benchmarks.harbor.run_infer as base_module
    import benchmarks.harbor.run_infer_harnesses as module
    from openhands.workspace.docker.network_policy import AllowedEndpoint

    dataset = tmp_path / "dataset"
    write_task(dataset, "task-a", task_toml=_base_commit_task_toml())
    evaluator = _harness_evaluation(tmp_path, dataset)
    evaluator.metadata = evaluator.metadata.model_copy(
        update={"env_setup_commands": ["interrupt-me"]}
    )
    evaluator.prepare_instances()
    task = evaluator._task_set.tasks[0]  # type: ignore[union-attr]
    instance = EvalInstance(id=task.id, data=task.to_instance_data())

    class FakeManager:
        port = 43123
        stopped = 0

        def stop(self):
            self.stopped += 1

    manager = FakeManager()
    endpoint = AllowedEndpoint(
        destination=ip_network("172.17.0.1/32"), protocol="tcp", ports=(43123,)
    )

    class FakeWorkspace:
        image_digest = "digest"
        working_dir = "/app"
        cleaned = 0

        def execute_command(self, command, **kwargs):
            raise KeyboardInterrupt

        def cleanup(self):
            self.cleaned += 1

    workspace = FakeWorkspace()
    monkeypatch.setattr(
        module, "prepare_rollout_manager", lambda **kwargs: (manager, "172.17.0.1")
    )
    monkeypatch.setattr(module, "rollout_manager_endpoint", lambda host, port: endpoint)
    monkeypatch.setattr(
        base_module,
        "resolve_task_image",
        lambda task, prefix, trial_dir: SimpleNamespace(
            reference="img", digest=None, built=False
        ),
    )
    monkeypatch.setattr(base_module, "image_workdir", lambda reference: "/app")
    monkeypatch.setattr(
        base_module, "HarborDockerWorkspace", lambda **kwargs: workspace
    )

    with pytest.raises(KeyboardInterrupt):
        evaluator.prepare_workspace(instance)

    assert workspace.cleaned == 1
    assert manager.stopped == 1


def test_harness_agent_phase_resolves_runtime_base_commit(
    tmp_path: Path, monkeypatch
) -> None:
    import benchmarks.harbor.run_infer_harnesses as module

    task_toml = (
        'schema_version = "1.3"\n\n'
        '[agent]\nnetwork_mode = "public"\n\n'
        '[environment]\ndocker_image = "img"\n'
    )
    evaluator, task, instance, workspace = _phase_inputs(tmp_path, task_toml)
    assert task_base_commit(task) is None

    def fake_execute(command, **kwargs):
        if "--show-toplevel" in command:
            return SimpleNamespace(exit_code=0, stdout="/app", stderr="")
        return SimpleNamespace(exit_code=0, stdout="abc123\n", stderr="")

    workspace.execute_command = fake_execute
    captured: dict[str, Any] = {}

    def fake_run(request, **kwargs):
        captured["base_commit"] = request.base_commit
        captured["repo_path"] = request.repo_path
        return _fake_result(
            run={"exit_code": 0, "timed_out": False, "duration_seconds": 1.0}
        )

    monkeypatch.setattr(module, "run_harness_instance", fake_run)
    monkeypatch.setattr(
        module.DockerContainerWorkspace,
        "attach",
        staticmethod(lambda **kwargs: SimpleNamespace(host_alias="172.17.0.1")),
    )

    phase = evaluator._run_agent_phase(
        task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
    )
    assert phase.status == "completed"
    assert captured["base_commit"] == "abc123"
    assert captured["repo_path"] == "/app"


def test_harness_agent_phase_synthesizes_git_baseline_with_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import benchmarks.harbor.run_infer_harnesses as module

    evaluator, task, instance, workspace = _phase_inputs(
        tmp_path, _gitless_task_toml(), synthetic_git_baseline=True
    )
    assert task_base_commit(task) is None
    commands: list[str] = []
    cwds: list[str | None] = []

    def fake_execute(command, **kwargs):
        commands.append(command)
        cwds.append(kwargs.get("cwd"))
        if "--show-toplevel" in command:
            return SimpleNamespace(
                exit_code=1, stdout="", stderr="fatal: not a git repository"
            )
        return SimpleNamespace(exit_code=0, stdout="deadbeefcafe\n", stderr="")

    workspace.execute_command = fake_execute
    captured: dict[str, Any] = {}

    def fake_run(request, **kwargs):
        captured["base_commit"] = request.base_commit
        captured["repo_path"] = request.repo_path
        return _fake_result(
            run={"exit_code": 0, "timed_out": False, "duration_seconds": 1.0}
        )

    monkeypatch.setattr(module, "run_harness_instance", fake_run)
    monkeypatch.setattr(
        module.DockerContainerWorkspace,
        "attach",
        staticmethod(lambda **kwargs: SimpleNamespace(host_alias="172.17.0.1")),
    )

    phase = evaluator._run_agent_phase(
        task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
    )
    assert phase.status == "completed"
    assert captured["base_commit"] == "deadbeefcafe"
    assert captured["repo_path"] == "/app"
    synthesis = [
        index for index, command in enumerate(commands) if "git init" in command
    ]
    assert len(synthesis) == 1
    assert "git add -A" in commands[synthesis[0]]
    assert cwds[synthesis[0]] == "/app"


def test_harness_agent_phase_gitless_error_hints_synthetic_flag(
    tmp_path: Path,
) -> None:
    evaluator, task, instance, workspace = _phase_inputs(tmp_path, _gitless_task_toml())

    def fake_execute(command, **kwargs):
        return SimpleNamespace(
            exit_code=1, stdout="", stderr="fatal: not a git repository"
        )

    workspace.execute_command = fake_execute
    with pytest.raises(HarborTaskError, match="--harness-synthetic-git-baseline"):
        evaluator._run_agent_phase(
            task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
        )


def test_harness_synthetic_git_baseline_failure_is_reported(
    tmp_path: Path,
) -> None:
    evaluator, task, instance, workspace = _phase_inputs(
        tmp_path, _gitless_task_toml(), synthetic_git_baseline=True
    )

    def fake_execute(command, **kwargs):
        if "--show-toplevel" in command:
            return SimpleNamespace(exit_code=1, stdout="", stderr="")
        return SimpleNamespace(
            exit_code=1, stdout="", stderr="fatal: could not create commit"
        )

    workspace.execute_command = fake_execute
    with pytest.raises(HarborTaskError, match="creating a synthetic baseline"):
        evaluator._run_agent_phase(
            task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
        )


def test_harness_synthetic_git_baseline_refuses_filesystem_root(
    tmp_path: Path,
) -> None:
    evaluator, task, instance, workspace = _phase_inputs(
        tmp_path, _gitless_task_toml(), synthetic_git_baseline=True
    )
    evaluator._trial_settings[instance.id]["workdir"] = "/"
    commands: list[str] = []

    def fake_execute(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(exit_code=1, stdout="", stderr="")

    workspace.execute_command = fake_execute
    with pytest.raises(
        HarborTaskError, match="refusing to create a synthetic baseline"
    ):
        evaluator._run_agent_phase(
            task, cast(RemoteWorkspace, workspace), instance, "/tmp/trial"
        )
    assert all("git init" not in command for command in commands)
