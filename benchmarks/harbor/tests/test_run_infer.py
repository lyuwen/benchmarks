"""Lifecycle, manifest, resume, and trial-layout tests for ``harbor-infer``.

No Docker or LLM calls: the evaluation object is exercised through its
``prepare_instances`` / ``_write_run_metadata`` / ``_begin_trial`` helpers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from benchmarks.harbor.run_infer import (
    AGENT_STATUS_TIMEOUT,
    GIT_FINALIZE,
    HarborEvaluation,
    _relative_to_run_dir,
    _stop_agent_execution,
    agent_tools,
    build_agent_instruction,
    build_parser,
    dev_sdk_bind_volumes,
    effective_terminal_type,
    finalize_git_worktree,
    max_iterations_reached,
    record_baseline_untracked,
    task_from_instance_data,
)
from benchmarks.harbor.task import (
    HarborTaskError,
    HarborTaskSet,
    TaskLoadError,
    load_tasks,
)
from benchmarks.harbor.tests.conftest import write_task
from benchmarks.utils.models import EvalMetadata
from openhands.sdk import LLM
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.critic import PassCritic


def _metadata(output_dir: Path) -> EvalMetadata:
    return EvalMetadata(
        llm=LLM(model="gpt-4o-mini", api_key="test-key", usage_id="harbor-test"),
        dataset="unit-test",
        dataset_split="test",
        max_iterations=5,
        eval_output_dir=str(output_dir),
        details=None,
        prompt_path=None,
        eval_limit=0,
        env_setup_commands=[],
        max_attempts=1,
        critic=PassCritic(),
        selected_instances_file=None,
        max_retries=0,
        workspace_type="docker",
    )


def _evaluation(
    output_dir: Path,
    tasks_path: Path,
    *,
    verifier_enabled: bool = True,
    agent_timeout_override: float | None = None,
    verifier_timeout_override: float | None = None,
    allow_shared_verifier_network_mismatch: bool = False,
) -> HarborEvaluation:
    return HarborEvaluation(
        metadata=_metadata(output_dir),
        num_workers=1,
        tasks_path=str(tasks_path),
        docker_image_prefix=None,
        agent_plugin_image="openhands/agent-plugin",
        verifier_enabled=verifier_enabled,
        allow_shared_verifier_network_mismatch=(allow_shared_verifier_network_mismatch),
        primary_reward_key="reward",
        workspace_memory_limit="14g",
        agent_timeout_override=agent_timeout_override,
        verifier_timeout_override=verifier_timeout_override,
        detach_docker_logs=False,
    )


def _make_tasks(root: Path) -> Path:
    write_task(root, "task-a")
    write_task(root, "task-b")
    return root


def test_prepare_instances_and_run_metadata(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    output_dir = tmp_path / "run"
    evaluator = _evaluation(output_dir, tasks_path)

    instances = evaluator.prepare_instances()
    assert [instance.id for instance in instances] == ["task-a", "task-b"]
    assert instances[0].data["relative_path"] == "task-a"
    assert instances[0].data["config"]["environment"]["docker_image"] == (
        "example/task:latest"
    )
    # Preparing twice is cached.
    assert evaluator.prepare_instances() == instances

    evaluator._write_run_metadata()

    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    harbor = metadata["details"]["harbor"]
    assert harbor["reference_version"] == "0.9.0"
    assert harbor["task_count"] == 2
    assert harbor["manifest_file"] == "harbor_tasks.json"
    assert harbor["manifest_hash"]
    assert harbor["run_settings_hash"]
    assert harbor["run_settings"]["workspace_backend"] == "docker"

    manifest = json.loads(
        (output_dir / "harbor_tasks.json").read_text(encoding="utf-8")
    )
    assert manifest["task_count"] == 2
    assert [entry["id"] for entry in manifest["tasks"]] == ["task-a", "task-b"]
    assert all(len(entry["fingerprint"]) == 64 for entry in manifest["tasks"])


def test_resume_same_inputs_allowed(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    output_dir = tmp_path / "run"

    _evaluation(output_dir, tasks_path)._write_run_metadata()
    _evaluation(output_dir, tasks_path)._write_run_metadata()


def test_resume_rejects_changed_task_content(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    output_dir = tmp_path / "run"
    _evaluation(output_dir, tasks_path)._write_run_metadata()

    (tasks_path / "task-a" / "instruction.md").write_text(
        "A completely different instruction.", encoding="utf-8"
    )
    changed = _evaluation(output_dir, tasks_path)
    with pytest.raises(HarborTaskError, match="Task set/content changed"):
        changed._write_run_metadata()


def test_resume_rejects_changed_run_settings(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    output_dir = tmp_path / "run"
    _evaluation(output_dir, tasks_path)._write_run_metadata()

    changed = _evaluation(output_dir, tasks_path, verifier_enabled=False)
    with pytest.raises(HarborTaskError, match="run settings changed"):
        changed._write_run_metadata()


def test_resume_rejects_added_task(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    output_dir = tmp_path / "run"
    _evaluation(output_dir, tasks_path)._write_run_metadata()

    write_task(tasks_path, "task-c")
    changed = _evaluation(output_dir, tasks_path)
    with pytest.raises(HarborTaskError, match="Task set/content changed"):
        changed._write_run_metadata()


def test_begin_trial_layout(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    output_dir = tmp_path / "run"
    evaluator = _evaluation(output_dir, tasks_path)
    instances = evaluator.prepare_instances()
    evaluator.current_attempt = 2

    trial_dir = Path(evaluator._begin_trial(instances[0]))

    parts = trial_dir.relative_to(output_dir).parts
    assert parts[:2] == ("trials", "task-a")
    assert parts[2] == "attempt-2"
    assert len(parts) == 4
    assert (trial_dir / "verifier").is_dir()
    assert (trial_dir / "artifacts").is_dir()
    record = json.loads((trial_dir / "trial.json").read_text(encoding="utf-8"))
    assert record["instance_id"] == "task-a"
    assert record["attempt"] == 2
    assert record["execution_id"] == parts[3]
    assert record["fingerprint"]
    assert evaluator._active_trial_dirs["task-a"] == str(trial_dir)


def test_task_from_instance_data_roundtrip(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    task = load_tasks(tasks_path).tasks[0]
    rebuilt = task_from_instance_data(task.to_instance_data())
    assert rebuilt.id == task.id
    assert rebuilt.relative_path == task.relative_path
    assert rebuilt.instruction == task.instruction
    assert rebuilt.fingerprint == task.fingerprint
    assert rebuilt.config.model_dump() == task.config.model_dump()


def test_setup_commands_are_propagated_to_metadata(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    output_dir = tmp_path / "run"
    evaluator = _evaluation(output_dir, tasks_path)
    evaluator.metadata.env_setup_commands = ["export A=1"]
    evaluator.prepare_instances()
    evaluator._write_run_metadata()
    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["env_setup_commands"] == ["export A=1"]


def test_timeout_overrides(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    task = load_tasks(tasks_path).tasks[0]
    assert task.config.agent.timeout_sec == 60.0
    assert task.config.verifier.timeout_sec == 60.0

    evaluator = _evaluation(
        tmp_path / "run",
        tasks_path,
        agent_timeout_override=5.0,
        verifier_timeout_override=7.0,
    )
    assert evaluator._agent_timeout(task) == 5.0
    assert evaluator._verifier_timeout(task) == 7.0
    assert evaluator._agent_timeout.__self__ is evaluator


def test_relative_to_run_dir() -> None:
    assert _relative_to_run_dir("/tmp/run/trials/a", "/tmp/run") == "trials/a"
    assert _relative_to_run_dir("/elsewhere/x", "/tmp/run") == "/elsewhere/x"


class _FakeState:
    def __init__(self, status: ConversationExecutionStatus) -> None:
        self.execution_status = status


class _FakeConversation:
    def __init__(self, status: ConversationExecutionStatus) -> None:
        self.state = _FakeState(status)
        self.paused = False

    def pause(self) -> None:
        self.paused = True


def test_stop_agent_execution_returns_on_terminal_state() -> None:
    conversation = _FakeConversation(ConversationExecutionStatus.PAUSED)
    started = time.monotonic()
    _stop_agent_execution(conversation)  # type: ignore[arg-type]
    assert time.monotonic() - started < 5
    assert conversation.paused


def test_agent_status_constants() -> None:
    assert AGENT_STATUS_TIMEOUT == "timeout"


def test_load_tasks_can_be_empty_after_selection(tmp_path: Path) -> None:
    tasks_path = _make_tasks(tmp_path / "dataset")
    selection = tmp_path / "select.txt"
    selection.write_text("", encoding="utf-8")
    task_set = load_tasks(tasks_path, selected_instances_file=str(selection))
    assert isinstance(task_set, HarborTaskSet)
    assert task_set.tasks == []


def test_missing_tasks_path(tmp_path: Path) -> None:
    with pytest.raises(TaskLoadError):
        load_tasks(tmp_path / "does-not-exist")


# ---------------------------------------------------------------------------
# CLI preflight
# ---------------------------------------------------------------------------


def _cli_args(**overrides: object) -> "object":
    from types import SimpleNamespace

    values: dict[str, object] = {
        "workspace": "docker",
        "max_attempts": 1,
        "critic": "pass",
        "max_retries": 0,
        "tasks_path": "/tmp",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_validate_cli_rejects_unsupported_workspace() -> None:
    from benchmarks.harbor.run_infer import _validate_cli

    with pytest.raises(SystemExit, match="local Docker backend"):
        _validate_cli(_cli_args(workspace="flex"))


def test_validate_cli_rejects_multiple_attempts() -> None:
    from benchmarks.harbor.run_infer import _validate_cli

    with pytest.raises(SystemExit, match="max-attempts 1"):
        _validate_cli(_cli_args(max_attempts=3))


def test_validate_cli_rejects_non_pass_critic() -> None:
    from benchmarks.harbor.run_infer import _validate_cli

    with pytest.raises(SystemExit, match="pass"):
        _validate_cli(_cli_args(critic="finish_with_patch"))


def test_validate_cli_rejects_missing_tasks_path() -> None:
    from benchmarks.harbor.run_infer import _validate_cli

    with pytest.raises(SystemExit, match="tasks-path"):
        _validate_cli(_cli_args(tasks_path="/definitely/not/a/dir"))


def test_validate_cli_accepts_supported_defaults(tmp_path: Path) -> None:
    from benchmarks.harbor.run_infer import _validate_cli

    _validate_cli(_cli_args(tasks_path=str(tmp_path)))


def test_build_parser_defaults() -> None:
    from benchmarks.harbor.run_infer import build_parser

    args = build_parser().parse_args(["cfg.json", "--tasks-path", "/tmp/tasks"])
    assert args.dataset is None
    assert args.workspace == "docker"
    assert args.max_attempts == 1
    assert args.max_retries == 0
    assert not hasattr(args, "verifier_enabled")  # derived from --skip-verifier
    assert args.skip_verifier is False
    assert args.primary_reward_key == "reward"


def test_build_parser_accepts_harbor_options() -> None:
    from benchmarks.harbor.run_infer import build_parser

    args = build_parser().parse_args(
        [
            "cfg.json",
            "--tasks-path",
            "/tmp/tasks",
            "--docker-image-prefix",
            "mirror.example.org",
            "--agent-plugin-image",
            "plugin:latest",
            "--skip-verifier",
            "--primary-reward-key",
            "f2p",
            "--agent-timeout",
            "12",
            "--verifier-timeout",
            "34",
        ]
    )
    assert args.docker_image_prefix == "mirror.example.org"
    assert args.agent_plugin_image == "plugin:latest"
    assert args.skip_verifier is True
    assert args.primary_reward_key == "f2p"
    assert args.agent_timeout == 12.0
    assert args.verifier_timeout == 34.0


# ---------------------------------------------------------------------------
# Capability preflight
# ---------------------------------------------------------------------------


def test_capabilities_allow_separate_verifier(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    write_task(
        dataset,
        "separate",
        task_toml=(
            'schema_version = "1.3"\n\n'
            '[verifier]\nenvironment_mode = "separate"\n\n'
            '[environment]\ndocker_image = "img"\n'
        ),
    )
    evaluator = _evaluation(tmp_path / "run", dataset)
    evaluator.prepare_instances()
    evaluator._validate_task_capabilities()


def test_capabilities_allow_no_network_agent(tmp_path: Path) -> None:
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
    evaluator = _evaluation(tmp_path / "run", dataset)
    evaluator.prepare_instances()
    evaluator._validate_task_capabilities()


def test_capabilities_reject_conflicting_env_network_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    monkeypatch.setenv("OH_NETWORK_MODE", "public")
    evaluator = _evaluation(tmp_path / "run", dataset)
    evaluator.prepare_instances()
    with pytest.raises(HarborTaskError, match="unsupported agent network"):
        evaluator._validate_task_capabilities()


def test_resolved_network_policy_per_mode(tmp_path: Path) -> None:
    from benchmarks.harbor.run_infer import resolve_task_network_policy

    dataset = tmp_path / "dataset"
    write_task(dataset, "public")
    public_task = load_tasks(dataset).tasks[0]
    policy, mode, digest, extra_hosts, effective_mode = resolve_task_network_policy(
        public_task
    )
    assert mode == "public"
    assert effective_mode == "public"
    assert policy.requires_sidecar is False
    assert digest is None
    assert extra_hosts == {}

    offline_root = tmp_path / "offline"
    write_task(
        offline_root,
        "offline",
        task_toml=(
            'schema_version = "1.3"\n\n'
            '[agent]\nnetwork_mode = "no-network"\n\n'
            '[environment]\ndocker_image = "img"\n'
        ),
    )
    offline_task = load_tasks(offline_root).tasks[0]
    policy, mode, digest, extra_hosts, effective_mode = resolve_task_network_policy(
        offline_task
    )
    assert mode == "no-network"
    assert effective_mode == "no-network"
    assert policy.requires_sidecar is True
    assert digest is not None
    assert extra_hosts == {}

    # A public model endpoint is added as a harness-managed allowlist entry so
    # the in-container agent server can still reach it under no-network.
    (
        policy,
        mode,
        digest,
        extra_hosts,
        effective_mode,
    ) = resolve_task_network_policy(offline_task, "https://203.0.113.10:8443/v1")
    assert mode == "no-network"
    assert effective_mode == "no-network"
    assert [endpoint.ports for endpoint in policy.infrastructure_endpoints] == [(8443,)]
    assert policy.allowed_endpoints == ()
    assert digest is not None

    # A model endpoint already in the internal 10.0.0.0/8 baseline needs no
    # rule exception.
    policy, mode, digest, extra_hosts, effective_mode = resolve_task_network_policy(
        offline_task, "http://10.1.2.3:8000/v1"
    )
    assert effective_mode == "no-network"
    assert policy.allowed_endpoints == ()
    assert policy.infrastructure_endpoints == ()


def test_capabilities_reject_shared_verifier_network_mismatch(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    write_task(
        dataset,
        "mismatch",
        task_toml=(
            'schema_version = "1.3"\n\n'
            '[verifier]\nnetwork_mode = "no-network"\n\n'
            '[environment]\ndocker_image = "img"\n'
        ),
    )
    evaluator = _evaluation(tmp_path / "run", dataset)
    evaluator.prepare_instances()
    with pytest.raises(HarborTaskError, match="shared verifier requires network_mode"):
        evaluator._validate_task_capabilities()


def test_llm_egress_config_for_public_and_internal_endpoints() -> None:
    from benchmarks.harbor.run_infer import _llm_egress_config

    endpoints, extra_hosts = _llm_egress_config("https://203.0.113.10:8443/v1")
    assert len(endpoints) == 1
    assert endpoints[0].protocol == "tcp"
    assert endpoints[0].ports == (8443,)
    assert extra_hosts == {}

    assert _llm_egress_config("http://10.1.2.3:8000/v1") == ((), {})
    assert _llm_egress_config(None) == ((), {})
    assert _llm_egress_config("not-a-url") == ((), {})


def test_llm_egress_config_pins_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.harbor import run_infer

    def fake_getaddrinfo(*args, **kwargs):  # noqa: ANN002, ANN003
        return [(2, 1, 6, "", ("203.0.113.10", 443))]

    monkeypatch.setattr(run_infer.socket, "getaddrinfo", fake_getaddrinfo)
    endpoints, extra_hosts = run_infer._llm_egress_config("https://api.example.test/v1")
    assert [endpoint.ports for endpoint in endpoints] == [(443,)]
    assert extra_hosts == {"api.example.test": "203.0.113.10"}


def test_capabilities_allow_shared_verifier_network_mismatch_opt_in(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    write_task(
        dataset,
        "mismatch",
        task_toml=(
            'schema_version = "1.3"\n\n'
            '[verifier]\nnetwork_mode = "public"\n\n'
            '[agent]\nnetwork_mode = "no-network"\n\n'
            '[environment]\ndocker_image = "img"\n'
        ),
    )
    evaluator = _evaluation(
        tmp_path / "run",
        dataset,
        allow_shared_verifier_network_mismatch=True,
    )
    evaluator.prepare_instances()
    evaluator._validate_task_capabilities()


def test_openhands_only_flags_are_registered() -> None:
    args = build_parser().parse_args(
        [
            "cfg.json",
            "--tasks-path",
            "/tmp/tasks",
            "--use-legacy-tools",
            "--smart-fake-user",
            "--bind-dev-sdk",
        ]
    )
    assert args.use_legacy_tools is True
    assert args.smart_fake_user is True
    assert args.bind_dev_sdk is True


def test_dev_sdk_bind_volumes_map_vendored_modules() -> None:
    volumes = dev_sdk_bind_volumes()
    assert len(volumes) == 4
    targets = {volume.rsplit(":", 2)[1] for volume in volumes}
    assert targets == {
        "/agent-server/.venv/lib/python3.12/site-packages/openhands/tools",
        "/agent-server/.venv/lib/python3.12/site-packages/openhands/sdk",
        "/agent-server/.venv/lib/python3.12/site-packages/openhands/agent_server",
        "/agent-server/.venv/lib/python3.12/site-packages/openhands/workspace",
    }
    assert all(volume.endswith(":ro") for volume in volumes)
    assert all(volume.startswith("/") for volume in volumes)


def test_terminal_type_switch_forces_subprocess_backend() -> None:
    from openhands.tools.terminal import TerminalTool

    tools = agent_tools(terminal_type="subprocess")
    terminal = next(tool for tool in tools if tool.name == TerminalTool.name)
    assert terminal.params["terminal_type"] == "subprocess"
    # Other tools keep their (default) parameters.
    others = [tool for tool in tools if tool.name != TerminalTool.name]
    assert others and all(tool.params == {} for tool in others)

    auto = agent_tools(terminal_type="auto")
    auto_terminal = next(tool for tool in auto if tool.name == TerminalTool.name)
    assert "terminal_type" not in auto_terminal.params


def test_terminal_type_switch_applies_to_legacy_execute_bash() -> None:
    from openhands.tools.preset.legacy import ExecuteBashTool

    tools = agent_tools(use_legacy_tools=True, terminal_type="subprocess")
    execute = next(tool for tool in tools if tool.name == ExecuteBashTool.name)
    assert execute.params["terminal_type"] == "subprocess"
    others = [tool for tool in tools if tool.name != ExecuteBashTool.name]
    assert others and all(tool.params == {} for tool in others)


def test_terminal_type_flag_registered() -> None:
    args = build_parser().parse_args(
        ["cfg.json", "--tasks-path", "/tmp/tasks", "--terminal-type", "subprocess"]
    )
    assert args.terminal_type == "subprocess"


def test_musl_agent_plugin_flag_registered() -> None:
    args = build_parser().parse_args(
        [
            "cfg.json",
            "--tasks-path",
            "/tmp/tasks",
            "--agent-plugin-image-musl",
            "registry/agent-plugin:musl",
        ]
    )
    assert args.agent_plugin_image_musl == "registry/agent-plugin:musl"


def test_effective_terminal_type_avoids_tmux_on_musl_plugin() -> None:
    # The musl plugin's tmux can be partially broken on older task images; auto
    # must fall back to the PTY backend that the agent server can always start.
    assert effective_terminal_type("auto", musl_plugin=True) == "subprocess"
    assert effective_terminal_type("auto", musl_plugin=False) == "auto"
    assert effective_terminal_type("tmux", musl_plugin=True) == "tmux"
    assert effective_terminal_type("subprocess", musl_plugin=True) == "subprocess"


class _FakeCommandResult:
    def __init__(self, exit_code: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr


class _FakeFinalizeWorkspace:
    def __init__(self) -> None:
        self.commands: list[tuple[str, str | None]] = []

    def execute_command(self, command: str, *, cwd: str | None = None):
        self.commands.append((command, cwd))
        if command == GIT_FINALIZE:
            return _FakeCommandResult(0, "committed", "")
        return _FakeCommandResult(0, "## main\n M file.py", "")


def test_build_agent_instruction_includes_commit_and_finish() -> None:
    from types import SimpleNamespace

    task = SimpleNamespace(
        instruction="Fix the bug",
        config=SimpleNamespace(metadata={"base_commit": "abc123"}),
    )
    instruction = build_agent_instruction(task)  # type: ignore[arg-type]
    assert instruction.startswith("Fix the bug")
    assert "commit your work" in instruction.lower()
    assert "call the finish tool" in instruction.lower()

    no_base = SimpleNamespace(
        instruction="Fix the bug", config=SimpleNamespace(metadata={})
    )
    instruction = build_agent_instruction(no_base)  # type: ignore[arg-type]
    assert "commit your work" not in instruction.lower()
    assert "call the finish tool" in instruction.lower()


def test_finalize_git_worktree_commits_and_dumps_status(tmp_path) -> None:
    workspace = _FakeFinalizeWorkspace()
    result = finalize_git_worktree(workspace, "/repo", tmp_path)  # type: ignore[arg-type]
    assert result["status"] == "finalized"
    assert workspace.commands[0] == (GIT_FINALIZE, "/repo")
    status_file = tmp_path / "git-status.txt"
    assert status_file.is_file()
    assert "=== git status ===" in status_file.read_text()
    assert "## main" in status_file.read_text()
    assert result["status_path"] == str(status_file)


def test_max_iterations_reached_detects_error_event() -> None:
    from types import SimpleNamespace

    assert max_iterations_reached([SimpleNamespace(code="MaxIterationsReached")])
    assert not max_iterations_reached([SimpleNamespace(code="OtherError")])


class _FakeBaselineWorkspace:
    def __init__(self, untracked: str = "go.tar.gz\0sub/build.o\0") -> None:
        self.untracked = untracked
        self.commands: list[str] = []

    def execute_command(self, command: str, *, cwd: str | None = None):
        self.commands.append(command)
        if "git ls-files --others --exclude-standard -z" in command:
            if ">" in command:
                return _FakeCommandResult(0, "", "")
            return _FakeCommandResult(0, self.untracked, "")
        return _FakeCommandResult(0, "", "")


def test_record_baseline_untracked_records_and_writes_manifest() -> None:
    workspace = _FakeBaselineWorkspace()
    files = record_baseline_untracked(workspace, "/repo")  # type: ignore[arg-type]
    assert files == {"go.tar.gz", "sub/build.o"}
    assert any(
        "> /tmp/harbor-baseline-untracked.bin" in cmd for cmd in workspace.commands
    )


def test_finalize_git_worktree_excludes_baseline_untracked(tmp_path) -> None:
    workspace = _FakeFinalizeWorkspace()
    result = finalize_git_worktree(  # type: ignore[arg-type]
        workspace, "/repo", tmp_path, baseline_untracked={"go.tar.gz"}
    )
    finalize_command = workspace.commands[0][0]
    assert finalize_command != GIT_FINALIZE
    assert "xargs -0 git reset" in finalize_command
    assert "/tmp/harbor-baseline-untracked.bin" in finalize_command
    assert result["baseline_untracked"] == ["go.tar.gz"]


def test_build_agent_instruction_can_be_disabled() -> None:
    from types import SimpleNamespace

    task = SimpleNamespace(
        instruction="Fix the bug",
        config=SimpleNamespace(metadata={"base_commit": "abc123"}),
    )
    assert (
        build_agent_instruction(task, include_instructions=False)  # type: ignore[arg-type]
        == "Fix the bug"
    )


def test_include_finalize_instructions_flag_registered() -> None:
    default = build_parser().parse_args(["cfg.json", "--tasks-path", "/tmp/tasks"])
    assert default.include_finalize_instructions is False
    args = build_parser().parse_args(
        ["cfg.json", "--tasks-path", "/tmp/tasks", "--include-finalize-instructions"]
    )
    assert args.include_finalize_instructions is True


def test_llm_egress_config_pins_internal_hostname(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from benchmarks.harbor import run_infer

    def fake_getaddrinfo(*args, **kwargs):  # noqa: ANN002, ANN003
        return [(2, 1, 6, "", ("10.1.2.3", 443))]

    monkeypatch.setattr(run_infer.socket, "getaddrinfo", fake_getaddrinfo)
    endpoints, extra_hosts = run_infer._llm_egress_config(
        "https://internal.example.test/v1"
    )
    # Routing is covered by the 10/8 baseline, but the sidecar drops DNS so the
    # hostname still needs an /etc/hosts mapping.
    assert endpoints == ()
    assert extra_hosts == {"internal.example.test": "10.1.2.3"}


def test_external_provider_keeps_no_network_mode_with_infrastructure_exception(
    tmp_path: Path,
) -> None:
    from benchmarks.harbor.run_infer import resolve_task_network_policy

    root = tmp_path / "offline"
    write_task(
        root,
        "offline",
        task_toml=(
            'schema_version = "1.3"\n\n'
            '[agent]\nnetwork_mode = "no-network"\n\n'
            '[environment]\ndocker_image = "img"\n'
        ),
    )
    task = load_tasks(root).tasks[0]
    policy, mode, _digest, _extra_hosts, effective_mode = resolve_task_network_policy(
        task, "https://203.0.113.10:8443/v1"
    )
    assert mode == "no-network"
    assert effective_mode == "no-network"
    assert [endpoint.ports for endpoint in policy.infrastructure_endpoints] == [(8443,)]


def test_no_network_policy_can_skip_provider_endpoint_for_harness(
    tmp_path: Path,
) -> None:
    from ipaddress import ip_network

    from benchmarks.harbor.run_infer import resolve_task_network_policy
    from openhands.workspace.docker.network_policy import AllowedEndpoint

    root = tmp_path / "offline"
    write_task(
        root,
        "offline",
        task_toml=(
            'schema_version = "1.3"\n\n'
            '[agent]\nnetwork_mode = "no-network"\n\n'
            '[environment]\ndocker_image = "img"\n'
        ),
    )
    task = load_tasks(root).tasks[0]
    manager_endpoint = AllowedEndpoint(
        destination=ip_network("172.17.0.1/32"),
        protocol="tcp",
        ports=(43123,),
        description="harness-rollout-manager",
    )
    policy, mode, _digest, extra_hosts, effective_mode = resolve_task_network_policy(
        task,
        "https://203.0.113.10:8443/v1",
        (manager_endpoint,),
        include_provider_egress=False,
    )
    assert mode == "no-network"
    assert effective_mode == "no-network"
    assert policy.infrastructure_endpoints == (manager_endpoint,)
    assert extra_hosts == {}


def test_public_mode_ignores_runtime_infrastructure_endpoint(tmp_path: Path) -> None:
    from ipaddress import ip_network

    from benchmarks.harbor.run_infer import resolve_task_network_policy
    from openhands.workspace.docker.network_policy import AllowedEndpoint

    dataset = tmp_path / "dataset"
    write_task(dataset, "public")
    task = load_tasks(dataset).tasks[0]
    endpoint = AllowedEndpoint(
        destination=ip_network("172.17.0.1/32"),
        protocol="tcp",
        ports=(43123,),
    )
    policy, mode, digest, extra_hosts, effective_mode = resolve_task_network_policy(
        task,
        None,
        (endpoint,),
        include_provider_egress=False,
    )
    # Public mode stays unrestricted and valid even though the harness has a
    # runtime manager endpoint; it must not be recorded as a firewall rule.
    assert mode == "public"
    assert effective_mode == "public"
    assert policy.mode == "public"
    assert policy.infrastructure_endpoints == ()
    assert digest is None
    assert extra_hosts == {}
