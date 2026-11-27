"""Separate-verifier sandbox orchestration tests (no Docker required).

The real sandbox class is exercised only by Docker integration tests (which are
opt-in); these tests inject a fake sandbox/image resolver to validate the
orchestration contract: image selection, binds, tests upload vs baked tests,
collect/artifact handoff, timeout/error classification, and cleanup.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.harbor.judge import (
    STATUS_SCORED,
    STATUS_UNSCORED,
    STATUS_VERIFIER_ERROR,
    STATUS_VERIFIER_TIMEOUT,
    run_separate_verifier,
)
from benchmarks.harbor.task import HarborTask, load_tasks
from benchmarks.harbor.tests.conftest import TaskFactory, write_task
from benchmarks.harbor.verifier_sandbox import VerifierImage
from benchmarks.harbor.workspace import ExecOutcome


SEPARATE_TASK_TOML = """\
schema_version = "1.3"

[verifier]
environment_mode = "separate"
network_mode = "no-network"
timeout_sec = 300.0
[verifier.env]
VERIFIER_FLAG = "one"

[verifier.environment]
cpus = 2
memory_mb = 4096

[environment]
docker_image = "public.ecr.aws/x/base:tag"
"""


class FakeSandbox:
    """In-memory stand-in for :class:`HarborVerifierSandbox`."""

    def __init__(
        self,
        *,
        image: VerifierImage,
        task: HarborTask,
        network_mode: str,
        binds: list[tuple[str, str]],
        env: dict[str, str],
        reward_files: dict[str, bytes] | None = None,
        exec_result: ExecOutcome | None = None,
        has_baked_tests: bool = True,
    ) -> None:
        self.image = image
        self.task = task
        self.network_mode = network_mode
        self.binds = list(binds)
        self.env = dict(env)
        self.reward_files = (
            reward_files
            if reward_files is not None
            else {"/logs/verifier/reward.txt": b"1\n"}
        )
        self.exec_result = exec_result
        self.has_baked_tests = has_baked_tests
        self.started = False
        self.cleaned = False
        self.exec_calls: list[dict[str, Any]] = []
        self.uploads: list[tuple[str, str]] = []
        self.uploaded_files: list[tuple[str, str]] = []
        self.ensure_dirs: list[str] = []
        self._container_id: str | None = None

    @property
    def container_id(self) -> str | None:
        return self._container_id

    @property
    def image_digest(self) -> str | None:
        return self.image.digest

    def _host_path(self, container_path: str) -> Path:
        mapping = {container: host for host, container in self.binds}
        return Path(mapping[container_path])

    def start(self) -> None:
        self.started = True
        self._container_id = "fake-verifier-container"

    def cleanup(self) -> None:
        self.cleaned = True
        self._container_id = None

    def docker_exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | int | None = None,
        timeout: float | None = None,
        kill_pattern: str | None = None,
    ) -> ExecOutcome:
        self.exec_calls.append(
            {
                "command": command,
                "cwd": cwd,
                "env": dict(env or {}),
                "user": user,
                "timeout": timeout,
                "kill_pattern": kill_pattern,
            }
        )
        if command.startswith("(/tests/"):
            verifier_dir = self._host_path("/logs/verifier")
            verifier_dir.mkdir(parents=True, exist_ok=True)
            for path, data in self.reward_files.items():
                Path(path).parent  # container paths are represented on the host
                (verifier_dir / Path(path).name).write_bytes(data)
            if self.exec_result is not None:
                return ExecOutcome(
                    command=command,
                    exit_code=self.exec_result.exit_code,
                    stdout=self.exec_result.stdout,
                    stderr=self.exec_result.stderr,
                    duration_sec=self.exec_result.duration_sec,
                    timed_out=self.exec_result.timed_out,
                )
            return ExecOutcome(command, 0, "", "", 0.05)
        return ExecOutcome(command, 0, "", "", 0.01)

    def path_exists(self, remote_path: str) -> bool:
        if remote_path == f"/tests/{self.task.test_script}":
            return self.has_baked_tests
        return False

    def is_dir(self, remote_path: str) -> bool:
        return remote_path == "/tests"

    def ensure_dir(self, remote_path: str) -> None:
        self.ensure_dirs.append(remote_path)

    def upload_dir(self, source_dir: str | Path, target_dir: str) -> None:
        self.uploads.append((str(source_dir), target_dir))

    def upload_file(self, source_path: str | Path, target_path: str) -> None:
        self.uploaded_files.append((str(source_path), target_path))

    def download_dir(self, source_dir: str, target_dir: str | Path) -> None:
        raise AssertionError("separate verifier logs are bind-mounted, not copied")

    def download_file(self, source_path: str, target_path: str | Path) -> None:
        raise AssertionError("separate verifier logs are bind-mounted, not copied")

    def download_dir_with_exclusions(
        self, source_dir: str, target_dir: str | Path, exclude: list[str]
    ) -> None:
        raise AssertionError("not used by the separate verifier")


def _load_task(factory: TaskFactory, task_toml: str = SEPARATE_TASK_TOML) -> HarborTask:
    return load_tasks(factory("task", task_toml=task_toml)).tasks[0]


def _run(
    task: HarborTask,
    tmp_path: Path,
    *,
    image: VerifierImage,
    reward_files: dict[str, bytes] | None = None,
    exec_result: ExecOutcome | None = None,
    artifacts: dict[str, Any] | None = None,
    enabled: bool = True,
) -> tuple[dict[str, Any], FakeSandbox]:
    created: dict[str, FakeSandbox] = {}

    def factory(**kwargs: Any) -> FakeSandbox:
        sandbox = FakeSandbox(
            reward_files=reward_files,
            exec_result=exec_result,
            has_baked_tests=image.baked_tests,
            **kwargs,
        )
        created["sandbox"] = sandbox
        return sandbox

    def resolver(task_arg: HarborTask, **kwargs: Any) -> VerifierImage:
        return image

    outcome = run_separate_verifier(
        task,
        trial_dir=tmp_path / "trial",
        run_dir=tmp_path,
        agent_image="agent/image:tag",
        artifacts=artifacts,
        enabled=enabled,
        sandbox_factory=factory,
        image_resolver=resolver,
    )
    return outcome, created["sandbox"]


BANKED_IMAGE = VerifierImage(
    reference="mirror/verifier:tag",
    built=True,
    digest="sha256:verifier",
    baked_tests=True,
)
FALLBACK_IMAGE = VerifierImage(
    reference="agent/image:tag", built=False, digest="sha256:agent", baked_tests=False
)


def test_baked_verifier_image_runs_without_tests_upload(
    task_factory: TaskFactory, tmp_path: Path
) -> None:
    task = _load_task(task_factory)
    outcome, sandbox = _run(task, tmp_path, image=BANKED_IMAGE)

    assert outcome["status"] == STATUS_SCORED
    assert outcome["reward"] == 1.0
    assert outcome["mode"] == "separate"
    assert outcome["image"] == "mirror/verifier:tag"
    assert outcome["image_digest"] == "sha256:verifier"

    assert sandbox.started and sandbox.cleaned
    assert sandbox.network_mode == "no-network"
    binds = {container: host for host, container in sandbox.binds}
    assert Path(binds["/logs/verifier"]) == tmp_path / "trial" / "verifier"
    assert Path(binds["/logs/artifacts"]) == tmp_path / "trial" / "artifacts"
    # Baked tests: /tests is never cleared/uploaded.
    assert sandbox.uploads == []
    # Registering the entrypoint happens as root.
    assert any(
        "chmod +x /tests/test.sh" in call["command"] and call["user"] == "root"
        for call in sandbox.exec_calls
    )
    run_call = next(
        call for call in sandbox.exec_calls if call["command"].startswith("(/tests/")
    )
    assert run_call["command"] == (
        "(/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1"
    )
    assert run_call["cwd"] == "/"
    assert run_call["env"] == {"VERIFIER_FLAG": "one"}
    assert run_call["kill_pattern"] == "/tests/test.sh"


def test_fallback_image_uploads_tests(
    task_factory: TaskFactory, tmp_path: Path
) -> None:
    task = _load_task(task_factory)
    outcome, sandbox = _run(task, tmp_path, image=FALLBACK_IMAGE)

    assert outcome["status"] == STATUS_SCORED
    assert sandbox.uploads == [(str(task.tests_dir), "/tests")]


def test_verifier_timeout_preserves_raw_reward(
    task_factory: TaskFactory, tmp_path: Path
) -> None:
    task = _load_task(task_factory)
    timeout = ExecOutcome(
        command="",
        exit_code=None,
        stdout="",
        stderr="timeout",
        duration_sec=9.0,
        timed_out=True,
    )
    outcome, _ = _run(
        task,
        tmp_path,
        image=BANKED_IMAGE,
        reward_files={"/logs/verifier/reward.txt": b"0.5\n"},
        exec_result=timeout,
    )

    assert outcome["status"] == STATUS_VERIFIER_TIMEOUT
    assert outcome["timed_out"] is True
    assert outcome["rewards"] == {"reward": 0.5}
    assert outcome["reward"] == 0.5


def test_missing_reward_is_verifier_error(
    task_factory: TaskFactory, tmp_path: Path
) -> None:
    task = _load_task(task_factory)
    outcome, _ = _run(task, tmp_path, image=BANKED_IMAGE, reward_files={})

    assert outcome["status"] == STATUS_VERIFIER_ERROR
    assert "No reward file" in (outcome["error"] or "")


def test_named_rewards_use_primary_key(
    task_factory: TaskFactory, tmp_path: Path
) -> None:
    task = _load_task(task_factory)
    reward_json = json.dumps({"reward": 0, "f2p": 1.0, "p2p": 0.5}).encode()
    outcome, _ = _run(
        task,
        tmp_path,
        image=BANKED_IMAGE,
        reward_files={"/logs/verifier/reward.json": reward_json},
    )
    # Default primary key is ``reward`` -> the JSON reward of 0 is scored.
    assert outcome["status"] == STATUS_SCORED
    assert outcome["reward"] == 0
    assert outcome["reward_file"] == "reward.json"
    assert outcome["rewards"] == {"reward": 0, "f2p": 1.0, "p2p": 0.5}


def test_artifact_handoff_copies_non_convention_artifacts(
    task_factory: TaskFactory, tmp_path: Path
) -> None:
    task = _load_task(task_factory)
    host_file = tmp_path / "trial" / "artifacts" / "out.txt"
    host_file.parent.mkdir(parents=True, exist_ok=True)
    host_file.write_text("hello")
    artifacts = {
        "entries": [
            {
                "source": "/logs/artifacts/model.patch",
                "type": "file",
                "status": "ok",
                "destination": "trial/artifacts/model.patch",
            },
            {
                "source": "/app/out.txt",
                "type": "file",
                "status": "ok",
                "destination": "trial/artifacts/out.txt",
            },
        ]
    }
    outcome, sandbox = _run(task, tmp_path, image=BANKED_IMAGE, artifacts=artifacts)

    assert outcome["status"] == STATUS_SCORED
    assert "/app" in sandbox.ensure_dirs
    assert sandbox.uploaded_files == [(str(host_file), "/app/out.txt")]
    handoff = outcome["artifact_handoff"]
    assert [entry["source"] for entry in handoff] == ["/app/out.txt"]


def test_disabled_verifier_is_unscored(
    task_factory: TaskFactory, tmp_path: Path
) -> None:
    task = _load_task(task_factory)
    created: list[FakeSandbox] = []

    def factory(**kwargs: Any) -> FakeSandbox:
        sandbox = FakeSandbox(**kwargs)
        created.append(sandbox)
        return sandbox

    outcome = run_separate_verifier(
        task,
        trial_dir=tmp_path / "trial",
        run_dir=tmp_path,
        agent_image="agent/image:tag",
        enabled=False,
        sandbox_factory=factory,
        image_resolver=lambda task_arg, **kwargs: BANKED_IMAGE,
    )
    assert outcome["status"] == STATUS_UNSCORED
    assert created == []


def test_shared_task_rejected_by_separate_runner(
    task_factory: TaskFactory, tmp_path: Path
) -> None:
    task = load_tasks(
        write_task(
            tmp_path / "shared",
            "task",
            task_toml='schema_version = "1.2"\n[environment]\ndocker_image = "img"\n',
        )
    ).tasks[0]
    outcome = run_separate_verifier(
        task,
        trial_dir=tmp_path / "trial",
        run_dir=tmp_path,
        agent_image="agent/image:tag",
        sandbox_factory=lambda **kwargs: pytest.fail("sandbox must not start"),
        image_resolver=lambda task_arg, **kwargs: BANKED_IMAGE,
    )
    assert outcome["status"] == STATUS_VERIFIER_ERROR
    assert "shared" in (outcome["error"] or "")
