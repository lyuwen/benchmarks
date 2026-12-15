"""Tests for the shared DeNovoSWE pre-agent preparation helper."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from benchmarks.denovoswe.prepare import CLEAN_SH_PATH, prepare_cleaned_workspace


@dataclass
class _Result:
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""


class FakePrepareIO:
    """Scripted stand-in for the workspace operations used during preparation."""

    def __init__(self, *, clean_exit_code: int = 0) -> None:
        self.commands: list[tuple[str, str | None]] = []
        self.writes: list[tuple[str, bytes]] = []
        self._clean_exit_code = clean_exit_code

    def run(
        self, command: str, *, cwd: str | None = None, timeout: float = 300.0
    ) -> _Result:
        self.commands.append((command, cwd))
        if command.startswith("git rev-parse HEAD"):
            return _Result(stdout="postclean123\n")
        if command.startswith("pip freeze"):
            return _Result(stdout="pytest==8.4.2\nsetuptools==69.0.0")
        if command.startswith("bash "):
            return _Result(exit_code=self._clean_exit_code, stderr="boom")
        return _Result()

    def write(self, content: bytes, remote_path: str) -> None:
        self.writes.append((remote_path, content))


def _instance_data() -> dict:
    return {
        "instance_id": "owner_repo_pr1",
        "workdir": "/workspace/repo",
        "parent_commit": "abc123",
        "user": "owner",
        "repo": "repo",
        "document": "# Spec\nBuild the package.",
    }


def test_prepare_cleans_workspace_and_records_base_commit() -> None:
    io = FakePrepareIO()
    data = _instance_data()

    prepare_cleaned_workspace(data, io)

    assert data["repo"] == "owner/repo"
    assert data["repo_path"] == "/workspace/repo/"
    assert data["base_commit"] == "postclean123"
    assert "pytest==8.4.2" in data["installed_packages"]

    commands = [command for command, _ in io.commands]
    assert commands[0] == "git config --global --add safe.directory '*'"
    assert commands[1] == "git checkout -f abc123"
    assert commands[2] == "bash /workspace/repo/clean.sh /workspace/repo/"
    assert any(
        command.startswith("git add -A && git commit --amend") for command in commands
    )
    assert "git rev-parse HEAD" in commands
    assert commands[-1].startswith("git --no-pager log")
    assert any(command.startswith("pip freeze") for command in commands)

    written = dict(io.writes)
    assert written["/workspace/repo/clean.sh"] == CLEAN_SH_PATH.read_bytes()
    assert written["/workspace/repo/README.md"] == b"# Spec\nBuild the package."


def test_prepare_raises_on_clean_failure() -> None:
    io = FakePrepareIO(clean_exit_code=1)
    with pytest.raises(RuntimeError, match="clean.sh failed"):
        prepare_cleaned_workspace(_instance_data(), io)


def test_prepare_requires_parent_commit() -> None:
    data = _instance_data()
    data.pop("parent_commit")
    with pytest.raises(ValueError, match="parent_commit"):
        prepare_cleaned_workspace(data, FakePrepareIO())
