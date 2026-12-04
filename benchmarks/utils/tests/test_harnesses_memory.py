"""Tests for the optional harness memory-file installation (CLAUDE.md/AGENTS.md)."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any, cast

from benchmarks.utils.harnesses.config import HarnessConfig
from benchmarks.utils.harnesses.runner import (
    _install_home_memory,
    _install_project_memory,
    _restore_project_memory,
    render_memory_content,
)
from benchmarks.utils.harnesses.workspace import DockerContainerWorkspace


class _FakeWorkspace:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.commands: list[str] = []

    def write_text(self, content: str, remote_path: str) -> None:
        self.files[remote_path] = content

    def read_text(self, remote_path: str) -> str:
        return self.files[remote_path]

    def path_exists(self, remote_path: str) -> bool:
        return remote_path in self.files

    def execute_command(self, command: str, **kwargs: Any) -> Any:
        self.commands.append(command)
        if command.startswith("rm -f "):
            for token in shlex.split(command)[2:]:
                self.files.pop(token, None)

        class _Result:
            exit_code = 0
            stderr = ""
            stdout = ""

        return _Result()


class _FakeHarness:
    name = "claude-code"

    def memory_paths(self, installed: Any, repo_path: str) -> dict[str, list[str]]:
        return {
            "home": [
                "/tmp/harness/claude-config/CLAUDE.md",
                "/tmp/harness/home/.claude/CLAUDE.md",
            ],
            "project": [f"{repo_path}/CLAUDE.md"],
        }


def _config(tmp_path: Path, target: str) -> HarnessConfig:
    source = tmp_path / "workflow.md"
    source.write_text("Follow these phases.\n", encoding="utf-8")
    return HarnessConfig(memory_file=str(source), memory_target=target)  # type: ignore[arg-type]


def test_memory_feature_off_by_default(tmp_path: Path) -> None:
    workspace = _FakeWorkspace()
    config = HarnessConfig()
    assert config.memory_file is None
    assert (
        _install_home_memory(
            cast(DockerContainerWorkspace, workspace),
            _FakeHarness(),
            None,
            config,
            "/repo",
        )
        is None
    )
    assert workspace.files == {}


def test_memory_home_and_project_installation_restores_project(tmp_path: Path) -> None:
    workspace = _FakeWorkspace()
    workspace.files["/repo/CLAUDE.md"] = "original project memory\n"
    config = _config(tmp_path, "both")

    memory = _install_home_memory(
        cast(DockerContainerWorkspace, workspace),
        _FakeHarness(),
        None,
        config,
        "/repo",
    )
    assert memory is not None
    assert (
        workspace.files["/tmp/harness/claude-config/CLAUDE.md"]
        == "Follow these phases.\n"
    )
    assert "/repo/CLAUDE.md" not in workspace.files or (
        workspace.files["/repo/CLAUDE.md"] == "original project memory\n"
    )

    _install_project_memory(cast(DockerContainerWorkspace, workspace), memory)
    assert workspace.files["/repo/CLAUDE.md"] == "Follow these phases.\n"
    assert memory.project_backups["/repo/CLAUDE.md"] == "original project memory\n"

    _restore_project_memory(cast(DockerContainerWorkspace, workspace), memory)
    assert memory.restored is True
    assert workspace.files["/repo/CLAUDE.md"] == "original project memory\n"
    # Home memory stays installed for the harness process; container is discarded.
    assert "/tmp/harness/claude-config/CLAUDE.md" in workspace.files


def test_project_memory_created_then_removed(tmp_path: Path) -> None:
    workspace = _FakeWorkspace()
    config = _config(tmp_path, "project")
    memory = _install_home_memory(
        cast(DockerContainerWorkspace, workspace),
        _FakeHarness(),
        None,
        config,
        "/repo",
    )
    assert memory is not None
    assert memory.home_paths == []
    _install_project_memory(cast(DockerContainerWorkspace, workspace), memory)
    assert workspace.files["/repo/CLAUDE.md"] == "Follow these phases.\n"
    _restore_project_memory(cast(DockerContainerWorkspace, workspace), memory)
    assert "/repo/CLAUDE.md" not in workspace.files


def test_memory_render_auto_uses_task_context(tmp_path: Path) -> None:
    source = tmp_path / "workflow.md"
    source.write_text(
        "Base commit: {{ base_commit }}\nRepo: {{ repo_path }}\n", encoding="utf-8"
    )
    rendered, was_rendered = render_memory_content(
        source.read_text(),
        source=str(source),
        mode="auto",
        context={"base_commit": "deadbeef", "repo_path": "/repo"},
    )
    assert was_rendered is True
    assert "deadbeef" in rendered
    assert "{{" not in rendered


def test_memory_render_off_keeps_template_verbatim(tmp_path: Path) -> None:
    source = tmp_path / "AGENTS.md"
    source.write_text("Base commit: {{ base_commit }}", encoding="utf-8")
    rendered, was_rendered = render_memory_content(
        source.read_text(), source=str(source), mode="off", context={}
    )
    assert was_rendered is False
    assert "{{ base_commit }}" in rendered


def test_memory_render_strict_undefined_raises(tmp_path: Path) -> None:
    import pytest

    source = tmp_path / "AGENTS.md"
    source.write_text("{{ missing_variable }}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Failed to render"):
        render_memory_content(
            source.read_text(), source=str(source), mode="on", context={}
        )
