"""Tests for the shared harness workflow-in-memory CLI/configuration helper."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.utils.harnesses.config import add_harness_args
from benchmarks.utils.harnesses.workflow import (
    MEMORY_PROMPT_FILENAME,
    SUBAGENTS_WORKFLOW_MEMORY_FILENAME,
    WORKFLOW_MEMORY_FILENAME,
    configure_harness_workflow_in_memory,
    validate_harness_workflow_args,
)


def _parser() -> ArgumentParser:
    return ArgumentParser(prog="test")


def _prompt_setup(tmp_path: Path) -> tuple[Path, Path]:
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    for name in (
        "harness-default.j2",
        MEMORY_PROMPT_FILENAME,
        WORKFLOW_MEMORY_FILENAME,
        SUBAGENTS_WORKFLOW_MEMORY_FILENAME,
    ):
        (prompt_dir / name).write_text("template")
    return prompt_dir, prompt_dir / "harness-default.j2"


def _args(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "prompt_path": None,
        "harness_workflow_in_memory": True,
        "harness_workflow_style": "default",
        "harness_memory_file": None,
        "harness_memory_target": "home",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_add_harness_args_exposes_workflow_flags() -> None:
    parser = _parser()
    add_harness_args(parser)

    defaults = parser.parse_args([])
    assert defaults.harness_workflow_in_memory is False
    assert defaults.harness_workflow_style == "default"

    enabled = parser.parse_args(
        ["--harness-workflow-in-memory", "--harness-workflow-style", "subagents"]
    )
    assert enabled.harness_workflow_in_memory is True
    assert enabled.harness_workflow_style == "subagents"


def test_workflow_in_memory_disabled_leaves_args_unchanged(tmp_path: Path) -> None:
    prompt_dir, default_prompt = _prompt_setup(tmp_path)
    args = _args(
        prompt_path=str(default_prompt),
        harness_workflow_in_memory=False,
        harness_memory_file=None,
    )

    configure_harness_workflow_in_memory(
        _parser(), args, prompt_dir=prompt_dir, default_prompt_path=default_prompt
    )

    assert args.prompt_path == str(default_prompt)
    assert args.harness_memory_file is None


def test_workflow_in_memory_switches_prompt_and_installs_workflow(
    tmp_path: Path,
) -> None:
    prompt_dir, default_prompt = _prompt_setup(tmp_path)
    args = _args(prompt_path=str(default_prompt))

    configure_harness_workflow_in_memory(
        _parser(), args, prompt_dir=prompt_dir, default_prompt_path=default_prompt
    )

    assert args.prompt_path == str(prompt_dir / MEMORY_PROMPT_FILENAME)
    assert args.harness_memory_file == str(prompt_dir / WORKFLOW_MEMORY_FILENAME)


def test_workflow_in_memory_subagents_style_selects_nudge_file(
    tmp_path: Path,
) -> None:
    prompt_dir, default_prompt = _prompt_setup(tmp_path)
    args = _args(
        prompt_path=str(default_prompt),
        harness_workflow_style="subagents",
    )

    configure_harness_workflow_in_memory(
        _parser(), args, prompt_dir=prompt_dir, default_prompt_path=default_prompt
    )

    assert args.harness_memory_file == str(
        prompt_dir / SUBAGENTS_WORKFLOW_MEMORY_FILENAME
    )


def test_workflow_in_memory_keeps_explicit_memory_file_and_custom_prompt(
    tmp_path: Path,
) -> None:
    prompt_dir, default_prompt = _prompt_setup(tmp_path)
    custom_prompt = prompt_dir / "custom.j2"
    custom_prompt.write_text("custom")
    explicit_memory = tmp_path / "custom-memory.md"
    explicit_memory.write_text("custom memory")
    args = _args(
        prompt_path=str(custom_prompt),
        harness_memory_file=str(explicit_memory),
    )

    configure_harness_workflow_in_memory(
        _parser(), args, prompt_dir=prompt_dir, default_prompt_path=default_prompt
    )

    assert args.prompt_path == str(custom_prompt)
    assert args.harness_memory_file == str(explicit_memory)


def test_workflow_in_memory_without_prompt_only_installs_workflow(
    tmp_path: Path,
) -> None:
    prompt_dir, _ = _prompt_setup(tmp_path)
    args = SimpleNamespace(
        harness_workflow_in_memory=True,
        harness_workflow_style="default",
        harness_memory_file=None,
        harness_memory_target="home",
    )

    configure_harness_workflow_in_memory(
        _parser(), args, prompt_dir=prompt_dir, default_prompt_path=None
    )

    assert args.harness_memory_file == str(prompt_dir / WORKFLOW_MEMORY_FILENAME)


def test_workflow_in_memory_missing_memory_prompt_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt_dir, default_prompt = _prompt_setup(tmp_path)
    (prompt_dir / MEMORY_PROMPT_FILENAME).unlink()
    args = _args(prompt_path=str(default_prompt))

    with pytest.raises(SystemExit):
        configure_harness_workflow_in_memory(
            _parser(), args, prompt_dir=prompt_dir, default_prompt_path=default_prompt
        )
    assert "memory-mode harness prompt not found" in capsys.readouterr().err


def test_workflow_in_memory_missing_workflow_file_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt_dir, default_prompt = _prompt_setup(tmp_path)
    (prompt_dir / WORKFLOW_MEMORY_FILENAME).unlink()
    args = _args(prompt_path=str(default_prompt))

    with pytest.raises(SystemExit):
        configure_harness_workflow_in_memory(
            _parser(), args, prompt_dir=prompt_dir, default_prompt_path=default_prompt
        )
    assert "workflow memory file not found" in capsys.readouterr().err


def test_workflow_style_requires_workflow_in_memory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = _parser()
    args = SimpleNamespace(
        harness_workflow_style="subagents", harness_workflow_in_memory=False
    )

    with pytest.raises(SystemExit):
        validate_harness_workflow_args(parser, args)
    assert "--harness-workflow-style requires --harness-workflow-in-memory" in (
        capsys.readouterr().err
    )


def test_workflow_style_validator_defaults_when_fields_absent() -> None:
    # Existing config-validation tests build namespaces without these fields.
    validate_harness_workflow_args(_parser(), SimpleNamespace())
