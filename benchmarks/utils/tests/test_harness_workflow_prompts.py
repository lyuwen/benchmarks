"""Cross-task checks for workflow-in-memory prompt and memory templates."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined, Undefined


ROOT = Path(__file__).resolve().parents[3]
PROMPTS_DIR = ROOT / "benchmarks"

TASK_MARKERS = {
    "swebench": ("Phase 1. READING:", "8. FINAL REVIEW"),
    "scaleswe": ("Phase 1. READING:", "8. FINAL REVIEW"),
    "swerebenchv2": ("Phase 1. READING:", "8. FINAL REVIEW"),
    "denovoswe": ("**Phase 1: Analysis & Research", "FINISH_GATE"),
}
TASK_CONTENT = {
    "swebench": "Fix the bug.",
    "scaleswe": "Fix the bug.",
    "swerebenchv2": "Fix the bug.",
    "denovoswe": "SPEC TEXT",
}

TASK_INSTANCE = {
    "language": "python",
    "repo": "org/repo",
    "repo_path": "/workspace/repo",
    "problem_statement": "Fix the bug.",
    "base_commit": "deadbeef",
    "document": "SPEC TEXT",
    "installed_packages": "pytest==8.4.2",
}

PROMPT_CONTEXT = {
    "instance": TASK_INSTANCE,
    "workspace_dir_name": "repo",
    "actual_workspace_path": "/workspace",
    "metadata": SimpleNamespace(),
    "test_instructions": "",
}

MEMORY_CONTEXT = {
    "instance": TASK_INSTANCE,
    "request": SimpleNamespace(),
    "repo_path": "/workspace/repo/",
    "base_commit": "deadbeef",
    "attempt": 1,
    "max_iterations": 10,
    "output_dir": "/tmp/out",
    "lang": "python",
    "workspace_dir_name": "repo",
    "actual_workspace_path": "/workspace",
}

HARBOR_INSTANCE = {
    "task_id": "hello-harbor",
    "instruction": "Create /answer.txt.",
}
HARBOR_MEMORY_CONTEXT = {
    **MEMORY_CONTEXT,
    "instance": HARBOR_INSTANCE,
    "lang": "",
}


def _render(prompt_dir: Path, name: str, context: dict, *, strict: bool) -> str:
    env = Environment(
        loader=FileSystemLoader(str(prompt_dir)),
        undefined=StrictUndefined if strict else Undefined,
    )
    return env.get_template(name).render(**context)


@pytest.mark.parametrize("task", sorted(TASK_MARKERS))
def test_task_prompt_split_and_workflow_templates(task: str) -> None:
    prompt_dir = PROMPTS_DIR / task / "prompts"
    for name in (
        "default.j2",
        "harness-default.j2",
        "harness-default-memory.j2",
        "task-default.j2",
        "workflow.md",
        "workflow-subagents.md",
    ):
        assert (prompt_dir / name).is_file(), f"{task} missing {name}"

    first_marker, last_marker = TASK_MARKERS[task]
    expected_content = TASK_CONTENT[task]

    default_prompt = _render(
        prompt_dir, "harness-default.j2", PROMPT_CONTEXT, strict=True
    )
    assert expected_content in default_prompt
    assert "<harness_instructions>" in default_prompt
    assert first_marker in default_prompt
    assert last_marker in default_prompt

    memory_prompt = _render(
        prompt_dir, "harness-default-memory.j2", PROMPT_CONTEXT, strict=True
    )
    assert expected_content in memory_prompt
    assert "<harness_instructions>" in memory_prompt
    assert first_marker not in memory_prompt
    assert last_marker not in memory_prompt

    workflow = _render(prompt_dir, "workflow.md", MEMORY_CONTEXT, strict=True)
    assert first_marker in workflow
    assert last_marker in workflow
    assert "{{" not in workflow
    assert "{%" not in workflow

    subagents = _render(
        prompt_dir, "workflow-subagents.md", MEMORY_CONTEXT, strict=True
    )
    assert "<development-style>" in subagents
    assert "Planning subagent" in subagents
    assert "Implementation subagent" in subagents
    assert "Review subagent" in subagents
    assert "Goal-driven execution" in subagents
    assert "create_goal" in subagents
    assert first_marker in subagents
    assert last_marker in subagents


def test_harbor_workflow_templates_render_without_task_prompt_context() -> None:
    prompt_dir = PROMPTS_DIR / "harbor" / "prompts"
    for name in ("workflow.md", "workflow-subagents.md"):
        assert (prompt_dir / name).is_file(), f"harbor missing {name}"

    workflow = _render(prompt_dir, "workflow.md", HARBOR_MEMORY_CONTEXT, strict=True)
    assert "Phase 1. READING:" in workflow
    assert "8. FINAL REVIEW" in workflow
    assert "deadbeef" in workflow
    assert "{{" not in workflow

    subagents = _render(
        prompt_dir, "workflow-subagents.md", HARBOR_MEMORY_CONTEXT, strict=True
    )
    assert "<development-style>" in subagents
    assert "Planning subagent" in subagents
    assert "Implementation subagent" in subagents
    assert "Review subagent" in subagents
    assert "Goal-driven execution" in subagents
    assert "create_goal" in subagents
    assert "Phase 1. READING:" in subagents
    assert "8. FINAL REVIEW" in subagents
    assert "deadbeef" in subagents
