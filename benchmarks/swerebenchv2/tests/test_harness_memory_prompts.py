"""Prompt split tests for the optional workflow-in-memory harness mode."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader


PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
INSTANCE = {
    "language": "python",
    "repo": "org/repo",
    "repo_path": "/repo",
    "problem_statement": "Fix the bug.",
    "base_commit": "deadbeef",
}


def _render(template_name: str) -> str:
    env = Environment(loader=FileSystemLoader(str(PROMPTS)))
    return env.get_template(template_name).render(instance=INSTANCE)


def test_current_harness_prompt_still_contains_workflow() -> None:
    """The default behavior is unchanged: phases stay in the user instruction."""
    prompt = _render("harness-default.j2")
    assert "Phase 1. READING:" in prompt
    assert "Fix the bug." in prompt


def test_memory_harness_prompt_excludes_workflow() -> None:
    prompt = _render("harness-default-memory.j2")
    assert "Phase 1. READING:" not in prompt
    assert "Fix the bug." in prompt
    assert "<harness_instructions>" in prompt


def test_workflow_memory_file_contains_phases() -> None:
    workflow = (PROMPTS / "workflow.md").read_text()
    assert "Phase 1. READING:" in workflow
    assert "Phase 8" in workflow or "8. FINAL REVIEW" in workflow
    assert "{{ instance.base_commit }}" in workflow


def test_default_template_output_unchanged_by_include_split() -> None:
    prompt = _render("default.j2")
    assert "Phase 1. READING:" in prompt
    assert "Fix the bug." in prompt


def test_default_workflow_has_no_development_style_nudge() -> None:
    workflow = (PROMPTS / "workflow.md").read_text()
    assert "<development-style>" not in workflow
    assert "Phase 1. READING:" in workflow


def test_subagents_workflow_adds_two_guidelines() -> None:
    workflow = (PROMPTS / "workflow-subagents.md").read_text()
    assert "<development-style>" in workflow
    assert "subagent-driven development" in workflow
    assert "define the goal and acceptance criteria" in workflow


def test_subagents_workflow_renders_with_phases() -> None:
    env = Environment(loader=FileSystemLoader(str(PROMPTS)))
    rendered = env.get_template("workflow-subagents.md").render(instance=INSTANCE)
    assert "<development-style>" in rendered
    assert "Phase 1. READING:" in rendered
    assert "{{" not in rendered


def test_workflow_memory_file_renders_with_task_context() -> None:
    from jinja2 import Environment, FileSystemLoader

    env = Environment(loader=FileSystemLoader(str(PROMPTS)))
    rendered = env.get_template("workflow.md").render(instance=INSTANCE)
    assert "{{" not in rendered
    assert "deadbeef" in rendered
