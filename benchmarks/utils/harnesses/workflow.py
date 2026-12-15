"""Shared ``--harness-workflow-in-memory`` support for harness entry points.

When enabled, the task's multi-phase workflow is installed as the harness memory
file (``CLAUDE.md`` / ``AGENTS.md``) and the user instruction switches to a lean
prompt that omits those phases. Every prompt-template task keeps four files next
to its other prompt templates:

- ``harness-default.j2``: default prompt (workflow phases inline);
- ``harness-default-memory.j2``: lean prompt used with workflow-in-memory;
- ``workflow.md``: default workflow memory file;
- ``workflow-subagents.md``: workflow memory file with the subagent/goal nudge.

Tasks that do not use prompt templates (Harbor) only need the two workflow memory
files; their task-supplied instruction is left unchanged.
"""

from __future__ import annotations

import logging
from argparse import ArgumentParser
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

HARNESS_WORKFLOW_STYLES = ("default", "subagents")
MEMORY_PROMPT_FILENAME = "harness-default-memory.j2"
WORKFLOW_MEMORY_FILENAME = "workflow.md"
SUBAGENTS_WORKFLOW_MEMORY_FILENAME = "workflow-subagents.md"


def add_harness_workflow_args(group: Any) -> None:
    """Register the shared workflow-in-memory CLI flags on an argument group."""
    group.add_argument(
        "--harness-workflow-style",
        choices=list(HARNESS_WORKFLOW_STYLES),
        default="default",
        help=(
            "Workflow style for --harness-workflow-in-memory: 'default' omits "
            "the subagent/goal-driven nudge; 'subagents' uses the subagents "
            "workflow memory file (nudge + the same workflow phases)."
        ),
    )
    group.add_argument(
        "--harness-workflow-in-memory",
        action="store_true",
        help=(
            "Opt-in: put the benchmark's multi-phase workflow into the harness "
            "memory file (CLAUDE.md/AGENTS.md) instead of the user instruction, "
            "and use the lean harness prompt. The default prompt and instruction "
            "remain unchanged unless this switch is passed."
        ),
    )


def validate_harness_workflow_args(parser: ArgumentParser, args: Any) -> None:
    """Reject workflow flags that cannot be honored together."""
    if getattr(args, "harness_workflow_style", "default") != "default" and not getattr(
        args, "harness_workflow_in_memory", False
    ):
        parser.error("--harness-workflow-style requires --harness-workflow-in-memory")


def configure_harness_workflow_in_memory(
    parser: ArgumentParser,
    args: Any,
    *,
    prompt_dir: Path,
    default_prompt_path: Path | None = None,
) -> None:
    """Resolve workflow-in-memory defaults on parsed ``args``.

    Args:
        parser: Parser used for user-facing configuration errors.
        args: Parsed CLI arguments (mutated in place).
        prompt_dir: Directory holding the task's prompt and workflow files.
        default_prompt_path: Task's default harness prompt when the entry point
            exposes ``--prompt-path``. ``None`` for instruction-from-task
            backends such as Harbor.
    """
    if not getattr(args, "harness_workflow_in_memory", False):
        return

    prompt_dir = prompt_dir.resolve()
    prompt_path = getattr(args, "prompt_path", None)
    if (
        default_prompt_path is not None
        and prompt_path is not None
        and Path(prompt_path).resolve() == default_prompt_path.resolve()
    ):
        memory_prompt_path = prompt_dir / MEMORY_PROMPT_FILENAME
        if not memory_prompt_path.is_file():
            parser.error(f"memory-mode harness prompt not found: {memory_prompt_path}")
        args.prompt_path = str(memory_prompt_path)

    if not getattr(args, "harness_memory_file", None):
        style = getattr(args, "harness_workflow_style", "default")
        filename = (
            SUBAGENTS_WORKFLOW_MEMORY_FILENAME
            if style == "subagents"
            else WORKFLOW_MEMORY_FILENAME
        )
        workflow_memory_path = prompt_dir / filename
        if not workflow_memory_path.is_file():
            parser.error(f"workflow memory file not found: {workflow_memory_path}")
        args.harness_memory_file = str(workflow_memory_path)

    prompt_label = getattr(args, "prompt_path", None) or "(task instruction)"
    logger.info(
        "Workflow-in-memory enabled: prompt=%s memory_file=%s target=%s",
        prompt_label,
        getattr(args, "harness_memory_file", None),
        getattr(args, "harness_memory_target", None),
    )
