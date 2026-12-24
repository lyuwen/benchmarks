"""Unit tests for the Harbor self-containment audit helpers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import toml

from benchmarks.harbor.audit import (
    AuditReport,
    AuditValidationError,
    InstructionAddition,
    VerifierFix,
    build_refined_instruction,
    check_instruction_additions,
    materialize_fixed_task,
    parse_audit_json,
    validate_audit_report,
)
from benchmarks.harbor.run_infer_audit import (
    AgentPhase,
    HarborAuditEvaluation,
    build_audit_parser,
    collect_audit_report,
    extract_finish_message,
    fake_user_response_audit,
    render_audit_instruction,
)
from benchmarks.harbor.task import load_tasks
from benchmarks.harbor.tests.conftest import write_task
from benchmarks.utils.models import EvalMetadata
from openhands.sdk import LLM, BaseConversation
from openhands.sdk.critic import PassCritic


def _report(**overrides) -> AuditReport:
    payload = {
        "verdict": "needs_fix",
        "summary": "The instruction omits a required behavior.",
        "findings": [
            {
                "category": "instruction_completeness",
                "severity": "major",
                "evidence": "tests/test.sh checks behavior X",
                "proposed_fix": "State behavior X in the instruction.",
            }
        ],
    }
    payload.update(overrides)
    return AuditReport.model_validate(payload)


def _addition(requirement: str, **overrides) -> InstructionAddition:
    payload = {
        "requirement": requirement,
        "category": "behavior",
        "evidence_path": "tests/test.sh",
        "evidence_detail": "the verifier checks this behavior",
    }
    payload.update(overrides)
    return InstructionAddition.model_validate(payload)


def _solution_task(tasks_dir: Path, patch: str) -> Path:
    return write_task(
        tasks_dir,
        "task-a",
        extra_files={
            "solution/fix.patch": patch,
            "solution/solve.sh": "#!/bin/bash\npatch -p1 < /solution/fix.patch\n",
        },
    )


def _evaluator(output_dir: Path, tasks_path: Path) -> HarborAuditEvaluation:
    metadata = EvalMetadata(
        llm=LLM(model="gpt-4o-mini", api_key="test-key", usage_id="audit-test"),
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
    return HarborAuditEvaluation(
        metadata=metadata,
        num_workers=1,
        tasks_path=str(tasks_path),
        docker_image_prefix=None,
        agent_plugin_image="openhands/agent-plugin",
        verifier_enabled=False,
        allow_shared_verifier_network_mismatch=True,
        primary_reward_key="reward",
        workspace_memory_limit="14g",
        detach_docker_logs=False,
    )


def test_parse_audit_json_accepts_fenced_block() -> None:
    report = _report(instruction_additions=[_addition("Behavior X must hold.")])
    fenced = (
        "Here is the report:\n```json\n"
        + json.dumps(report.model_dump(mode="json"))
        + "\n```\n"
    )
    parsed = parse_audit_json(fenced)
    assert parsed.verdict == "needs_fix"
    assert parsed.instruction_additions[0].requirement == "Behavior X must hold."


def test_parse_audit_json_rejects_empty() -> None:
    with pytest.raises(ValueError, match="empty audit report"):
        parse_audit_json("   ")


def test_parse_audit_json_accepts_null_lists() -> None:
    report = parse_audit_json(
        json.dumps(
            {
                "verdict": "self_contained",
                "summary": "nothing to change",
                "findings": None,
                "instruction_additions": None,
                "test_fixes": None,
                "task_overrides": None,
            }
        )
    )
    assert report.findings == []
    assert report.instruction_additions == []
    assert report.test_fixes == []
    assert report.task_overrides == {}


def test_validate_report_requires_fixes_for_needs_fix(tmp_path: Path) -> None:
    task = load_tasks(write_task(tmp_path, "x")).tasks[0]
    report = AuditReport.model_validate(
        {
            "verdict": "needs_fix",
            "summary": "s",
            "findings": [
                {
                    "category": "other",
                    "severity": "minor",
                    "evidence": "e",
                    "proposed_fix": "f",
                }
            ],
        }
    )
    errors = validate_audit_report(task, report)
    assert any("requires at least one" in error for error in errors)


def test_validate_report_rejects_unknown_override(tmp_path: Path) -> None:
    task = load_tasks(write_task(tmp_path, "x2")).tasks[0]
    report = _report(
        instruction_additions=[_addition("Behavior X must hold.")],
        task_overrides={"environment.docker_image": "evil/image:latest"},
    )
    errors = validate_audit_report(task, report)
    assert any("unsupported key" in error for error in errors)


def test_validate_report_requires_evidence_under_tests(tmp_path: Path) -> None:
    task = load_tasks(write_task(tmp_path, "x3")).tasks[0]
    report = _report(
        instruction_additions=[
            _addition("Behavior X must hold.", evidence_path="tests/missing.py")
        ]
    )
    errors = validate_audit_report(task, report)
    assert any("does not exist" in error for error in errors)


def test_validate_report_rejects_privileged_refs_in_test_fix(
    tmp_path: Path,
) -> None:
    task = load_tasks(write_task(tmp_path, "x5")).tasks[0]
    report = _report(
        test_fixes=[
            VerifierFix(
                path="tests/test.sh",
                operation="replace",
                content="#!/bin/bash\ncat /audit/task/solution/fix.patch\n",
                reason="Cheat by reading solution.",
            )
        ]
    )
    errors = validate_audit_report(task, report)
    assert any("privileged material" in error for error in errors)


def test_leak_guard_rejects_copied_solution_body(tmp_path: Path) -> None:
    solution = (
        "diff --git a/parser.py b/parser.py\n"
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -1 +1,3 @@\n"
        "+def parse():\n"
        "+    result = compute_long_answer(input_value, debug=False)\n"
        "+    return result\n"
    )
    task = load_tasks(_solution_task(tmp_path, solution)).tasks[0]
    additions = [
        _addition(
            "The parser should set result = compute_long_answer(input_value, "
            "debug=False) before returning."
        )
    ]
    result = check_instruction_additions(
        additions,
        tests_dir=task.tests_dir,
        solution_patch=solution,
    )
    assert not result.ok
    assert any(violation.rule == "solution_code" for violation in result.violations)


def test_leak_guard_allows_public_signature_only(tmp_path: Path) -> None:
    solution = (
        "diff --git a/response.rs b/response.rs\n"
        "--- a/response.rs\n"
        "+++ b/response.rs\n"
        "@@ -1 +1,2 @@\n"
        "+pub fn history(&self) -> Vec<HistoryEntry> {\n"
        "+    self.history.clone()\n"
        "+}\n"
    )
    task = load_tasks(_solution_task(tmp_path, solution)).tasks[0]
    additions = [
        _addition(
            "The public API must expose pub fn history(&self) -> Vec<HistoryEntry>."
        )
    ]
    result = check_instruction_additions(
        additions,
        tests_dir=task.tests_dir,
        solution_patch=solution,
    )
    assert result.ok, result.violations


def test_leak_guard_rejects_copied_statement_call(tmp_path: Path) -> None:
    solution = (
        "diff --git a/foo.py b/foo.py\n"
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@ -1 +1,2 @@\n"
        "+self.reset_cached_state();\n"
    )
    task = load_tasks(_solution_task(tmp_path, solution)).tasks[0]
    additions = [_addition("Call self.reset_cached_state(); before returning.")]
    result = check_instruction_additions(
        additions,
        tests_dir=task.tests_dir,
        solution_patch=solution,
    )
    assert not result.ok
    assert any(violation.rule == "solution_code" for violation in result.violations)


def test_leak_guard_rejects_hidden_test_filename(tmp_path: Path) -> None:
    task = load_tasks(
        write_task(
            tmp_path,
            "x4",
            tests={
                "test.sh": "#!/bin/bash\n",
                "test_secret_behavior.py": "def test_x():\n    assert True\n",
            },
        )
    ).tasks[0]
    additions = [_addition("The behavior tested by test_secret_behavior.py must hold.")]
    result = check_instruction_additions(
        additions,
        tests_dir=task.tests_dir,
        solution_patch="",
    )
    assert not result.ok
    assert any(
        violation.rule == "hidden_test_reference" for violation in result.violations
    )


def test_build_refined_instruction_preserves_original_and_omits_evidence() -> None:
    additions = [_addition("Behavior X must hold.")]
    refined = build_refined_instruction("Original text.", additions)
    assert refined.startswith("Original text.\n\n## Additional requirements")
    assert "- Behavior X must hold." in refined
    assert "evidence" not in refined.lower()
    assert "tests/" not in refined


def test_materialize_fixed_task_applies_fixes_and_excludes_solution(
    tmp_path: Path,
) -> None:
    tests_dir = tmp_path / "tasks"
    task_dir = _solution_task(tests_dir, "diff --git a/x b/x\n")
    task = load_tasks(task_dir).tasks[0]
    report = _report(
        instruction_additions=[_addition("Behavior X must hold.")],
        test_fixes=[
            VerifierFix(
                path="tests/test.sh",
                operation="replace",
                content="#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
                reason="Fix the verifier entrypoint.",
            )
        ],
        task_overrides={"verifier.timeout_sec": 123.0},
    )
    fixed_root = tmp_path / "fixed"
    result = materialize_fixed_task(
        task, report, fixed_tasks_root=fixed_root, enforce_leak_check=True
    )

    target = fixed_root / "task-a"
    assert result["fixed_task_path"] == str(target)
    assert result["solution_excluded"] is True
    assert not (target / "solution").exists()
    assert result["instruction_changed"] is True
    assert result["instruction_additions_applied"] == 1
    assert "Behavior X must hold." in (target / "instruction.md").read_text()
    assert "tests/test.sh" not in (target / "instruction.md").read_text()
    assert (target / "tests" / "test.sh").read_text().startswith("#!/bin/bash\necho 1")
    config = toml.loads((target / "task.toml").read_text())
    assert config["verifier"]["timeout_sec"] == 123.0
    assert config["environment"]["docker_image"] == "example/task:latest"


def test_materialize_drops_leaky_instruction_addition(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tasks"
    solution = (
        "diff --git a/foo.py b/foo.py\n"
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@ -1 +1,2 @@\n"
        "+result = compute_long_answer(input_value, debug=False)\n"
    )
    task_dir = _solution_task(tests_dir, solution)
    task = load_tasks(task_dir).tasks[0]
    report = _report(
        instruction_additions=[
            _addition("Set result = compute_long_answer(input_value, debug=False).")
        ],
        test_fixes=[
            VerifierFix(
                path="test.sh",
                operation="replace",
                content="#!/bin/bash\ntrue\n",
                reason="Keep the verifier entrypoint.",
            )
        ],
    )
    result = materialize_fixed_task(
        task,
        report,
        fixed_tasks_root=tmp_path / "fixed",
        enforce_leak_check=True,
    )
    assert result["instruction_additions_applied"] == 0
    assert result["instruction_additions_dropped"]
    assert result["leak_check"]["ok"] is False
    target = Path(result["fixed_task_path"])
    assert "compute_long_answer" not in (target / "instruction.md").read_text()
    assert "true" in (target / "tests" / "test.sh").read_text()


def test_materialize_rejects_path_traversal(tmp_path: Path) -> None:
    task = load_tasks(write_task(tmp_path / "tasks", "task-a")).tasks[0]
    report = _report(
        test_fixes=[
            VerifierFix(
                path="tests/../../outside.sh",
                operation="add",
                content="#!/bin/bash\n",
                reason="escape attempt",
            )
        ]
    )
    with pytest.raises(AuditValidationError, match="not a tests/-relative path"):
        materialize_fixed_task(task, report, fixed_tasks_root=tmp_path / "fixed")


def test_render_audit_instruction_includes_privileged_material(
    tmp_path: Path,
) -> None:
    task_dir = write_task(
        tmp_path,
        "task-audit",
        instruction="Do the thing.",
        tests={
            "test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
            "hidden_test.py": "def test_hidden():\n    assert True\n",
        },
        extra_files={"solution/fix.patch": "diff --git a/x b/x\n"},
    )
    task = load_tasks(task_dir).tasks[0]
    rendered = render_audit_instruction(
        task,
        template_path=(
            Path(__file__).resolve().parents[1] / "prompts" / "audit-self-contained.j2"
        ),
        workdir="/app/src",
    )
    assert "Do the thing." in rendered
    assert "/audit/task" in rendered
    assert "tests/hidden_test.py" in rendered
    assert "solution/fix.patch" in rendered
    assert "contain implementation steps" in rendered


def test_extract_finish_message_from_messages() -> None:
    phase = AgentPhase(
        status="completed",
        error=None,
        duration_sec=1.0,
        messages=[
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "finish",
                            "arguments": json.dumps({"message": "audit complete"}),
                        }
                    }
                ],
            }
        ],
    )
    assert extract_finish_message(phase) == "audit complete"


def test_collect_audit_report_prefers_container_file(tmp_path: Path) -> None:
    report = _report(instruction_additions=[_addition("Behavior X must hold.")])
    raw = json.dumps(report.model_dump(mode="json"))

    class Workspace:
        def execute_command(self, command: str, timeout: int | None = None):
            del command, timeout
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

        def download_file(self, source: str, target: Path) -> None:
            del source
            Path(target).write_text(raw, encoding="utf-8")

    phase = AgentPhase(status="completed", error=None, duration_sec=1.0)
    parsed, source, error = collect_audit_report(
        cast(Any, Workspace()), phase, tmp_path / "trial"
    )
    assert source == "audit.json"
    assert error is None
    assert parsed is not None
    assert parsed.instruction_additions[0].requirement == "Behavior X must hold."


def test_collect_audit_report_falls_back_to_finish_message(
    tmp_path: Path,
) -> None:
    report = _report(instruction_additions=[_addition("Behavior X must hold.")])

    class Workspace:
        def execute_command(self, command: str, timeout: int | None = None):
            del command, timeout
            return SimpleNamespace(exit_code=1, stdout="", stderr="")

    phase = AgentPhase(
        status="completed",
        error=None,
        duration_sec=1.0,
        messages=[
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "finish",
                            "arguments": json.dumps(
                                {"message": json.dumps(report.model_dump(mode="json"))}
                            ),
                        }
                    }
                ],
            }
        ],
    )
    parsed, source, error = collect_audit_report(
        cast(Any, Workspace()), phase, tmp_path / "trial"
    )
    assert source == "finish_message"
    assert error is None
    assert parsed is not None


def test_audit_apply_report_falls_back_without_report(tmp_path: Path) -> None:
    tasks_dir = tmp_path / "tasks"
    task = load_tasks(write_task(tasks_dir, "task-a")).tasks[0]
    evaluator = _evaluator(tmp_path / "run", tasks_dir)
    outcome = evaluator._apply_report(
        task,
        None,
        trial_dir=str(tmp_path / "trial"),
        report_source="none",
        parse_error="no report",
    )
    assert outcome["status"] == "fallback"
    assert outcome["error"] == "no report"
    assert outcome["fixed_task"]["fixed_task_path"] == "fixed_tasks/task-a"
    assert (tmp_path / "run" / "fixed_tasks" / "task-a").is_dir()
    record = json.loads(
        (tmp_path / "run" / "audits" / "task-a.json").read_text(encoding="utf-8")
    )
    assert record["status"] == "fallback"


def test_audit_apply_report_applies_fixes(tmp_path: Path) -> None:
    tasks_dir = tmp_path / "tasks"
    task = load_tasks(write_task(tasks_dir, "task-a")).tasks[0]
    evaluator = _evaluator(tmp_path / "run", tasks_dir)
    report = _report(instruction_additions=[_addition("Behavior X must hold.")])
    outcome = evaluator._apply_report(
        task,
        report,
        trial_dir=str(tmp_path / "trial"),
        report_source="audit.json",
        parse_error=None,
    )
    assert outcome["status"] == "applied"
    assert outcome["fixed_task"]["instruction_additions_applied"] == 1
    assert "Behavior X must hold." in (
        tmp_path / "run" / "fixed_tasks" / "task-a" / "instruction.md"
    ).read_text(encoding="utf-8")


def test_audit_apply_report_flags_leaky_only_additions(
    tmp_path: Path,
) -> None:
    tasks_dir = tmp_path / "tasks"
    solution = (
        "diff --git a/foo.py b/foo.py\n"
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@ -1 +1,2 @@\n"
        "+self.reset_cached_state();\n"
    )
    task = load_tasks(_solution_task(tasks_dir, solution)).tasks[0]
    evaluator = _evaluator(tmp_path / "run", tasks_dir)
    report = _report(
        instruction_additions=[
            _addition("Call self.reset_cached_state(); before returning.")
        ]
    )
    outcome = evaluator._apply_report(
        task,
        report,
        trial_dir=str(tmp_path / "trial"),
        report_source="audit.json",
        parse_error=None,
    )
    assert outcome["status"] == "no_effective_changes"
    assert outcome["fixed_task"]["instruction_additions_applied"] == 0
    assert outcome["leak_check"]["ok"] is False


def test_fake_user_response_audit_points_at_report() -> None:
    message = fake_user_response_audit(conversation=cast(BaseConversation, Mock()))
    assert "/audit/audit.json" in message
    assert "finish" in message


def test_audit_parser_exposes_prompt_flag() -> None:
    args = build_audit_parser().parse_args(
        [
            "llm.json",
            "--tasks-path",
            "/tmp/tasks",
            "--audit-prompt-path",
            "/tmp/audit.j2",
        ]
    )
    assert args.audit_prompt_path == "/tmp/audit.j2"


def test_materialize_unsolvable_copies_original_task(tmp_path: Path) -> None:
    task = load_tasks(
        write_task(tmp_path / "tasks", "task-a", instruction="Original.")
    ).tasks[0]
    report = AuditReport.model_validate(
        {
            "verdict": "unsolvable",
            "summary": "The image cannot build the project.",
            "findings": [
                {
                    "category": "environment",
                    "severity": "blocker",
                    "evidence": "toolchain missing",
                    "proposed_fix": "rebuild the image",
                }
            ],
            "instruction_additions": [_addition("Should be ignored.")],
        }
    )
    result = materialize_fixed_task(task, report, fixed_tasks_root=tmp_path / "fixed")
    target = Path(result["fixed_task_path"])
    assert (target / "instruction.md").read_text() == "Original."
    assert result["instruction_additions_applied"] == 0
