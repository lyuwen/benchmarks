"""Round 1 of the Harbor self-containment workflow: privileged audit.

The audit agent runs in the task image with the full task definition (including
``solution/`` and ``tests/``) available under ``/audit/task``.  It writes a
structured report to ``/audit/audit.json``; this runner validates the report,
runs the instruction leak guard, and materializes a *fixed* task directory for
round 2:

    <audit-output>/fixed_tasks/<relative-path>/

The fixed task excludes ``solution/`` and contains only the original
instruction plus test-evidenced additions, applied verifier fixes, and any
allowlisted task overrides.  Round 2 is the ordinary ``harbor-infer`` entry
point pointed at ``fixed_tasks/``; it starts a fresh container and runs the
Harbor verifier after the solver finishes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, cast

from jinja2 import Environment, FileSystemLoader
from omegaconf import OmegaConf
from pydantic import Field, PrivateAttr

from benchmarks.harbor.audit import (
    AuditReport,
    AuditValidationError,
    materialize_fixed_task,
    materialize_passthrough_task,
    parse_audit_json,
)
from benchmarks.harbor.run_infer import (
    AgentPhase,
    HarborEvaluation,
    HarborTask,
    _relative_to_run_dir,
    _write_history,
    build_parser,
)
from benchmarks.harbor.workspace import HarborDockerWorkspace
from benchmarks.utils.args_parser import get_parser  # noqa: F401 - typing helper
from benchmarks.utils.critics import create_critic
from benchmarks.utils.evaluation_utils import (
    construct_eval_output_dir,
    get_default_on_result_writer,
)
from benchmarks.utils.fake_user_response import FakeUserResponseFn
from benchmarks.utils.mirror_config import get_mirror_env_commands
from benchmarks.utils.models import EvalInstance, EvalMetadata, EvalOutput
from openhands.sdk import LLM, BaseConversation, get_logger


logger = get_logger(__name__)

DEFAULT_AUDIT_PROMPT_PATH = (
    Path(__file__).resolve().parent / "prompts" / "audit-self-contained.j2"
)
AUDIT_TASK_DIR = "/audit/task"
AUDIT_REPORT_PATH = "/audit/audit.json"

_finish_scan_re = re.compile(r'"message"\s*:\s*"(.*?)"', re.DOTALL)


def fake_user_response_audit(conversation: BaseConversation) -> str:
    """Nudge an auditor toward its terminal action instead of more fixing.

    The default response tells the agent to keep fixing and finish with a
    solution.  An auditor must instead finish the audit JSON and call the
    finish tool with a summary.
    """
    del conversation
    return (
        "Continue the audit. Your deliverable is the JSON report at "
        f"{AUDIT_REPORT_PATH}. When it is written and internally consistent, "
        "call the finish tool with a short summary; do not stop with a plain "
        "text message. Do not modify repository source code."
    )


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _list_files(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )


def render_audit_instruction(
    task: HarborTask,
    *,
    template_path: Path,
    workdir: str,
) -> str:
    """Render the audit prompt from the task definition and privileged files."""
    tests_dir = task.path / "tests"
    solution_dir = task.path / "solution"

    test_files = _list_files(tests_dir)
    solution_files = _list_files(solution_dir)
    test_script_content = _read_text(tests_dir / task.test_script)
    task_toml = _read_text(task.path / "task.toml")

    environment = Environment(
        loader=FileSystemLoader(str(template_path.parent)),
        autoescape=False,
    )
    template = environment.get_template(template_path.name)
    return template.render(
        task_id=task.id,
        workdir=workdir,
        instruction=task.instruction,
        task_toml=task_toml,
        test_script=task.test_script,
        test_script_content=test_script_content,
        test_files="\n".join(f"- `tests/{name}`" for name in test_files)
        or "(no files)",
        solution_files="\n".join(f"- `solution/{name}`" for name in solution_files)
        or "(no solution directory)",
    )


def extract_finish_message(phase: AgentPhase) -> str:
    """Return the text of the agent's last finish tool call, if any."""
    for event in reversed(list(phase.events)):
        action = getattr(event, "action", None)
        if action is not None and type(action).__name__ == "FinishAction":
            message = getattr(action, "message", None)
            if message:
                return str(message)

    for message in reversed(list(phase.messages)):
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            if function.get("name") != "finish":
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    match = _finish_scan_re.search(function.get("arguments", ""))
                    if match:
                        return match.group(1)
                    continue
            if isinstance(arguments, dict) and arguments.get("message"):
                return str(arguments["message"])
    return ""


def _parse_report_text(text: str) -> AuditReport:
    return parse_audit_json(text)


def collect_audit_report(
    workspace: HarborDockerWorkspace,
    phase: AgentPhase,
    trial_dir: str | Path,
) -> tuple[AuditReport | None, str, str | None]:
    """Read the audit report from the container file, else the finish message.

    Returns ``(report, source, error)``.  The raw text is persisted next to the
    trial history for debugging even when parsing fails.
    """
    trial_path = Path(trial_dir)
    trial_path.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    exists = workspace.execute_command(f"test -f {AUDIT_REPORT_PATH}", timeout=30)
    if exists.exit_code == 0:
        raw_path = trial_path / "audit.json"
        try:
            workspace.download_file(AUDIT_REPORT_PATH, raw_path)
            raw = raw_path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001 - fall back to finish message
            errors.append(f"could not download {AUDIT_REPORT_PATH}: {exc}")
        else:
            try:
                return _parse_report_text(raw), "audit.json", None
            except Exception as exc:  # noqa: BLE001 - try finish message next
                errors.append(f"invalid {AUDIT_REPORT_PATH}: {exc}")
    else:
        errors.append(f"{AUDIT_REPORT_PATH} was not written")

    finish_message = extract_finish_message(phase)
    if finish_message:
        (trial_path / "audit-finish-message.txt").write_text(
            finish_message, encoding="utf-8"
        )
        try:
            return _parse_report_text(finish_message), "finish_message", None
        except Exception as exc:  # noqa: BLE001 - report parse failure
            errors.append(f"could not parse finish message as audit JSON: {exc}")

    return None, "none", "; ".join(errors) or "no audit report found"


class HarborAuditEvaluation(HarborEvaluation):
    """Audit round: privileged inspection, no verifier, fixed-task output."""

    audit_prompt_path: str = Field(default=str(DEFAULT_AUDIT_PROMPT_PATH))
    materialize_fixed_tasks: bool = Field(default=True)
    enforce_instruction_leak_check: bool = Field(default=True)
    fixed_tasks_subdir: str = Field(default="fixed_tasks")
    audits_subdir: str = Field(default="audits")

    _audit_workdirs: dict[str, str] = PrivateAttr(default_factory=dict)

    # -- run metadata ------------------------------------------------------

    def _run_settings(self) -> dict[str, Any]:
        settings = super()._run_settings()
        prompt_path = Path(self.audit_prompt_path)
        prompt_digest = (
            hashlib.sha256(prompt_path.read_bytes()).hexdigest()
            if prompt_path.is_file()
            else ""
        )
        settings.update(
            {
                "workflow_stage": "audit",
                "audit_prompt": prompt_path.name,
                "audit_prompt_sha256": prompt_digest,
                "enforce_instruction_leak_check": (self.enforce_instruction_leak_check),
                "materialize_fixed_tasks": self.materialize_fixed_tasks,
            }
        )
        return settings

    # -- stage hooks -------------------------------------------------------

    def _instruction_for_agent(self, task: HarborTask, instance: EvalInstance) -> str:
        workdir = self._audit_workdirs.get(
            instance.id,
            task.config.environment.workdir or "the task image working directory",
        )
        return render_audit_instruction(
            task,
            template_path=Path(self.audit_prompt_path),
            workdir=workdir,
        )

    def _fake_user_response_fn(self) -> FakeUserResponseFn | None:
        return fake_user_response_audit

    # -- workspace ---------------------------------------------------------

    def prepare_workspace(
        self,
        instance: EvalInstance,
        resource_factor: int = 1,
        forward_env: list[str] | None = None,
    ) -> Any:
        workspace = cast(
            HarborDockerWorkspace,
            super().prepare_workspace(
                instance,
                resource_factor=resource_factor,
                forward_env=forward_env,
            ),
        )
        task = self._task_for_instance(instance)
        try:
            if not isinstance(workspace, HarborDockerWorkspace):
                raise RuntimeError("audit workspace must be a HarborDockerWorkspace")
            workspace.execute_command("mkdir -p /audit && chmod 777 /audit", timeout=60)
            # The audit agent gets the complete task, including solution and
            # tests; the solver pass never sees this directory.
            workspace.upload_dir(task.path, AUDIT_TASK_DIR)
            # Stage the verifier's conventional paths so the auditor can run
            # tests/test.sh as written against the base (and a scratch copy of
            # the reference) to gather empirical evidence.
            if task.tests_dir.is_dir():
                workspace.upload_dir(task.tests_dir, "/tests")
            workspace.execute_command(
                "mkdir -p /logs/verifier && chmod 777 /logs/verifier", timeout=60
            )
        except BaseException:
            try:
                workspace.cleanup()
            except Exception:  # pragma: no cover - best effort
                logger.warning(
                    "Audit workspace cleanup after upload failure failed",
                    exc_info=True,
                )
            raise

        settings = self._trial_settings.get(instance.id, {})
        self._audit_workdirs[instance.id] = str(
            settings.get("workdir") or getattr(workspace, "working_dir", "/") or "/"
        )
        return workspace

    # -- evaluation --------------------------------------------------------

    def _apply_report(
        self,
        task: HarborTask,
        report: AuditReport | None,
        *,
        trial_dir: str,
        report_source: str,
        parse_error: str | None,
    ) -> dict[str, Any]:
        fixed_root = Path(self.metadata.eval_output_dir) / self.fixed_tasks_subdir
        fixed: dict[str, Any] | None = None
        status = "fallback"
        error = parse_error

        if not self.materialize_fixed_tasks:
            status = "not_materialized"
        elif report is None:
            fixed = materialize_passthrough_task(task, fixed_tasks_root=fixed_root)
            status = "fallback"
        else:
            try:
                fixed = materialize_fixed_task(
                    task,
                    report,
                    fixed_tasks_root=fixed_root,
                    enforce_leak_check=self.enforce_instruction_leak_check,
                )
            except AuditValidationError as exc:
                error = str(exc)
                fixed = materialize_passthrough_task(task, fixed_tasks_root=fixed_root)
                status = "invalid_report"
            except Exception as exc:  # noqa: BLE001 - materialization failure
                error = f"{type(exc).__name__}: {exc}"
                fixed = materialize_passthrough_task(task, fixed_tasks_root=fixed_root)
                status = "materialization_error"
            else:
                if report.verdict == "unsolvable":
                    status = "unsolvable"
                elif report.verdict == "self_contained":
                    status = "self_contained"
                elif not (
                    fixed.get("instruction_changed")
                    or fixed.get("test_fixes_applied")
                    or fixed.get("task_overrides_applied")
                ):
                    # Every proposed addition was dropped by the leak guard and
                    # there were no other effective fixes.
                    status = "no_effective_changes"
                else:
                    status = "applied"

        if fixed is not None:
            fixed["fixed_task_path"] = _relative_to_run_dir(
                fixed["fixed_task_path"], self.metadata.eval_output_dir
            )
            fixed["fixed_tasks_root"] = _relative_to_run_dir(
                fixed_root, self.metadata.eval_output_dir
            )

        outcome = {
            "status": status,
            "error": error,
            "report_source": report_source,
            "report": report.model_dump(mode="json") if report is not None else None,
            "fixed_task": fixed,
        }
        if report is not None and fixed is not None:
            outcome["leak_check"] = fixed.get("leak_check")
        self._write_audit_record(task, trial_dir, outcome)
        return outcome

    def _write_audit_record(
        self, task: HarborTask, trial_dir: str, outcome: dict[str, Any]
    ) -> None:
        audits_dir = Path(self.metadata.eval_output_dir) / self.audits_subdir
        audits_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "instance_id": task.id,
            "task_id": task.id,
            "relative_path": task.relative_path,
            "trial_dir": _relative_to_run_dir(trial_dir, self.metadata.eval_output_dir),
            **outcome,
        }
        (audits_dir / f"{task.id}.json").write_text(
            json.dumps(record, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def evaluate_instance(self, instance: EvalInstance, workspace: Any) -> EvalOutput:
        task = self._task_for_instance(instance)
        trial_dir = self._active_trial_dirs.get(instance.id) or self._begin_trial(
            instance
        )
        settings = dict(self._trial_settings.get(instance.id, {}))
        assert isinstance(workspace, HarborDockerWorkspace)

        instruction = self._instruction_for_agent(task, instance)
        phase = self._run_agent_phase(task, workspace, instance, trial_dir)
        report, report_source, parse_error = collect_audit_report(
            workspace, phase, trial_dir
        )
        outcome = self._apply_report(
            task,
            report,
            trial_dir=trial_dir,
            report_source=report_source,
            parse_error=parse_error,
        )

        test_result = {
            "audit": outcome,
            "agent": {
                "status": phase.status,
                "error": phase.error,
                "duration_sec": round(phase.duration_sec, 3),
                "timeout_sec": phase.timeout_sec,
            },
            "trial": {
                "instance_id": instance.id,
                "attempt": self.current_attempt,
                "trial_dir": _relative_to_run_dir(
                    trial_dir, self.metadata.eval_output_dir
                ),
                "image": settings.get("image"),
                "image_digest": settings.get("image_digest"),
                "workdir": settings.get("workdir"),
                "network_mode": settings.get("network_mode"),
                "effective_settings": settings,
            },
            "task": {
                "task_id": task.id,
                "relative_path": task.relative_path,
                "schema_version": task.config.schema_version,
                "fingerprint": task.fingerprint,
            },
        }
        history_dump = {
            "instance_id": instance.id,
            "messages": phase.messages,
            "model": self.metadata.llm.model,
            "tools": phase.tools,
            "temperature": self.metadata.llm.temperature,
            "top_p": self.metadata.llm.top_p,
            "test_result": test_result,
            "trajectories": phase.trajectories,
        }
        history_dump.update(phase.history_extra)
        _write_history(trial_dir, history_dump)

        logger.info(
            "Audit %s finished: agent=%s verdict=%s fixed=%s",
            instance.id,
            phase.status,
            report.verdict if report is not None else "missing",
            outcome["status"],
        )
        return EvalOutput(
            instance_id=instance.id,
            attempt=self.current_attempt,
            test_result=test_result,
            instruction=instruction,
            error=None,
            history=phase.events,
            metrics=phase.metrics,
            instance=instance.data,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_audit_parser():
    parser = build_parser()
    parser.add_argument(
        "--audit-prompt-path",
        type=str,
        default=str(DEFAULT_AUDIT_PROMPT_PATH),
        help=(
            "Jinja template for the privileged audit prompt "
            "(default: benchmarks/harbor/prompts/audit-self-contained.j2)."
        ),
    )
    return parser


def main() -> None:
    parser = build_audit_parser()
    args = parser.parse_args()

    from benchmarks.harbor.run_infer import _preflight_docker, _validate_cli

    _validate_cli(args)
    _preflight_docker()

    llm_config_path = args.llm_config_path
    if not os.path.isfile(llm_config_path):
        raise ValueError(f"LLM config file {llm_config_path} does not exist")
    llm_config = json.dumps(
        OmegaConf.to_container(OmegaConf.load(llm_config_path), resolve=True)
    )
    llm = LLM.model_validate_json(llm_config)
    logger.info("Using LLM config: %s", llm.model_dump_json(indent=2))

    tasks_path = Path(args.tasks_path).resolve()
    dataset_label = args.dataset or tasks_path.name
    output_base = os.path.abspath(args.output_dir)
    structured_output_dir = construct_eval_output_dir(
        base_dir=output_base,
        dataset_name=dataset_label.replace("/", "__"),
        model_name=llm.model,
        max_iterations=args.max_iterations,
        eval_note=args.note,
    )

    critic = create_critic(args)
    metadata = EvalMetadata(
        llm=llm,
        dataset=dataset_label,
        dataset_split=args.split,
        max_iterations=args.max_iterations,
        eval_output_dir=structured_output_dir,
        details=None,
        prompt_path=None,
        eval_limit=args.n_limit,
        env_setup_commands=get_mirror_env_commands()
        + ["export PIP_CACHE_DIR=~/.cache/pip"],
        max_attempts=args.max_attempts,
        critic=critic,
        selected_instances_file=args.select,
        max_retries=args.max_retries,
        workspace_type=args.workspace,
        conversation_timeout=args.conversation_timeout,
        condenser=args.condenser,
        condenser_config=args.condenser_config,
    )

    evaluator = HarborAuditEvaluation(
        metadata=metadata,
        num_workers=args.num_workers,
        tasks_path=str(tasks_path),
        docker_image_prefix=args.docker_image_prefix,
        agent_plugin_image=args.agent_plugin_image,
        agent_plugin_image_musl=args.agent_plugin_image_musl,
        verifier_enabled=False,
        # The audit does not execute the verifier; a task whose shared
        # verifier wants a different network mode must still be auditable.
        allow_shared_verifier_network_mismatch=True,
        primary_reward_key=args.primary_reward_key,
        workspace_memory_limit=args.workspace_memory_limit,
        agent_timeout_override=args.agent_timeout,
        verifier_timeout_override=args.verifier_timeout,
        detach_docker_logs=not args.no_detach_docker_logs,
        use_legacy_tools=args.use_legacy_tools,
        include_finalize_instructions=False,
        terminal_type=args.terminal_type,
        smart_fake_user=False,
        bind_dev_sdk=args.bind_dev_sdk,
        audit_prompt_path=args.audit_prompt_path,
    )
    evaluator.run(on_result=get_default_on_result_writer(evaluator.output_path))

    logger.info("Harbor self-containment audit completed!")
    logger.info(
        "Round 2 (fresh containers) solves the fixed tasks: "
        "harbor-infer <llm-config> --tasks-path %s --output-dir <new-output>",
        Path(structured_output_dir) / "fixed_tasks",
    )


if __name__ == "__main__":
    main()
