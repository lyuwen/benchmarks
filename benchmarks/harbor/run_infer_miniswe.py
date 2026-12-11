"""mini-swe-agent inference entry point for Harbor-format tasks.

Harbor's ``Evaluation`` keeps task loading, workspace provisioning (task env,
cpus/memory, healthcheck, network policy), collect hooks, artifacts, the
verifier, retries/resume and aggregation. Only the per-instance agent loop is
delegated to mini-swe-agent, which drives the already-provisioned container
through the OpenHands workspace API. The candidate patch is mini's own
submission.

Usage::

    uv run harbor-infer-miniswe .llm_config/model.json \\
      --tasks-path thirdparty/deep-swe/tasks --n-limit 1 --num-workers 1
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from omegaconf import OmegaConf
from pydantic import Field

from benchmarks.harbor.run_infer import (
    AGENT_STATUS_COMPLETED,
    AGENT_STATUS_ERROR,
    AGENT_STATUS_TIMEOUT,
    GIT_FINALIZE,
    AgentPhase,
    HarborEvaluation,
    HarborTask,
    build_parser,
    task_base_commit,
)
from benchmarks.utils.critics import create_critic
from benchmarks.utils.evaluation_utils import (
    construct_eval_output_dir,
    get_default_on_result_writer,
)
from benchmarks.utils.miniswe import (
    MiniRolloutSettings,
    add_mini_common_args,
    mini_progress_console,
    mini_progress_path,
    require_miniswe,
    resolve_bash_env_file,
    resolve_context_budget,
    run_mini_rollout,
    validate_mini_args,
)
from benchmarks.utils.miniswe.history import (
    build_export_messages,
    normalize_export_trajectories,
    normalize_messages,
)
from benchmarks.utils.mirror_config import get_mirror_env_commands
from benchmarks.utils.models import EvalInstance, EvalMetadata
from openhands.sdk import LLM, get_logger
from openhands.sdk.workspace import RemoteWorkspace


logger = get_logger(__name__)


class HarborMiniEvaluation(HarborEvaluation):
    """Harbor evaluator whose per-instance agent loop is mini-swe-agent."""

    mini_cost_limit: float = Field(
        default=0.0,
        description="Stop a rollout after this cost in USD (0 disables the limit)",
    )
    mini_command_timeout: int = Field(
        default=60, description="Per-command timeout inside the task container"
    )
    mini_bash_env_file: str | None = Field(
        default=None,
        description=(
            "Optional rc file exported as BASH_ENV for non-login bash. Off by "
            "default: Harbor images are expected to expose their task "
            "environment already"
        ),
    )

    mini_condenser: Literal["none", "replay"] = Field(
        default="none",
        description=(
            "Request-view context condenser: 'replay' summarizes a "
            "token-budgeted forgotten span by replaying its real "
            "messages; 'none' keeps the existing behavior."
        ),
    )
    mini_condenser_config: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Replay condenser options (threshold_ratio, max_tokens, "
            "retain_ratio, retain_tokens, keep_first, ...)."
        ),
    )
    mini_progress: Literal["console", "file", "none"] = Field(
        default="console",
        description=(
            "Live rollout progress: 'console' writes a per-instance progress "
            "file and mirrors lines to the console, 'file' writes the file "
            "only, 'none' disables progress output"
        ),
    )
    mini_tool_result_pruning: bool | None = Field(
        default=None,
        description=(
            "Deterministic request-time tool-result pruning (OpenHands pruner "
            "shape: head + marker + tail, OH_TOOL_RESULT_PRUNER_* budgets). "
            "Default: off (opt-in); the transcript keeps raw_output."
        ),
    )

    def _capture_conversation_archive(
        self, workspace: RemoteWorkspace, instance: EvalInstance
    ) -> None:
        # A mini rollout never creates the agent-server conversation store.
        logger.debug("[child] mini rollout has no conversation archive to capture")

    def _prepare_repo(
        self, workspace: RemoteWorkspace, workdir: str, base_commit: str
    ) -> None:
        """Reset the task checkout to the declared baseline, if present."""
        safe = workspace.execute_command(
            "git config --global --add safe.directory '*'", cwd=workdir
        )
        if safe.exit_code != 0:
            logger.debug("Could not mark git safe.directory: %s", safe.stderr)
        resolved = workspace.execute_command(
            f"git rev-parse {base_commit}^{{commit}}", cwd=workdir
        )
        if resolved.exit_code != 0:
            raise RuntimeError(
                f"Base commit {base_commit} is not present in {workdir}: "
                f"{(resolved.stderr or resolved.stdout).strip()[:1000]}"
            )
        reset = workspace.execute_command(
            f"git reset --hard {base_commit}", cwd=workdir
        )
        if reset.exit_code != 0:
            raise RuntimeError(
                f"Failed to reset {workdir} to {base_commit}: "
                f"{(reset.stderr or reset.stdout).strip()[:1000]}"
            )

    def _capture_baseline_untracked(
        self, task: HarborTask, workspace: RemoteWorkspace, settings: dict[str, Any]
    ) -> set[str]:
        del task, workspace, settings
        return set()

    def _finalize_before_collect(
        self,
        task: HarborTask,
        workspace: RemoteWorkspace,
        instance: EvalInstance,
        trial_dir: str,
        settings: dict[str, Any],
        baseline_untracked: set[str] | None = None,
    ) -> dict[str, Any]:
        del task, workspace, instance, trial_dir, settings, baseline_untracked
        return {"status": "skipped", "reason": "mini finalizes inside its agent phase"}

    def _finalize_repo(self, workspace: RemoteWorkspace, workdir: str) -> None:
        """Commit mini's worktree changes so Harbor collect hooks can diff them."""
        outcome = workspace.execute_command(GIT_FINALIZE, cwd=workdir)
        if outcome.exit_code != 0:
            logger.debug("git finalize after mini rollout failed: %s", outcome.stderr)

    def _run_agent_phase(
        self,
        task: HarborTask,
        workspace: RemoteWorkspace,
        instance: EvalInstance,
        trial_dir: str,
    ) -> AgentPhase:
        del trial_dir
        settings = dict(self._trial_settings.get(instance.id, {}))
        workdir = str(
            settings.get("workdir") or getattr(workspace, "working_dir", "/") or "/"
        )
        base_commit = task_base_commit(task)
        if base_commit is not None:
            self._prepare_repo(workspace, workdir, base_commit)

        timeout = self.metadata.conversation_timeout or self._agent_timeout(task)
        trace_path = os.path.join(
            self.metadata.eval_output_dir,
            "miniswe_traces",
            f"{instance.id}.attempt{self.current_attempt}.{uuid.uuid4().hex[:8]}.json",
        )
        mini_settings = MiniRolloutSettings(
            cwd=workdir,
            step_limit=self.metadata.max_iterations,
            cost_limit=self.mini_cost_limit,
            timeout_seconds=int(timeout) if timeout else None,
            command_timeout=self.mini_command_timeout,
            bash_env_file=resolve_bash_env_file(self.mini_bash_env_file),
            condenser=self.mini_condenser,
            condenser_config=self.mini_condenser_config,
            context_budget_tokens=resolve_context_budget(self.metadata.llm),
            tool_result_pruning=self.mini_tool_result_pruning,
            trace_path=trace_path,
            progress_path=mini_progress_path(
                self.mini_progress, self.metadata.eval_output_dir, instance.id
            ),
            progress_console=mini_progress_console(self.mini_progress),
            instance_id=instance.id,
            attempt=self.current_attempt,
        )
        started = time.monotonic()
        rollout = run_mini_rollout(
            llm=self.metadata.llm,
            workspace=workspace,
            instruction=task.instruction,
            settings=mini_settings,
            rollout_key=str(uuid.uuid4()),
        )
        duration = time.monotonic() - started

        if rollout.status == "Submitted":
            status = AGENT_STATUS_COMPLETED
            error = None
        elif rollout.status == "TimeExceeded":
            status = AGENT_STATUS_TIMEOUT
            error = f"mini rollout exceeded its {timeout}s budget"
        else:
            status = AGENT_STATUS_ERROR
            error = f"mini rollout ended with status {rollout.status!r}"

        if base_commit is not None:
            self._finalize_repo(workspace, workdir)

        model_view = getattr(rollout, "model_view_messages", None)
        trajectories = getattr(rollout, "trajectories", None)
        history_extra = {
            "miniswe": {
                "status": rollout.status,
                "n_calls": rollout.n_calls,
                "cost": rollout.cost,
                "duration_seconds": rollout.duration_seconds,
                "model": rollout.model.model_dump()
                if hasattr(rollout.model, "model_dump")
                else {},
                "trace_path": rollout.trace_path,
                "tool_result_pruning": rollout.tool_result_pruning,
                "condenser": getattr(rollout, "condenser", None),
                "model_view_messages": (
                    normalize_messages(model_view) if model_view else None
                ),
                "submission_bytes": len(rollout.submission),
            },
            "git_patch": rollout.submission,
        }
        logger.info(
            "Mini rollout finished for %s: status=%s calls=%s submission=%d bytes",
            instance.id,
            rollout.status,
            rollout.n_calls,
            len(rollout.submission),
        )
        return AgentPhase(
            status=status,
            error=error,
            duration_sec=duration,
            messages=build_export_messages(
                rollout.messages,
                trajectories,
                with_loss_mask=trajectories is not None,
            ),
            trajectories=normalize_export_trajectories(trajectories or []),
            tools=rollout.tools,
            metrics=rollout.metrics,
            timeout_sec=timeout,
            history_extra=history_extra,
        )


def build_harbor_mini_parser():
    """Parser for ``harbor-infer-miniswe`` (Harbor args + mini args)."""
    parser = build_parser()
    add_mini_common_args(parser)
    group = parser.add_argument_group("mini context")
    group.add_argument(
        "--mini-tool-result-pruning",
        choices=["auto", "on", "off"],
        default="auto",
        help=(
            "Deterministic request-time tool-result pruning (head + marker + tail, "
            "OH_TOOL_RESULT_PRUNER_* budgets). Default: off (opt-in); enable with "
            "'on' or HARBOR_MINI_TOOL_RESULT_PRUNING=1. The stored transcript "
            "keeps full raw_output."
        ),
    )
    return parser


def main() -> None:
    parser = build_harbor_mini_parser()
    args = parser.parse_args()
    if (
        args.use_legacy_tools
        or args.smart_fake_user
        or args.bind_dev_sdk
        or args.terminal_type != "auto"
    ):
        parser.error(
            "--use-legacy-tools, --smart-fake-user, --bind-dev-sdk and "
            "--terminal-type are OpenHands-agent options and only apply to "
            "harbor-infer"
        )
    from benchmarks.harbor.run_infer import _preflight_docker, _validate_cli

    _validate_cli(args)
    validate_mini_args(parser, args)
    _preflight_docker()
    require_miniswe()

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
    # All trial/verifier bind mounts are passed to Docker; a relative
    # output dir would become an invalid named-volume source.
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
        dataset_split=args.split or "",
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
        workspace_type="docker",
        conversation_timeout=args.conversation_timeout
        or getattr(args, "agent_timeout", None),
        condenser="none",
    )
    evaluator = HarborMiniEvaluation(
        metadata=metadata,
        num_workers=args.num_workers,
        tasks_path=str(tasks_path),
        docker_image_prefix=args.docker_image_prefix,
        agent_plugin_image=args.agent_plugin_image,
        agent_plugin_image_musl=args.agent_plugin_image_musl,
        verifier_enabled=not args.skip_verifier,
        allow_shared_verifier_network_mismatch=(
            args.allow_shared_verifier_network_mismatch
        ),
        primary_reward_key=args.primary_reward_key,
        workspace_memory_limit=args.workspace_memory_limit,
        agent_timeout_override=args.agent_timeout,
        verifier_timeout_override=args.verifier_timeout,
        detach_docker_logs=not args.no_detach_docker_logs,
        mini_cost_limit=args.mini_cost_limit,
        mini_command_timeout=args.mini_command_timeout,
        mini_bash_env_file=resolve_bash_env_file(args.mini_bash_env_file),
        mini_condenser=args.mini_condenser,
        mini_condenser_config=args.mini_condenser_config,
        mini_progress=args.mini_progress,
        mini_tool_result_pruning=(
            None
            if args.mini_tool_result_pruning == "auto"
            else args.mini_tool_result_pruning == "on"
        ),
    )
    evaluator.run(on_result=get_default_on_result_writer(evaluator.output_path))
    logger.info("Harbor mini-swe-agent evaluation completed!")


if __name__ == "__main__":
    main()
