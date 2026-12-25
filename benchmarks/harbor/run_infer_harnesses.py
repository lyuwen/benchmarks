"""Blackbox-harness inference entry point for Harbor-format tasks.

Unlike ``harbor-infer`` (OpenHands agent through an injected agent server) and
``harbor-infer-miniswe`` (mini-swe-agent driving the workspace), this entry
point runs an external agent CLI *inside* the Harbor task container: Claude Code
or DeepSeek Harness. The harness's model traffic is routed through the
``rollout-manager`` proxy, whose trajectory export is written next to the
evaluation outputs. Harbor's own collect hooks, artifacts, and verifier run
unchanged afterwards.

Usage::

    uv run harbor-infer-harnesses .llm_config/model.json \\
      --tasks-path thirdparty/deep-swe/tasks --harness claude-code \\
      --n-limit 1 --num-workers 1 --agent-timeout 7200
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import Field, PrivateAttr

from benchmarks.harbor.judge import STATUS_SCORED  # noqa: F401 - re-exported
from benchmarks.harbor.run_infer import (
    AGENT_STATUS_COMPLETED,
    AGENT_STATUS_ERROR,
    AGENT_STATUS_TIMEOUT,
    AgentPhase,
    HarborEvaluation,
    HarborTask,
    build_parser,
    task_base_commit,
)
from benchmarks.harbor.task import HarborTaskError
from benchmarks.utils.args_parser import get_parser  # noqa: F401 - typing helper
from benchmarks.utils.critics import create_critic
from benchmarks.utils.evaluation_utils import (
    construct_eval_output_dir,
    get_default_on_result_writer,
)
from benchmarks.utils.harnesses import (
    HarnessConfig,
    add_harness_args,
    configure_harness_workflow_in_memory,
    ensure_distribution,
    validate_harness_args,
)
from benchmarks.utils.harnesses.llm_config import build_harness_config
from benchmarks.utils.harnesses.rollout import RolloutManager
from benchmarks.utils.harnesses.runner import (
    HarnessRunRequest,
    env_from_setup_commands,
    prepare_rollout_manager,
    rollout_manager_endpoint,
    run_harness_instance,
)
from benchmarks.utils.harnesses.workspace import DockerContainerWorkspace
from benchmarks.utils.mirror_config import get_mirror_env_commands
from benchmarks.utils.models import EvalInstance, EvalMetadata
from openhands.sdk import get_logger
from openhands.sdk.workspace import RemoteWorkspace
from openhands.workspace.docker.network_policy import AllowedEndpoint


logger = get_logger(__name__)


def _harness_unsupported(task: HarborTask) -> str | None:
    """Return why this task cannot run a blackbox harness, or None.

    Non-public agent networking is supported: the rollout-manager endpoint is
    added to the task's policy as an exact infrastructure exception. A declared
    ``[metadata].base_commit_hash`` is preferred, but datasets such as
    SWE-bench Pro omit it; the harness phase resolves the image's checked-out
    HEAD as the baseline in that case. Verifier phase/network validation still
    happens in HarborEvaluation.
    """
    del task
    return None


def _synthesize_git_baseline(
    workspace: RemoteWorkspace, workdir: str, task_id: str
) -> str:
    """Create a single-commit git baseline for a gitless task image.

    The commit captures only the image's current working tree: no upstream
    history, remotes, or fix commits are exposed to the agent. Returns the new
    commit hash.
    """
    if (workdir.strip().rstrip("/") or "/") == "/":
        raise HarborTaskError(
            f"task {task_id!r} has no [metadata].base_commit_hash and no readable "
            "git repository; refusing to create a synthetic baseline at the "
            f"filesystem root ({workdir!r}). Set [environment].workdir to the task "
            "working directory or provide a git repository."
        )
    command = (
        "git init -q && "
        "git add -A && "
        "git -c user.name='Harbor Evaluation' "
        "-c user.email='harbor@localhost' "
        "-c commit.gpgsign=false "
        "commit --no-verify -q -m 'harbor synthetic baseline' && "
        "git rev-parse HEAD"
    )
    result = workspace.execute_command(command, cwd=workdir)
    commit = (result.stdout or "").strip()
    if result.exit_code != 0 or not commit:
        raise HarborTaskError(
            f"task {task_id!r} has no [metadata].base_commit_hash, no readable "
            "git repository, and creating a synthetic baseline at "
            f"{workdir} failed: "
            f"{(result.stderr or result.stdout).strip()[:1000]}"
        )
    return commit


class HarborHarnessEvaluation(HarborEvaluation):
    """Harbor evaluator whose per-instance agent loop is a blackbox harness."""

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
        return {"status": "skipped", "reason": "harness runner owns finalization"}

    harness_config: HarnessConfig = Field(default_factory=HarnessConfig)
    harness_synthetic_git_baseline: bool = Field(
        default=False,
        description=(
            "Create a single-commit git baseline in the task working directory "
            "when the task declares no [metadata].base_commit_hash and the image "
            "has no readable git repository. Off by default; the commit contains "
            "only the image's current working tree."
        ),
    )

    _prepared_managers: dict[str, tuple[RolloutManager, str]] = PrivateAttr(
        default_factory=dict
    )

    def _include_provider_egress(self) -> bool:
        return False

    def _prepare_network_infrastructure(
        self, task: HarborTask, instance: EvalInstance
    ) -> tuple[tuple[AllowedEndpoint, ...], dict[str, str]]:
        del task
        manager, host = prepare_rollout_manager(
            instance_id=instance.id,
            attempt=self.current_attempt,
            output_dir=self.metadata.eval_output_dir,
            config=self.harness_config,
            llm=self.metadata.llm,
            routing_key=self.rollout_routing_key(),
        )
        try:
            endpoint = rollout_manager_endpoint(host, manager.port)
        except BaseException:
            manager.stop()
            raise
        self._prepared_managers[instance.id] = (manager, host)
        return (endpoint,), {}

    def _cleanup_network_infrastructure(self, instance: EvalInstance) -> None:
        prepared = self._prepared_managers.pop(instance.id, None)
        if prepared is not None:
            prepared[0].stop()

    def _capture_conversation_archive(
        self, workspace: RemoteWorkspace, instance: EvalInstance
    ) -> None:
        # A harness writes its rollout export itself; there is no agent-server
        # conversation store to archive.
        logger.debug("[child] harness run has no conversation archive to capture")

    def _validate_task_capabilities(self) -> None:
        super()._validate_task_capabilities()
        assert self._task_set is not None
        unsupported = []
        for task in self._task_set.tasks:
            reason = _harness_unsupported(task)
            if reason is not None:
                unsupported.append((task.id, reason))
        if unsupported:
            task_id, reason = unsupported[0]
            raise HarborTaskError(
                f"{len(unsupported)} task(s) cannot run the "
                f"{self.harness_config.name!r} harness (first: {task_id!r}): "
                f"{reason}"
            )

    def _run_agent_phase(
        self,
        task: HarborTask,
        workspace: RemoteWorkspace,
        instance: EvalInstance,
        trial_dir: str,
    ) -> AgentPhase:
        del trial_dir
        settings = dict(self._trial_settings.get(instance.id, {}))
        prepared = self._prepared_managers.pop(instance.id, None)
        manager, manager_host = prepared if prepared is not None else (None, None)
        try:
            container_id = getattr(workspace, "container_id", None)
            if not container_id:
                raise RuntimeError("harness workspace has no running container")
            workdir = str(
                settings.get("workdir") or getattr(workspace, "working_dir", "/") or "/"
            )
            image = str(settings.get("image") or "")
            base_commit = task_base_commit(task)
            if base_commit is None:
                # SWE-bench Pro-style tasks omit [metadata].base_commit_hash and
                # use /app or /testbed rather than relying on the image WORKDIR.
                # Locate the repository and capture HEAD before the harness can
                # modify the worktree.
                discovered = workspace.execute_command(
                    'for d in "$PWD" /app /testbed; do '
                    'repo=$(git -C "$d" rev-parse --show-toplevel 2>/dev/null) '
                    '&& { printf "%s" "$repo"; exit 0; }; done; exit 1',
                    cwd=workdir,
                )
                repo_path = (discovered.stdout or "").strip()
                if discovered.exit_code != 0 or not repo_path:
                    if not self.harness_synthetic_git_baseline:
                        raise HarborTaskError(
                            f"task {task.id!r} has no [metadata].base_commit_hash "
                            "and no git repository is readable at the image working "
                            "directory, /app, or /testbed: "
                            f"{(discovered.stderr or discovered.stdout).strip()[:1000]} "
                            "(pass --harness-synthetic-git-baseline to create a "
                            "synthetic single-commit baseline from the image's "
                            "current working tree)"
                        )
                    base_commit = _synthesize_git_baseline(workspace, workdir, task.id)
                    logger.info(
                        "Synthesized runtime harness base commit for %s at %s: %s",
                        task.id,
                        workdir,
                        base_commit,
                    )
                else:
                    workdir = repo_path
                    head = workspace.execute_command("git rev-parse HEAD", cwd=workdir)
                    base_commit = (head.stdout or "").strip()
                    if head.exit_code != 0 or not base_commit:
                        raise HarborTaskError(
                            f"task {task.id!r} has no [metadata].base_commit_hash "
                            "and its repository HEAD is not a readable git commit: "
                            f"{(head.stderr or head.stdout).strip()[:1000]}"
                        )
                    logger.info(
                        "Resolved runtime harness base commit for %s from %s HEAD: %s",
                        task.id,
                        workdir,
                        base_commit,
                    )
            adapter = DockerContainerWorkspace.attach(
                image=image,
                container_id=container_id,
                working_dir=workdir,
            )
            timeout = self.metadata.conversation_timeout or self._agent_timeout(task)
            request = HarnessRunRequest(
                instance=instance,
                attempt=self.current_attempt,
                repo_path=workdir,
                base_commit=base_commit,
                instruction=task.instruction,
                output_dir=self.metadata.eval_output_dir,
                max_iterations=self.metadata.max_iterations,
                conversation_timeout=timeout,
                extra_env=env_from_setup_commands(self.metadata.env_setup_commands),
            )
            result = run_harness_instance(
                request,
                workspace=adapter,
                config=self.harness_config,
                llm=self.metadata.llm,
                manager=manager,
                proxy_host=manager_host,
            )
        finally:
            if manager is not None:
                manager.stop()

        history: dict[str, Any] = (
            result.history if isinstance(result.history, dict) else {}
        )
        raw_run = history.get("run")
        run_record: dict[str, Any] = raw_run if isinstance(raw_run, dict) else {}
        status = AGENT_STATUS_COMPLETED
        error: str | None = None
        exit_code = run_record.get("exit_code")
        if run_record.get("timed_out"):
            status = AGENT_STATUS_TIMEOUT
            error = f"harness timed out after {timeout}s"
        elif isinstance(exit_code, int) and exit_code != 0:
            status = AGENT_STATUS_ERROR
            error = f"harness exited with code {exit_code}"
        messages = history.get("messages") or []
        trajectories = history.get("trajectories") or []
        tools = history.get("tools") or []
        history_extra = {
            "harness": {
                "name": history.get("harness") or self.harness_config.name,
                "version": history.get("harness_version"),
                "install_version": history.get("harness_install_version"),
                "model": history.get("harness_model"),
                "upstream_model": history.get("upstream_model"),
                "run": run_record,
                "stats": history.get("stats"),
                "rollout_export": history.get("rollout_export"),
                "warnings": list(result.warnings),
                "history_path": result.history_path,
                "streamlined_history_path": result.streamlined_history_path,
            },
            "git_patch": result.git_patch,
        }
        logger.info(
            "Harness %s finished for %s: status=%s messages=%d patch=%d bytes",
            self.harness_config.name,
            instance.id,
            status,
            len(messages),
            len(result.git_patch),
        )
        return AgentPhase(
            status=status,
            error=error,
            duration_sec=float(run_record.get("duration_seconds") or 0.0),
            messages=list(messages),
            trajectories=list(trajectories),
            tools=list(tools),
            metrics=result.metrics,
            timeout_sec=timeout,
            history_extra=history_extra,
        )


def build_harbor_harness_parser():
    """Parser for ``harbor-infer-harnesses`` (Harbor args + harness args)."""
    parser = build_parser()
    add_harness_args(parser)
    parser.add_argument(
        "--harness-synthetic-git-baseline",
        action="store_true",
        default=False,
        help=(
            "If a task declares no [metadata].base_commit_hash and its image "
            "has no readable git repository, create a synthetic single-commit "
            "git baseline of the image's current working tree before running "
            "the harness. The commit contains no upstream history."
        ),
    )
    return parser


def main() -> None:
    parser = build_harbor_harness_parser()
    args = parser.parse_args()
    configure_harness_workflow_in_memory(
        parser, args, prompt_dir=(Path(__file__).parent / "prompts").resolve()
    )
    if (
        args.use_legacy_tools
        or args.smart_fake_user
        or args.bind_dev_sdk
        or args.terminal_type != "auto"
        or args.agent_plugin_image_musl
    ):
        parser.error(
            "--use-legacy-tools, --smart-fake-user, --bind-dev-sdk, "
            "--terminal-type and --agent-plugin-image-musl are OpenHands-agent "
            "options and only apply to harbor-infer / harbor-infer-miniswe"
        )
    from benchmarks.harbor.run_infer import _preflight_docker, _validate_cli

    _validate_cli(args)
    validate_harness_args(parser, args)
    _preflight_docker()

    llm, harness_config = build_harness_config(args)
    logger.info("Using LLM config: %s", llm.model_dump_json(indent=2))
    distribution = ensure_distribution(harness_config)
    logger.info(
        "Harness distribution: %s@%s (%s) at %s",
        harness_config.name,
        harness_config.version,
        distribution.platform,
        distribution.binary_path,
    )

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
        details={"harness": harness_config.for_metadata()},
        prompt_path=None,
        eval_limit=args.n_limit,
        env_setup_commands=get_mirror_env_commands()
        + ["export PIP_CACHE_DIR=~/.cache/pip"],
        max_attempts=args.max_attempts,
        critic=critic,
        selected_instances_file=args.select,
        max_retries=args.max_retries,
        workspace_type="docker",
        conversation_timeout=args.conversation_timeout,
        condenser="none",
    )
    evaluator = HarborHarnessEvaluation(
        metadata=metadata,
        num_workers=args.num_workers,
        tasks_path=str(tasks_path),
        docker_image_prefix=args.docker_image_prefix,
        agent_plugin_image=args.agent_plugin_image,
        verifier_enabled=not args.skip_verifier,
        allow_shared_verifier_network_mismatch=(
            args.allow_shared_verifier_network_mismatch
        ),
        primary_reward_key=args.primary_reward_key,
        workspace_memory_limit=args.workspace_memory_limit,
        agent_timeout_override=args.agent_timeout,
        verifier_timeout_override=args.verifier_timeout,
        detach_docker_logs=not args.no_detach_docker_logs,
        harness_config=harness_config,
        harness_synthetic_git_baseline=args.harness_synthetic_git_baseline,
    )
    evaluator.run(on_result=get_default_on_result_writer(evaluator.output_path))
    logger.info("Harbor harness evaluation completed!")


if __name__ == "__main__":
    main()
