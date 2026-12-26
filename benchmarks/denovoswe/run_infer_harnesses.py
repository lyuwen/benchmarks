"""Blackbox-harness inference entry point for DeNovoSWE.

The harness (Claude Code / DeepSeek Harness) runs *inside* the instance's
official DeNovoSWE image.  Its model traffic is captured by a per-instance
``rollout-manager`` proxy, whose trajectory export is written next to the
evaluation outputs.

DeNovoSWE needs the same source-cleaning step before the harness starts as the
OpenHands path: the image still contains the original implementation, so
``prepare_workspace`` checks out ``parent_commit``, runs the vendored
``clean.sh``, injects the specification as README.md and records the post-clean
commit as the patch/diff base.  The harness then runs against that cleaned
workspace.  Image resolution, prompt rendering, cleaning and the judge are
shared with ``benchmarks/denovoswe/run_infer.py``.

Usage:
    uv run denovoswe-infer-harnesses .llm_config/model.json \\
      --harness claude-code --n-limit 1 --num-workers 1 --max-attempts 1 \\
      --judge denovoswe
"""

from __future__ import annotations

import argparse
import copy
import os
import shlex
from pathlib import Path
from typing import Any, List, cast

from pydantic import Field, PrivateAttr

# Import judge to trigger registration.
from benchmarks.denovoswe.judge import DeNovoSWEJudge  # noqa: F401
from benchmarks.denovoswe.prepare import prepare_cleaned_workspace
from benchmarks.denovoswe.review import (
    DEFAULT_REVIEW_FEEDBACK_PROMPT_PATH,
    DEFAULT_REVIEW_PROMPT_PATH,
    DEFAULT_REVIEW_VERDICT_FILE,
    REVIEW_STATUS_ERROR,
    REVIEW_STATUS_NEEDS_FIX,
    ReviewVerdict,
    extract_final_text,
    parse_review_verdict,
    render_review_feedback,
    safe_read_text,
)
from benchmarks.denovoswe.run_infer import (
    DeNovoSWEEvaluation,
    get_instruction,
    resolve_image_url,
)
from benchmarks.utils.args_parser import get_parser
from benchmarks.utils.critics import create_critic
from benchmarks.utils.evaluation import OnResult
from benchmarks.utils.evaluation_utils import (
    construct_eval_output_dir,
    get_default_on_result_writer,
)
from benchmarks.utils.execution_judge import (
    ExecutionBasedJudge,
    add_judge_args,
    create_judge,
)
from benchmarks.utils.harnesses import (
    HarnessConfig,
    HarnessRunRequest,
    HarnessRunResult,
    add_harness_args,
    configure_harness_workflow_in_memory,
    ensure_distribution,
    publish_canonical_histories,
    run_harness_instance,
    validate_harness_args,
)
from benchmarks.utils.harnesses.distribution import build_distribution_bind_volumes
from benchmarks.utils.harnesses.llm_config import build_harness_config
from benchmarks.utils.harnesses.runner import (
    RolloutManager,
    annotate_harness_metadata_scope,
    env_from_setup_commands,
    network_policy_provenance,
    policy_with_rollout_manager_endpoint,
    prepare_rollout_manager,
    write_finalized_history,
)
from benchmarks.utils.harnesses.workspace import (
    CommandResult,
    DockerContainerWorkspace,
)
from benchmarks.utils.mirror_config import get_mirror_env_commands
from benchmarks.utils.models import EvalInstance, EvalMetadata, EvalOutput
from benchmarks.utils.workspace_network import resolve_network_policy
from openhands.sdk import get_logger
from openhands.sdk.workspace import RemoteWorkspace


logger = get_logger(__name__)

DEFAULT_REVIEW_MAX_ROUNDS = 1
DEFAULT_REVIEW_MAX_ITERATIONS = 30
DEFAULT_REVIEW_TIMEOUT = 1800.0


class _ContainerPrepareIO:
    """Adapt a ``DockerContainerWorkspace`` to :class:`PrepareIO`."""

    def __init__(self, workspace: DockerContainerWorkspace) -> None:
        self._workspace = workspace

    def run(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float = 300.0,
    ) -> CommandResult:
        return self._workspace.execute_command(command, cwd=cwd, timeout=timeout)

    def write(self, content: bytes, remote_path: str) -> None:
        self._workspace.write_text(content.decode("utf-8"), remote_path)


def _git_command(
    workspace: DockerContainerWorkspace,
    repo_path: str,
    command: str,
    *,
    timeout: float = 300.0,
) -> CommandResult:
    return workspace.execute_command(
        f"cd {shlex.quote(repo_path)} && {command}", timeout=timeout
    )


def _git_head(workspace: DockerContainerWorkspace, repo_path: str) -> str:
    result = _git_command(workspace, repo_path, "git rev-parse HEAD", timeout=60)
    head = (result.stdout or "").strip()
    if not result.ok or not head:
        raise RuntimeError(
            f"Failed to read HEAD in {repo_path}: "
            f"{(result.stderr or result.stdout or '').strip()[:1000]}"
        )
    return head


def _git_reset_hard(
    workspace: DockerContainerWorkspace, repo_path: str, commit: str
) -> None:
    result = _git_command(
        workspace, repo_path, f"git reset --hard {shlex.quote(commit)}"
    )
    if not result.ok:
        raise RuntimeError(
            f"Failed to reset {repo_path} to {commit}: "
            f"{(result.stderr or result.stdout or '').strip()[:1000]}"
        )


def _git_diff(
    workspace: DockerContainerWorkspace,
    repo_path: str,
    base_commit: str,
    head_commit: str,
) -> str:
    result = _git_command(
        workspace,
        repo_path,
        "git --no-pager diff --no-color --binary "
        f"{shlex.quote(base_commit)} {shlex.quote(head_commit)}",
    )
    if not result.ok:
        raise RuntimeError(
            f"Failed to extract the final git patch: "
            f"{(result.stderr or result.stdout or '').strip()[:1000]}"
        )
    return result.stdout or ""


def _stage_record(
    *,
    label: str,
    kind: str,
    round_index: int,
    result: HarnessRunResult,
    output_dir: str,
) -> dict[str, Any]:
    """Compact provenance record for one workflow stage."""
    rollout_relative: str | None = None
    if result.rollout_export_path:
        try:
            rollout_relative = os.path.relpath(result.rollout_export_path, output_dir)
        except ValueError:  # pragma: no cover - different drives on Windows
            rollout_relative = result.rollout_export_path
    return {
        "label": label,
        "kind": kind,
        "round": round_index or None,
        "rollout_export": rollout_relative,
        "trajectory_ids": [
            str(trajectory.get("trajectory_id"))
            for trajectory in result.history.get("trajectories") or []
            if isinstance(trajectory, dict) and trajectory.get("trajectory_id")
        ],
        "root_trajectory_id": result.history.get("root_trajectory_id"),
        "run": result.history.get("run") or {},
        "warnings": list(result.warnings),
        "git_patch_bytes": len(result.git_patch),
    }


def _workflow_summary(workflow: dict[str, Any]) -> dict[str, Any]:
    """Compact workflow record stored in ``EvalOutput.test_result``."""
    rounds = workflow.get("rounds") or []
    latest = rounds[-1].get("verdict") if rounds else None
    return {
        "kind": workflow.get("kind"),
        "review": latest,
        "rounds": len(rounds),
        "fix_passes": sum(1 for item in rounds if item.get("fix_stage_label")),
        "final_implementation_label": workflow.get("final_implementation_label"),
        "final_patch_bytes": workflow.get("final_patch_bytes"),
    }


class DeNovoSWEHarnessEvaluation(DeNovoSWEEvaluation):
    """DeNovoSWE evaluator whose per-instance loop is a blackbox harness."""

    harness_config: HarnessConfig = Field(default_factory=HarnessConfig)
    review_enabled: bool = Field(
        default=False,
        description=(
            "Run an in-container review pass after implementation and, when the "
            "reviewer reports flaws, another implementation pass that fixes them."
        ),
    )
    review_prompt_path: str = Field(default=str(DEFAULT_REVIEW_PROMPT_PATH))
    review_verdict_file: str = Field(default=DEFAULT_REVIEW_VERDICT_FILE)
    review_max_rounds: int = Field(default=DEFAULT_REVIEW_MAX_ROUNDS, ge=1)
    review_max_iterations: int = Field(default=DEFAULT_REVIEW_MAX_ITERATIONS, ge=1)
    review_timeout: float | None = Field(default=DEFAULT_REVIEW_TIMEOUT)

    _prepared_managers: dict[str, dict[str, tuple[RolloutManager, str]]] = PrivateAttr(
        default_factory=dict
    )
    _prepared_policies: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)

    def _capture_conversation_archive(
        self, workspace: RemoteWorkspace, instance: EvalInstance
    ) -> None:
        # The OpenHands hook snapshots /workspace/conversations.  A harness run
        # writes its trajectory export itself, so there is nothing to archive.
        logger.debug("[child] harness run has no conversation archive to capture")

    def run(self, *, on_result: OnResult | None = None) -> List[EvalOutput]:
        # Persist the scope before evaluation starts: an interrupted or failed
        # run must not keep an unqualified baseline-only digest in metadata.
        annotate_harness_metadata_scope(self.metadata, self.metadata.eval_output_dir)
        outputs = super().run(on_result=on_result)
        publish_canonical_histories(self.metadata.eval_output_dir, self.output_path)
        return outputs

    # ---- Derived workflow: implementation -> review -> conditional fix ----------
    def _stage_labels(self) -> list[str]:
        """Manager labels for every stage the derived workflow may run."""
        if not self.review_enabled:
            return [""]
        labels = ["implement"]
        for round_index in range(1, self.review_max_rounds + 1):
            labels.extend((f"review{round_index}", f"fix{round_index}"))
        return labels

    def _review_harness_config(self) -> HarnessConfig:
        """Reviewer config: keep the harness but drop implementation memory."""
        if not self.harness_config.memory_file:
            return self.harness_config
        return self.harness_config.model_copy(update={"memory_file": None})

    def _run_stage(
        self,
        *,
        instance: EvalInstance,
        workspace: DockerContainerWorkspace,
        managers: dict[str, tuple[RolloutManager, str]],
        label: str,
        repo_path: str,
        base_commit: str,
        instruction: str,
        config: HarnessConfig,
        max_iterations: int,
        conversation_timeout: float | None,
        installed: Any,
        extra_env: dict[str, str],
    ) -> HarnessRunResult:
        manager, manager_host = managers.get(label, (None, None))
        return run_harness_instance(
            HarnessRunRequest(
                instance=instance,
                attempt=self.current_attempt,
                repo_path=repo_path,
                base_commit=base_commit,
                instruction=instruction,
                output_dir=self.metadata.eval_output_dir,
                max_iterations=max_iterations,
                conversation_timeout=conversation_timeout,
                extra_env=extra_env,
                label=label,
            ),
            workspace=workspace,
            config=config,
            llm=self.metadata.llm,
            judge=None,
            manager=manager,
            proxy_host=manager_host,
            write_files=False,
            installed=installed,
        )

    def _run_review_workflow(
        self,
        *,
        instance: EvalInstance,
        workspace: DockerContainerWorkspace,
        managers: dict[str, tuple[RolloutManager, str]],
        repo_path: str,
        base_commit: str,
        instruction: str,
        extra_env: dict[str, str],
    ) -> tuple[HarnessRunResult, str, dict[str, Any]]:
        """Run implementation, review, and any requested fix passes."""
        stages: list[dict[str, Any]] = []
        rounds: list[dict[str, Any]] = []
        stage_results: list[tuple[str, str, int, HarnessRunResult]] = []
        implemented = self._run_stage(
            instance=instance,
            workspace=workspace,
            managers=managers,
            label="implement",
            repo_path=repo_path,
            base_commit=base_commit,
            instruction=instruction,
            config=self.harness_config,
            max_iterations=self.metadata.max_iterations,
            conversation_timeout=(
                float(self.metadata.conversation_timeout)
                if self.metadata.conversation_timeout
                else None
            ),
            installed=None,
            extra_env=extra_env,
        )
        installed = implemented.installed
        implementation_commit = _git_head(workspace, repo_path)
        final_result = implemented
        final_label = "implement"
        stages.append(
            _stage_record(
                label="implement",
                kind="implementation",
                round_index=0,
                result=implemented,
                output_dir=self.metadata.eval_output_dir,
            )
        )
        stage_results.append(("implement", "implementation", 0, implemented))

        for round_index in range(1, self.review_max_rounds + 1):
            review_label = f"review{round_index}"
            review_instruction = get_instruction(
                instance=instance.data,
                metadata=self.metadata,
                workspace_path=workspace.working_dir,
                prompt_path=self.review_prompt_path,
                extra_context={
                    "review_verdict_file": self.review_verdict_file,
                    "review_round": round_index,
                },
            )
            workspace.execute_command(
                f"rm -f {shlex.quote(self.review_verdict_file)}", timeout=30
            )
            try:
                review_result = self._run_stage(
                    instance=instance,
                    workspace=workspace,
                    managers=managers,
                    label=review_label,
                    repo_path=repo_path,
                    base_commit=implementation_commit,
                    instruction=review_instruction,
                    config=self._review_harness_config(),
                    max_iterations=self.review_max_iterations,
                    conversation_timeout=self.review_timeout,
                    installed=installed,
                    extra_env=extra_env,
                )
            except Exception as exc:  # noqa: BLE001 - keep the implementation
                error = f"{type(exc).__name__}: {exc}"[:2000]
                logger.error(
                    "Review stage failed for %s: %s", instance.id, error, exc_info=True
                )
                verdict = ReviewVerdict(status=REVIEW_STATUS_ERROR, error=error)
                stages.append(
                    {
                        "label": review_label,
                        "kind": "review",
                        "round": round_index,
                        "error": error,
                        "warnings": [],
                    }
                )
                rounds.append(
                    {
                        "round": round_index,
                        "verdict": verdict.to_dict(),
                        "review_stage_label": review_label,
                        "fix_stage_label": None,
                    }
                )
                _git_reset_hard(workspace, repo_path, implementation_commit)
                break

            stages.append(
                _stage_record(
                    label=review_label,
                    kind="review",
                    round_index=round_index,
                    result=review_result,
                    output_dir=self.metadata.eval_output_dir,
                )
            )
            stage_results.append((review_label, "review", round_index, review_result))
            verdict = parse_review_verdict(
                safe_read_text(workspace, self.review_verdict_file),
                extract_final_text(review_result.history),
            )
            # The reviewer must never leave repository changes behind.
            _git_reset_hard(workspace, repo_path, implementation_commit)
            round_record: dict[str, Any] = {
                "round": round_index,
                "verdict": verdict.to_dict(),
                "review_stage_label": review_label,
                "fix_stage_label": None,
            }
            rounds.append(round_record)
            logger.info(
                "Review for %s round %d: status=%s issues=%d",
                instance.id,
                round_index,
                verdict.status,
                len(verdict.issues),
            )
            if verdict.status != REVIEW_STATUS_NEEDS_FIX:
                break

            fix_label = f"fix{round_index}"
            fix_instruction = instruction + render_review_feedback(
                DEFAULT_REVIEW_FEEDBACK_PROMPT_PATH,
                issues=verdict.issues,
                summary=verdict.summary,
                repo_path=repo_path,
            )
            try:
                fix_result = self._run_stage(
                    instance=instance,
                    workspace=workspace,
                    managers=managers,
                    label=fix_label,
                    repo_path=repo_path,
                    base_commit=implementation_commit,
                    instruction=fix_instruction,
                    config=self.harness_config,
                    max_iterations=self.metadata.max_iterations,
                    conversation_timeout=(
                        float(self.metadata.conversation_timeout)
                        if self.metadata.conversation_timeout
                        else None
                    ),
                    installed=installed,
                    extra_env=extra_env,
                )
            except Exception as exc:  # noqa: BLE001 - keep the prior implementation
                error = f"{type(exc).__name__}: {exc}"[:2000]
                logger.error(
                    "Fix stage failed for %s round %d: %s",
                    instance.id,
                    round_index,
                    error,
                    exc_info=True,
                )
                stages.append(
                    {
                        "label": fix_label,
                        "kind": "fix",
                        "round": round_index,
                        "error": error,
                        "warnings": [],
                    }
                )
                round_record["fix_error"] = error
                _git_reset_hard(workspace, repo_path, implementation_commit)
                break
            installed = fix_result.installed
            final_result = fix_result
            final_label = fix_label
            implementation_commit = _git_head(workspace, repo_path)
            stages.append(
                _stage_record(
                    label=fix_label,
                    kind="fix",
                    round_index=round_index,
                    result=fix_result,
                    output_dir=self.metadata.eval_output_dir,
                )
            )
            stage_results.append((fix_label, "fix", round_index, fix_result))
            round_record["fix_stage_label"] = fix_label

        final_patch = _git_diff(
            workspace, repo_path, base_commit, implementation_commit
        )
        combined_trajectories: list[dict[str, Any]] = []
        for label, kind, round_index, stage_result in stage_results:
            for trajectory in stage_result.history.get("trajectories") or []:
                if not isinstance(trajectory, dict):
                    continue
                combined = copy.deepcopy(trajectory)
                combined["workflow_stage_label"] = label
                combined["workflow_stage_kind"] = kind
                combined["workflow_stage_round"] = round_index or None
                combined_trajectories.append(combined)
        final_result.history["trajectories"] = combined_trajectories
        workflow_warnings: list[str] = []
        for stage in stages:
            for warning in stage.get("warnings") or []:
                workflow_warnings.append(f"[{stage.get('label')}] {warning}")
        workflow = {
            "kind": "implement-review-fix",
            "max_review_rounds": self.review_max_rounds,
            "review_prompt": Path(self.review_prompt_path).name,
            "review_verdict_file": self.review_verdict_file,
            "final_implementation_label": final_label,
            "final_commit": implementation_commit,
            "root_trajectory_id": final_result.history.get("root_trajectory_id"),
            "final_patch_bytes": len(final_patch),
            "stages": stages,
            "rounds": rounds,
            "warnings": workflow_warnings,
        }
        return final_result, final_patch, workflow

    def _judge_final_patch(self, instance: EvalInstance, git_patch: str) -> bool | None:
        if self.judge is None:
            return None
        try:
            result = self.judge.judge(
                instance_id=instance.id,
                git_patch=git_patch,
                instance_data=instance.data,
            )
        except Exception as exc:  # noqa: BLE001 - a judge crash must not lose the patch
            logger.error("Judge failed for %s: %s", instance.id, exc)
            return None
        logger.info("Judge result for %s: %s", instance.id, result)
        return result

    # ---- Hook: prepare a workspace per instance ----------------------------------
    def prepare_workspace(
        self,
        instance: EvalInstance,
        resource_factor: int = 1,
        forward_env: list[str] | None = None,
    ) -> RemoteWorkspace:
        if self.metadata.workspace_type != "docker":
            raise ValueError(
                "Harness inference supports --workspace docker only: the harness "
                "must execute inside the task container"
            )
        image_url = str(instance.data.get("image_url") or "").lower()
        if not image_url:
            raise ValueError(
                f"Instance {instance.id} has no 'image_url' field in dataset"
            )
        image = resolve_image_url(image_url, self.docker_image_prefix)

        distribution = ensure_distribution(self.harness_config)
        bind_volumes = build_distribution_bind_volumes(
            self.harness_config, distribution
        )
        managers: dict[str, tuple[RolloutManager, str]] = {}
        policy = resolve_network_policy("docker")
        try:
            for label in self._stage_labels():
                manager, manager_host = prepare_rollout_manager(
                    instance_id=instance.id,
                    attempt=self.current_attempt,
                    output_dir=self.metadata.eval_output_dir,
                    config=self.harness_config,
                    llm=self.metadata.llm,
                    routing_key=self.rollout_routing_key(),
                    label=label,
                )
                managers[label] = (manager, manager_host)
                policy = policy_with_rollout_manager_endpoint(
                    policy, manager_host, manager.port
                )
            workspace = DockerContainerWorkspace.start(
                image=image,
                working_dir="/",
                pull_missing=not self.harness_config.skip_image_pull,
                bind_volumes=bind_volumes,
                network_policy=policy,
                host_alias=next(iter(managers.values()))[1],
            )
        except BaseException:
            for manager, _ in managers.values():
                manager.stop()
            raise
        self._prepared_managers[instance.id] = managers
        initial_manager, initial_manager_host = next(iter(managers.values()))
        provenance = network_policy_provenance(
            policy,
            rollout_manager_host=initial_manager_host,
            rollout_manager_port=initial_manager.port,
        )
        if len(managers) > 1:
            provenance["rollout_managers"] = [
                {"label": label, "host": manager_host, "port": manager.port}
                for label, (manager, manager_host) in managers.items()
            ]
        self._prepared_policies[instance.id] = provenance
        try:
            for cmd in self.metadata.env_setup_commands or []:
                result = workspace.execute_command(cmd)
                if result.exit_code != 0:
                    logger.warning(
                        "Harness env setup command failed (continuing): %r: %s",
                        cmd,
                        result.stderr,
                    )
            # Clean the image's original source before the harness starts.
            prepare_cleaned_workspace(instance.data, _ContainerPrepareIO(workspace))
        except BaseException:
            workspace.cleanup()
            for manager, _ in managers.values():
                manager.stop()
            self._prepared_managers.pop(instance.id, None)
            self._prepared_policies.pop(instance.id, None)
            raise
        return cast(RemoteWorkspace, workspace)

    # ---- Hook: evaluate one instance ---------------------------------------------
    def evaluate_instance(
        self, instance: EvalInstance, workspace: RemoteWorkspace
    ) -> EvalOutput:
        assert isinstance(workspace, DockerContainerWorkspace)
        repo_path = str(instance.data["repo_path"])
        base_commit = str(instance.data["base_commit"])
        prepared = self._prepared_managers.pop(instance.id, None) or {}
        policy_provenance = self._prepared_policies.pop(instance.id, None)
        extra_env = env_from_setup_commands(self.metadata.env_setup_commands)
        test_result: dict[str, Any] = {}
        try:
            instruction = get_instruction(
                instance=instance.data,
                metadata=self.metadata,
                workspace_path=workspace.working_dir,
            )
            if self.review_enabled:
                result, final_patch, workflow = self._run_review_workflow(
                    instance=instance,
                    workspace=workspace,
                    managers=prepared,
                    repo_path=repo_path,
                    base_commit=base_commit,
                    instruction=instruction,
                    extra_env=extra_env,
                )
                evaluation_result = self._judge_final_patch(instance, final_patch)
                history = result.history
                history["workflow"] = workflow
                history["test_result"] = {"git_patch": final_patch}
                repository = dict(history.get("repository") or {})
                repository["stage_base_commit"] = repository.get("base_commit")
                repository["base_commit"] = base_commit
                repository["final_commit"] = workflow.get("final_commit")
                history["repository"] = repository
                history["warnings"] = list(workflow.get("warnings") or [])
                if evaluation_result is not None:
                    history["evaluation"] = evaluation_result
                evaluation_details = getattr(self.judge, "last_result", None)
                if evaluation_details is not None:
                    history["evaluation_details"] = evaluation_details
                write_finalized_history(
                    output_dir=self.metadata.eval_output_dir,
                    instance_id=instance.id,
                    attempt=self.current_attempt,
                    history=history,
                    config=self.harness_config,
                    warnings=history["warnings"],
                )
                test_result = {
                    "git_patch": final_patch,
                    "workflow": _workflow_summary(workflow),
                }
            else:
                manager, manager_host = prepared.get("", (None, None))
                result = run_harness_instance(
                    HarnessRunRequest(
                        instance=instance,
                        attempt=self.current_attempt,
                        repo_path=repo_path,
                        base_commit=base_commit,
                        instruction=instruction,
                        output_dir=self.metadata.eval_output_dir,
                        max_iterations=self.metadata.max_iterations,
                        conversation_timeout=(
                            float(self.metadata.conversation_timeout)
                            if self.metadata.conversation_timeout
                            else None
                        ),
                        extra_env=extra_env,
                    ),
                    workspace=workspace,
                    config=self.harness_config,
                    llm=self.metadata.llm,
                    judge=self.judge,
                    manager=manager,
                    proxy_host=manager_host,
                )
                test_result = {"git_patch": result.git_patch}
        finally:
            for manager, _ in prepared.values():
                manager.stop()
        if policy_provenance is not None:
            test_result["network_policy"] = policy_provenance
        return EvalOutput(
            instance_id=instance.id,
            attempt=self.current_attempt,
            test_result=test_result,
            instruction=result.instruction,
            error=None,
            history=[],
            metrics=result.metrics,
        )


def main(*, default_review: bool = False) -> None:
    prompt_dir = (Path(__file__).parent / "prompts").resolve()
    default_prompt_path = prompt_dir / "harness-default.j2"
    assert default_prompt_path.exists(), (
        f"Default harness prompt {default_prompt_path} not found"
    )
    choices = [
        str(path)
        for path in prompt_dir.glob("*.j2")
        if path.name not in {"review.j2", "review-feedback.j2"}
    ]

    parser = get_parser()
    parser.set_defaults(
        dataset="thirdparty/DeNovoSWE/denovoswe_public-sample100.jsonl",
        workspace="docker",
    )
    parser.add_argument(
        "--prompt-path",
        type=str,
        default=str(default_prompt_path),
        choices=choices,
        help="Path to the prompt template rendered for the harness",
    )
    parser.add_argument(
        "--review-pass",
        action=argparse.BooleanOptionalAction,
        default=default_review,
        help=(
            "Derived workflow: after implementation, run a review pass in the "
            "same container and, when it reports flaws, run another "
            "implementation pass that fixes them. Enabled by default in "
            "denovoswe-infer-harnesses-review."
        ),
    )
    parser.add_argument(
        "--review-prompt-path",
        type=str,
        default=str(DEFAULT_REVIEW_PROMPT_PATH),
        help="Jinja template for the in-container review pass",
    )
    parser.add_argument(
        "--review-verdict-file",
        type=str,
        default=DEFAULT_REVIEW_VERDICT_FILE,
        help="Absolute container path where the reviewer writes its JSON verdict",
    )
    parser.add_argument(
        "--review-max-rounds",
        type=int,
        default=DEFAULT_REVIEW_MAX_ROUNDS,
        help=(
            "Number of review->fix cycles (default: 1). Each cycle reviews the "
            "current implementation and, if flaws are reported, runs one fix pass."
        ),
    )
    parser.add_argument(
        "--review-max-iterations",
        type=int,
        default=DEFAULT_REVIEW_MAX_ITERATIONS,
        help="Agentic-turn budget for each review rollout",
    )
    parser.add_argument(
        "--review-timeout",
        type=float,
        default=DEFAULT_REVIEW_TIMEOUT,
        help="Wall-clock budget for each review rollout (default: 1800s)",
    )
    parser.add_argument(
        "--docker-image-prefix",
        type=str,
        default=None,
        help=(
            "Override image namespace/registry. Replaces everything before "
            "the last '/' in image_url. "
            "E.g., 'myregistry.com/myorg' turns 'aweaiteam/denovoswe:tag' "
            "into 'myregistry.com/myorg/denovoswe:tag'."
        ),
    )
    add_judge_args(parser, default_judge="denovoswe")
    parser.add_argument(
        "--judge-validate-run",
        action="store_true",
        help=(
            "With --judge: skip the agent patch and evaluate only the golden "
            "test patch against the image's original source (instance smoke test)."
        ),
    )
    add_harness_args(parser)
    args = parser.parse_args()
    configure_harness_workflow_in_memory(
        parser, args, prompt_dir=prompt_dir, default_prompt_path=default_prompt_path
    )
    validate_harness_args(parser, args)
    if args.review_pass:
        if args.review_max_rounds < 1:
            parser.error("--review-max-rounds must be at least 1")
        if args.review_max_iterations < 1:
            parser.error("--review-max-iterations must be at least 1")
        if args.review_timeout is not None and args.review_timeout <= 0:
            parser.error("--review-timeout must be positive")
        if not Path(args.review_prompt_path).is_file():
            parser.error(
                f"--review-prompt-path does not exist: {args.review_prompt_path}"
            )
        if not args.review_verdict_file.startswith("/"):
            parser.error("--review-verdict-file must be an absolute container path")

    llm, harness_config = build_harness_config(args)
    logger.info(
        "Forcing rollout request params: %s",
        harness_config.request_params or "none",
    )

    distribution = ensure_distribution(harness_config)
    logger.info(
        "Harness distribution: %s@%s (%s) at %s",
        harness_config.name,
        harness_config.version,
        distribution.platform,
        distribution.binary_path,
    )

    dataset_description = (
        args.dataset.replace("/", "__") + "-" + args.split.replace("/", "__")
    )
    base_output_dir = construct_eval_output_dir(
        base_dir=args.output_dir,
        dataset_name=dataset_description,
        model_name=llm.model,
        max_iterations=args.max_iterations,
        eval_note=args.note,
    )
    structured_output_dir = os.path.join(
        base_output_dir, harness_config.harness_output_subdir
    )

    critic = create_critic(args)
    logger.info("Using critic: %s", type(critic).__name__)
    judge = create_judge(args)
    if isinstance(judge, DeNovoSWEJudge):
        if args.judge_validate_run:
            judge.validate_run = True
            logger.info("Judge validate-run mode enabled (agent patch skipped)")
        logger.info("Using judge: %s", type(judge).__name__)

    workflow_details: dict[str, Any] = {"review": bool(args.review_pass)}
    if args.review_pass:
        workflow_details.update(
            {
                "review_prompt_path": args.review_prompt_path,
                "review_verdict_file": args.review_verdict_file,
                "review_max_rounds": args.review_max_rounds,
                "review_max_iterations": args.review_max_iterations,
                "review_timeout": args.review_timeout,
            }
        )

    metadata = EvalMetadata(
        llm=llm,
        dataset=args.dataset,
        dataset_split=args.split,
        max_iterations=args.max_iterations,
        eval_output_dir=structured_output_dir,
        details={
            "harness": harness_config.for_metadata(),
            "workflow": workflow_details,
        },
        prompt_path=args.prompt_path,
        eval_limit=args.n_limit,
        env_setup_commands=get_mirror_env_commands()
        + ["export PIP_CACHE_DIR=~/.cache/pip"],
        max_attempts=args.max_attempts,
        critic=critic,
        selected_instances_file=args.select,
        max_retries=args.max_retries,
        workspace_type=args.workspace,
        conversation_timeout=args.conversation_timeout,
        condenser="none",
    )

    evaluator = DeNovoSWEHarnessEvaluation(
        metadata=metadata,
        num_workers=args.num_workers,
        judge=cast(ExecutionBasedJudge | None, judge),
        harness_config=harness_config,
        docker_image_prefix=args.docker_image_prefix,
        review_enabled=args.review_pass,
        review_prompt_path=args.review_prompt_path,
        review_verdict_file=args.review_verdict_file,
        review_max_rounds=args.review_max_rounds,
        review_max_iterations=args.review_max_iterations,
        review_timeout=args.review_timeout,
    )
    evaluator.run(on_result=get_default_on_result_writer(evaluator.output_path))
    logger.info("Harness evaluation completed!")


if __name__ == "__main__":
    main()
