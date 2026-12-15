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

import os
from pathlib import Path
from typing import Any, List, cast

from pydantic import Field, PrivateAttr

# Import judge to trigger registration.
from benchmarks.denovoswe.judge import DeNovoSWEJudge  # noqa: F401
from benchmarks.denovoswe.prepare import prepare_cleaned_workspace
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


class DeNovoSWEHarnessEvaluation(DeNovoSWEEvaluation):
    """DeNovoSWE evaluator whose per-instance loop is a blackbox harness."""

    harness_config: HarnessConfig = Field(default_factory=HarnessConfig)

    _prepared_managers: dict[str, tuple[RolloutManager, str]] = PrivateAttr(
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
        image_url = str(instance.data.get("image_url") or "")
        if not image_url:
            raise ValueError(
                f"Instance {instance.id} has no 'image_url' field in dataset"
            )
        image = resolve_image_url(image_url, self.docker_image_prefix)

        distribution = ensure_distribution(self.harness_config)
        bind_volumes = build_distribution_bind_volumes(
            self.harness_config, distribution
        )
        manager, manager_host = prepare_rollout_manager(
            instance_id=instance.id,
            attempt=self.current_attempt,
            output_dir=self.metadata.eval_output_dir,
            config=self.harness_config,
            llm=self.metadata.llm,
            routing_key=self.rollout_routing_key(),
        )
        try:
            policy = resolve_network_policy("docker")
            policy = policy_with_rollout_manager_endpoint(
                policy, manager_host, manager.port
            )
            workspace = DockerContainerWorkspace.start(
                image=image,
                working_dir="/",
                pull_missing=not self.harness_config.skip_image_pull,
                bind_volumes=bind_volumes,
                network_policy=policy,
                host_alias=manager_host,
            )
        except BaseException:
            manager.stop()
            raise
        self._prepared_managers[instance.id] = (manager, manager_host)
        self._prepared_policies[instance.id] = network_policy_provenance(
            policy,
            rollout_manager_host=manager_host,
            rollout_manager_port=manager.port,
        )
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
        prepared = self._prepared_managers.pop(instance.id, None)
        policy_provenance = self._prepared_policies.pop(instance.id, None)
        manager, manager_host = prepared if prepared is not None else (None, None)
        try:
            instruction = get_instruction(
                instance=instance.data,
                metadata=self.metadata,
                workspace_path=workspace.working_dir,
            )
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
                    extra_env=env_from_setup_commands(self.metadata.env_setup_commands),
                ),
                workspace=workspace,
                config=self.harness_config,
                llm=self.metadata.llm,
                judge=self.judge,
                manager=manager,
                proxy_host=manager_host,
            )
        finally:
            if manager is not None:
                manager.stop()
        return EvalOutput(
            instance_id=instance.id,
            attempt=self.current_attempt,
            test_result=(
                {"git_patch": result.git_patch, "network_policy": policy_provenance}
                if policy_provenance is not None
                else {"git_patch": result.git_patch}
            ),
            instruction=result.instruction,
            error=None,
            history=[],
            metrics=result.metrics,
        )


def main() -> None:
    prompt_dir = (Path(__file__).parent / "prompts").resolve()
    default_prompt_path = prompt_dir / "harness-default.j2"
    assert default_prompt_path.exists(), (
        f"Default harness prompt {default_prompt_path} not found"
    )
    choices = [str(path) for path in prompt_dir.glob("*.j2")]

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

    metadata = EvalMetadata(
        llm=llm,
        dataset=args.dataset,
        dataset_split=args.split,
        max_iterations=args.max_iterations,
        eval_output_dir=structured_output_dir,
        details={"harness": harness_config.for_metadata()},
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
    )
    evaluator.run(on_result=get_default_on_result_writer(evaluator.output_path))
    logger.info("Harness evaluation completed!")


if __name__ == "__main__":
    main()
