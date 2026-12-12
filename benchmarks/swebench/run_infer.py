import json
import os
import shlex
import uuid
from pathlib import Path
from typing import List

from jinja2 import Environment, FileSystemLoader
from omegaconf import OmegaConf
from pydantic import Field

from benchmarks.swebench.build_images import (
    extract_custom_tag,
    get_official_docker_image,
    should_wrap_instance_id,
    wrap_image,
)

# Import judge to trigger registration
from benchmarks.swebench.judge import SWEBenchJudge
from benchmarks.utils.args_parser import get_parser
from benchmarks.utils.build_utils import build_image
from benchmarks.utils.condenser import get_condenser
from benchmarks.utils.constants import EVAL_AGENT_SERVER_IMAGE
from benchmarks.utils.conversation import build_event_persistence_callback
from benchmarks.utils.critics import create_critic
from benchmarks.utils.dataset import get_dataset
from benchmarks.utils.docker_workspace import BenchDockerWorkspace
from benchmarks.utils.evaluation import Evaluation
from benchmarks.utils.evaluation_utils import (
    construct_eval_output_dir,
    get_default_on_result_writer,
)
from benchmarks.utils.execution_judge import (
    ExecutionBasedJudge,
    add_judge_args,
    create_judge,
)
from benchmarks.utils.fake_user_response import (
    run_conversation_with_fake_user_response,
    run_conversation_with_smart_fake_user_response,
)
from benchmarks.utils.httpbin_fix import make_httpbin_setup_commands
from benchmarks.utils.image_utils import image_exists
from benchmarks.utils.mirror_config import get_mirror_env_commands
from benchmarks.utils.models import (
    EvalInstance,
    EvalMetadata,
    EvalOutput,
)
from benchmarks.utils.trajectory import (
    build_messages,
    build_trajectories,
    pruning_metadata,
    resolve_pruning_config,
)
from benchmarks.utils.version import SDK_SHORT_SHA
from openhands.sdk import LLM, Agent, Conversation, get_logger
from openhands.sdk.event.llm_convertible.system import SystemPromptEvent
from openhands.sdk.tool.tool import ToolDefinition
from openhands.sdk.workspace import RemoteWorkspace
from openhands.tools.preset.default import get_default_tools
from openhands.tools.preset.legacy import get_legacy_tools
from openhands.workspace import APIRemoteWorkspace, FlexWorkspace


logger = get_logger(__name__)


def prepare_httpbin_if_needed(
    workspace: RemoteWorkspace, instance: EvalInstance
) -> None:
    """Stand up the local httpbin redirect for ``psf/requests`` instances.

    The public httpbin.org is flaky, so the agent's own iterate-and-verify loop
    needs the in-container local server. Non-fatal by design: a failed command
    degrades to external httpbin instead of losing the instance. Shared by the
    OpenHands and blackbox-harness SWE-bench entry points so the addon is not
    lost when a harness provides its own workspace preparation.
    """
    if instance.data.get("repo") != "psf/requests":
        return
    for cmd in make_httpbin_setup_commands():
        res = workspace.execute_command(cmd)
        if res.exit_code != 0:
            logger.warning(
                "httpbin setup command failed (continuing): %r: %s",
                cmd,
                res.stderr,
            )
        else:
            logger.debug("Ran httpbin setup command '%s': %s", cmd, res.stdout)


def get_instruction(
    instance: dict,
    metadata: EvalMetadata,
    workspace_path: str,
) -> str:
    """Generate instruction for the agent."""
    workspace_dir_name = instance["repo"].split("/")[-1]
    assert metadata.details is not None

    # Set up Jinja2 environment
    assert metadata.prompt_path is not None
    prompts_dir = os.path.dirname(metadata.prompt_path)
    template_name = os.path.basename(metadata.prompt_path)
    env = Environment(loader=FileSystemLoader(prompts_dir))
    template = env.get_template(template_name)

    # Prepare context for rendering
    context = {
        "instance": instance,
        "workspace_dir_name": workspace_dir_name,
        "actual_workspace_path": workspace_path,
        "metadata": metadata,
    }
    context["test_instructions"] = ""

    # Render the instruction
    instruction = template.render(context)
    return instruction


def build_testbed_link_command(repo_path: str) -> str:
    """Return a fault-tolerant command replacing ``/testbed`` with a symlink.

    Image variants differ: some run as root without ``sudo`` installed, others
    run as a non-root user with passwordless ``sudo``. Prefer the current
    identity when it can write ``/``, fall back to non-interactive sudo, and
    fail with a clear error instead of hanging on a password prompt or masking
    a missing-command failure.
    """
    quoted_repo = shlex.quote(repo_path)
    return f"""set -e
if [ "$(id -u)" -eq 0 ] || [ -w / ]; then
    rm -rf /testbed
    ln -s {quoted_repo} /testbed
elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    sudo -n rm -rf /testbed
    sudo -n ln -s {quoted_repo} /testbed
else
    echo "ERROR: cannot replace /testbed: need root, writable /, or passwordless sudo" >&2
    exit 1
fi
test -d /testbed/"""


class SWEBenchEvaluation(Evaluation):
    """
    Process-based SWE-bench evaluation implemented as a child of the
    abstract Evaluation orchestrator.

    Implements:
      - prepare_instances()
      - prepare_workspace(instance)
      - evaluate_instance(instance, workspace)
    """

    use_legacy_tools: int = Field(
        default=False, description="Use legacy CodeActAgent tools"
    )
    bind_dev_sdk: int = Field(
        default=False, description="Bind SDK paths for dev features"
    )
    smart_fake_user: int = Field(
        default=False,
        description="Use the LLM-classified smart fake user response",
    )
    judge: ExecutionBasedJudge | None = Field(
        default=None, description="Optional execution-based judge"
    )

    def prepare_instances(self) -> List[EvalInstance]:
        logger.info("Setting up SWE-bench evaluation data")

        df = get_dataset(
            dataset_name=self.metadata.dataset,
            split=self.metadata.dataset_split,
            eval_limit=self.metadata.eval_limit,
            selected_instances_file=self.metadata.selected_instances_file,
        )

        instances: List[EvalInstance] = []
        for _, row in df.iterrows():
            inst_id = str(row["instance_id"])
            instances.append(EvalInstance(id=inst_id, data=row.to_dict()))

        logger.info("Total instances to process: %d", len(instances))
        return instances

    # ---- Hook: prepare a workspace per instance ----------------------------------
    def prepare_workspace(
        self,
        instance: EvalInstance,
        resource_factor: int = 1,
        forward_env: list[str] | None = None,
    ) -> RemoteWorkspace:
        """
        Use DockerWorkspace by default.

        Args:
            instance: The evaluation instance to prepare workspace for.
            resource_factor: Resource factor for runtime allocation (default: 1).
                           Higher values allocate more CPU/memory resources.
                           Used by APIRemoteWorkspace for remote runtime allocation.
        """
        if "image_name" in instance.data:
            official_docker_image = instance.data["image_name"]
        else:
            official_docker_image = get_official_docker_image(instance.id)
        build_target = "source-minimal"
        custom_tag = extract_custom_tag(get_official_docker_image(instance.id))
        # For non-binary targets, append target suffix
        suffix = f"-{build_target}" if build_target != "binary" else ""
        base_agent_image = (
            f"{EVAL_AGENT_SERVER_IMAGE}:{SDK_SHORT_SHA}-{custom_tag}{suffix}"
        )
        wrap_needed = should_wrap_instance_id(instance.id)
        agent_server_image = base_agent_image

        if self.metadata.workspace_type == "docker":
            SKIP_BUILD = os.getenv("SKIP_BUILD", "1").lower() in ("1", "true", "yes")
            logger.info(f"SKIP_BUILD={SKIP_BUILD}")
            if not SKIP_BUILD:
                logger.info(
                    f"Building workspace from {official_docker_image} "
                    f"for instance {instance.id}. "
                    "This may take a while...\n"
                    "You can run benchmarks/swebench/build_images.py and set "
                    "SWE_BENCH_SKIP_BUILD=1 to skip building and use pre-built "
                    "agent-server image."
                )
                output = build_image(
                    base_image=official_docker_image,
                    target_image=EVAL_AGENT_SERVER_IMAGE,
                    custom_tag=custom_tag,
                    target=build_target,
                    push=False,
                )
                logger.info(f"Image build output: {output}")
                assert output.error is None, f"Image build failed: {output.error}"
                if base_agent_image not in output.tags:
                    raise RuntimeError(
                        f"Built image tags {output.tags} do not include expected tag "
                        f"{base_agent_image}"
                    )
                if wrap_needed:
                    wrapped_result = wrap_image(base_agent_image, push=False)
                    if wrapped_result.error:
                        raise RuntimeError(
                            "Wrapped image build failed: "
                            f"{wrapped_result.error}; log={wrapped_result.log_path}"
                        )

            bind_volumes = []
            if self.bind_dev_sdk:
                sdk_base = (
                    Path(__file__).parent.parent.parent / "vendor/software-agent-sdk"
                )
                for module in ["tools", "sdk", "agent-server", "workspace"]:
                    bind_volumes.append(
                        f"{sdk_base}/openhands-{module}/openhands/{module.replace('-', '_')}:"
                        f"/agent-server/.venv/lib/python3.12/site-packages/openhands/{module.replace('-', '_')}"
                        ":ro"
                    )
            workspace = BenchDockerWorkspace(
                server_image=agent_server_image,
                working_dir="/workspace",
                forward_env=forward_env or [],
                bind_volumes=bind_volumes,
            )
        elif self.metadata.workspace_type == "flex":
            agent_plugin_image = os.getenv(
                "AGENT_PLUGIN_IMAGE", "openhands/agent-plugin"
            )
            bind_volumes = []
            if self.bind_dev_sdk:
                sdk_base = (
                    Path(__file__).parent.parent.parent / "vendor/software-agent-sdk"
                )
                for module in ["tools", "sdk", "agent-server", "workspace"]:
                    bind_volumes.append(
                        f"{sdk_base}/openhands-{module}/openhands/{module.replace('-', '_')}:"
                        f"/agent-server/.venv/lib/python3.12/site-packages/openhands/{module.replace('-', '_')}"
                        ":ro"
                    )
            workspace = FlexWorkspace(
                base_image=official_docker_image,
                agent_plugin_image=agent_plugin_image,
                working_dir="/workspace",
                forward_env=forward_env or [],
                bind_volumes=bind_volumes,
            )
        elif self.metadata.workspace_type == "remote":
            runtime_api_key = os.getenv("RUNTIME_API_KEY")
            sdk_short_sha = os.getenv("SDK_SHORT_SHA", SDK_SHORT_SHA)
            if not runtime_api_key:
                raise ValueError(
                    "RUNTIME_API_KEY environment variable is not set for remote workspace"
                )

            agent_server_image = (
                f"{EVAL_AGENT_SERVER_IMAGE}:{sdk_short_sha}-{custom_tag}{suffix}"
            )
            if not image_exists(agent_server_image):
                raise RuntimeError(
                    f"Agent server image {agent_server_image} does not exist in container registry, "
                    "make sure to build, push it, and make it public accessible before using remote workspace."
                )
            logger.info(
                f"Using remote workspace with image {agent_server_image} "
                f"(sdk sha: {sdk_short_sha}, resource_factor: {resource_factor})"
            )
            startup_timeout = float(os.getenv("REMOTE_RUNTIME_STARTUP_TIMEOUT", "600"))
            workspace = APIRemoteWorkspace(
                runtime_api_url=os.getenv(
                    "RUNTIME_API_URL", "https://runtime.eval.all-hands.dev"
                ),
                runtime_api_key=runtime_api_key,
                server_image=agent_server_image,
                target_type="source" if "source" in build_target else "binary",
                forward_env=forward_env or [],
                resource_factor=resource_factor,
                init_timeout=startup_timeout,
            )
        else:
            raise ValueError(
                f"Unsupported workspace_type: {self.metadata.workspace_type}"
            )

        try:
            for cmd in self.metadata.env_setup_commands or []:
                res = workspace.execute_command(cmd)
                if res.exit_code != 0:
                    raise RuntimeError(
                        f"Failed to run env setup command '{cmd}': {res.stderr}"
                    )
                logger.debug(f"Ran env setup command '{cmd}': {res.stdout}")

            prepare_httpbin_if_needed(workspace, instance)

        except Exception:
            # Release the freshly created workspace: Evaluation only sees
            # workspaces returned from this method, so a raised setup failure
            # would otherwise leak the container/remote runtime.
            workspace.__exit__(None, None, None)
            raise
        return workspace

    # ---- Hook: prepare the task checkout ----------------------------------------
    def prepare_repo(
        self,
        workspace: RemoteWorkspace,
        instance: EvalInstance,
        *,
        checkout_commit: str | None = None,
    ) -> str:
        """Copy ``/testbed`` into the workspace repo dir, link it back, and reset.

        Returns the repository path the agent works in. Kept separate from
        ``evaluate_instance`` so the mini-swe-agent sibling entry point reuses the
        identical checkout preparation while the OpenHands path keeps its own
        conversation/history wiring.

        Args:
            checkout_commit: When given, reset the checkout to this baseline.
                SWE-bench's official instance images are built with
                ``git reset --hard {base_commit}``, but agent-server images built
                on other image sources can sit at an environment-setup commit
                instead. Resetting guarantees the agent edits (and submits its
                ``git diff``) relative to the same baseline the judge applies the
                patch to. Defaults to None (keep image HEAD), preserving the
                legacy OpenHands runner's behavior.
        """
        repo_path = f"/workspace/{instance.data['repo'].split('/')[-1]}/"
        instance.data["repo_path"] = repo_path
        logger.info("repo_path: %s", repo_path)

        cp_testebed_repo = workspace.execute_command(
            (f"mkdir -p {repo_path} ; cp -r /testbed/. {repo_path}"),
            timeout=60,
        )
        assert cp_testebed_repo.exit_code == 0, (
            f"cp_testebed_repo failed: {cp_testebed_repo.stderr}"
        )

        logger.info("linking workspace to testbed: %s", repo_path)
        cp_testebed_repo = workspace.execute_command(
            build_testbed_link_command(repo_path),
            timeout=60,
        )
        assert cp_testebed_repo.exit_code == 0, (
            f"ln_testebed_repo failed: {cp_testebed_repo.stderr}"
        )

        # git reset (optionally to the dataset baseline)
        reset_target = f" {shlex.quote(checkout_commit)}" if checkout_commit else ""
        git_reset = workspace.execute_command(
            f"cd {repo_path} ; git reset --hard{reset_target}"
        )
        assert git_reset.exit_code == 0, (
            f"git reset --hard{reset_target} failed: {git_reset.stderr}"
        )
        return repo_path

    # ---- Hook: build the agent ---------------------------------------------------
    def build_agent(self) -> Agent:
        """Build the agent whose tool set the benchmark exposes to the model.

        Kept separate from ``evaluate_instance`` so variants that only change the
        tools available to the model (e.g. the no-think/no-task-tracker entry
        point) reuse the rest of the SWE-bench pipeline unchanged.
        """
        if self.use_legacy_tools:
            tools = get_legacy_tools(
                # Disable browser tools in CLI mode
                enable_browser=False,
            )
        else:
            tools = get_default_tools(
                # Disable browser tools in CLI mode
                enable_browser=False,
            )
        return Agent(
            llm=self.metadata.llm,
            tools=tools,
            system_prompt_kwargs={"cli_mode": True},
            condenser=get_condenser(
                self.metadata.condenser,
                self.metadata.llm,
                self.metadata.condenser_config,
            ),
            # TODO: enable the security analyzer and make it configurable via
            # EvalMetadata.
            # security_analyzer=LLMSecurityAnalyzer(),
        )

    # ---- Hook: evaluate one instance ---------------------------------------------
    def evaluate_instance(
        self, instance: EvalInstance, workspace: RemoteWorkspace
    ) -> EvalOutput:
        """
        Create conversation, run agent, collect history and git patch.
        Do not write files here; just return EvalOutput.
        """
        agent = self.build_agent()
        tools = agent.tools

        assert isinstance(workspace, RemoteWorkspace)

        persist_callback = build_event_persistence_callback(
            run_id=self.metadata.eval_output_dir,
            instance_id=instance.id,
            attempt=self.current_attempt,
        )

        conversation = Conversation(
            agent=agent,
            workspace=workspace,
            callbacks=[persist_callback],
            max_iteration_per_run=self.metadata.max_iterations,
        )

        # Conversation construction stays before the checkout on purpose: remote
        # conversations need a moment to attach their event subscription before
        # the first user message is sent (see CLAUDE.local.md).
        repo_path = self.prepare_repo(workspace, instance)

        instruction = get_instruction(
            instance=instance.data,
            metadata=self.metadata,
            workspace_path=workspace.working_dir,
        )
        conversation.send_message(instruction)
        # Run conversation with fake user responses to handle agent messages
        if self.smart_fake_user:
            run_conversation_with_smart_fake_user_response(
                conversation, timeout=self.metadata.conversation_timeout
            )
        else:
            run_conversation_with_fake_user_response(
                conversation, timeout=self.metadata.conversation_timeout
            )

        # git add
        workspace.execute_command(f"cd {repo_path} ; git add -A")

        # git commit
        workspace.execute_command(
            f"cd {repo_path} && "
            "git config --global user.email 'evaluation@openhands.dev' && "
            "git config --global user.name 'OpenHands Evaluation' && "
            "git commit -m 'patch'"
        )

        # Get git patch
        base_commit = instance.data["base_commit"]
        git_patch_result = workspace.execute_command(
            (f"cd {repo_path} ; git --no-pager diff --no-color {base_commit} HEAD")
        )
        assert git_patch_result.exit_code == 0, (
            f"git diff failed: {git_patch_result.stderr}"
        )
        git_patch = git_patch_result.stdout

        # Run execution-based judge if configured
        evaluation_result = None
        if self.judge is not None:
            try:
                evaluation_result = self.judge.judge(
                    instance_id=instance.id,
                    git_patch=git_patch,
                    instance_data=instance.data,
                )
                logger.info("Judge result for %s: %s", instance.id, evaluation_result)
            except Exception as e:
                logger.error("Judge failed for %s: %s", instance.id, e)
                evaluation_result = None

        # Dump conversation history. `messages` is the full event-dump transcript
        # (as before) with two export-only annotations when the features are on:
        # pruned tool messages keep `original_content`, and every Condensation
        # appears as a role="context" marker where it was triggered. The pruning
        # policy is read from the event log (recorded by the agent), not from
        # this process's env.
        pruning_config = resolve_pruning_config(conversation.state.events)
        messages = build_messages(conversation.state.events, pruning_config)
        tools_list = []

        for event in conversation.state.events:
            if isinstance(event, SystemPromptEvent):
                for tool in event.tools:
                    if isinstance(tool, ToolDefinition):
                        tools_list.append(tool.to_openai_tool())

        if not tools_list and tools:
            # Fallback to initial tools if not found in events
            for tool in tools:
                if isinstance(tool, ToolDefinition):
                    tools_list.append(tool.to_openai_tool())

        dump_data = {
            "instance_id": instance.id,
            "messages": messages,
            "model": self.metadata.llm.model,
            "tools": tools_list,
            "temperature": self.metadata.llm.temperature,
            "top_p": self.metadata.llm.top_p,
            "test_result": {"git_patch": git_patch},
        }
        if self.judge is not None:
            dump_data["evaluation"] = evaluation_result

        # Model-view trajectories: the message lists the model actually saw,
        # split at condensation boundaries and including each compaction's
        # summarizer request/response.
        dump_data["trajectories"] = build_trajectories(
            conversation.state.events, pruning_config
        )
        pruning = pruning_metadata(pruning_config)
        if pruning is not None:
            dump_data["pruning"] = pruning

        history_file = os.path.join(
            self.metadata.eval_output_dir, f"{instance.id}.history.json"
        )
        with open(history_file, "w") as f:
            json.dump(dump_data, f, indent=2)
        logger.info(f"Dumped conversation history to {history_file}")

        # EvalOutput is your model; keep fields consistent with prior JSONL
        out = EvalOutput(
            instance_id=instance.id,
            attempt=self.current_attempt,
            test_result={
                "git_patch": git_patch,
            },
            instruction=instruction,
            error=None,
            history=list(conversation.state.events),
            metrics=conversation.conversation_stats.get_combined_metrics(),
        )
        return out


def main(
    evaluator_cls: type[SWEBenchEvaluation] = SWEBenchEvaluation,
) -> None:
    """Parse CLI args and run the SWE-bench evaluation.

    Args:
        evaluator_cls: Evaluation class to instantiate. Variants that only change
            the agent (e.g. the restricted-tool entry point) subclass
            ``SWEBenchEvaluation`` and pass it here so the CLI stays identical.
    """
    prompt_dir = (Path(__file__).parent / "prompts").resolve()
    # choices = [str(p.relative_to(Path.cwd())) for p in prompt_dir.glob("*.j2")]
    choices = [str(p.resolve()) for p in prompt_dir.glob("*.j2")]
    default_prompt_path = prompt_dir / "default.j2"
    assert default_prompt_path.exists(), (
        f"Default prompt {default_prompt_path} not found"
    )

    parser = get_parser()
    parser.add_argument(
        "--prompt-path",
        type=str,
        default=str(default_prompt_path),
        # choices=choices,
        help=f"Path to prompt template file, {choices}",
    )
    parser.add_argument(
        "--use-legacy-tools",
        action="store_true",
        help="Use legacy tools",
    )
    parser.add_argument(
        "--bind-dev-sdk",
        action="store_true",
        help="Bind SDK paths for dev features",
    )
    parser.add_argument(
        "--smart-fake-user",
        action="store_true",
        help=(
            "Use the LLM-classified smart fake user response: when the agent's "
            "last message says the work is done, ask it to call the finish tool"
        ),
    )
    add_judge_args(parser, default_judge="swebench")
    args = parser.parse_args()

    # Validate max_attempts
    if args.max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {args.max_attempts}")

    llm_config_path = args.llm_config_path
    if not os.path.isfile(llm_config_path):
        raise ValueError(f"LLM config file {llm_config_path} does not exist")
    # llm_config = json.dumps(
    #     OmegaConf.to_container(OmegaConf.load(llm_config_path), resolve=True)
    # )
    llm_config = OmegaConf.to_container(OmegaConf.load(llm_config_path), resolve=True)
    assert isinstance(llm_config, dict), (
        f"LLM config {llm_config_path} must resolve to a JSON object"
    )
    # Extra header for sglang rounting - testing
    litellm_params = llm_config.get("litellm_params", {})
    extra_headers = litellm_params.get("extra_headers", {})
    extra_headers["X-SMG-Routing-Key"] = str(uuid.uuid4())
    litellm_params["extra_headers"] = extra_headers
    llm_config["litellm_params"] = litellm_params
    llm = LLM.model_validate(llm_config)
    # llm = LLM.model_validate_json(llm_config)
    logger.info("Using LLM config: %s", llm.model_dump_json(indent=2))

    dataset_description = (
        args.dataset.replace("/", "__") + "-" + args.split.replace("/", "__")
    )

    structured_output_dir = construct_eval_output_dir(
        base_dir=args.output_dir,
        dataset_name=dataset_description,
        model_name=llm.model,
        max_iterations=args.max_iterations,
        eval_note=args.note,
    )

    # Create critic instance from parsed arguments
    critic = create_critic(args)
    logger.info(f"Using critic: {type(critic).__name__}")

    judge = create_judge(args)
    if judge is not None:
        if isinstance(judge, SWEBenchJudge):
            judge.evaluation_log_dir = str(Path(structured_output_dir) / "judge_logs")
        logger.info(f"Using judge: {type(judge).__name__}")

    metadata = EvalMetadata(
        llm=llm,
        dataset=args.dataset,
        dataset_split=args.split,
        max_iterations=args.max_iterations,
        eval_output_dir=structured_output_dir,
        details={},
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
        condenser=args.condenser,
        condenser_config=args.condenser_config,
    )

    # Run orchestrator with a simple JSONL writer
    evaluator = evaluator_cls(
        metadata=metadata,
        num_workers=args.num_workers,
        use_legacy_tools=args.use_legacy_tools,
        bind_dev_sdk=args.bind_dev_sdk,
        smart_fake_user=args.smart_fake_user,
        judge=judge,
    )

    evaluator.run(on_result=get_default_on_result_writer(evaluator.output_path))

    logger.info("Evaluation completed!")


if __name__ == "__main__":
    main()
