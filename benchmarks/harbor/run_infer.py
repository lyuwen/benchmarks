"""Harbor-format task inference through the customized OpenHands SDK harness.

The benchmark runner owns the trial lifecycle (workspace, agent, verifier,
artifacts, result records); Harbor supplies the task specification and verifier
contract.  This module is the ``harbor-infer`` entry point.

Example::

    uv run harbor-infer .llm_config/model.json \
        --tasks-path thirdparty/CalibForge/multi_solver \
        --num-workers 4 --n-limit 10 --max-attempts 1 --max-retries 0

Supports single-container, single-step tasks with shared or separate verifier
sandboxes, collect hooks, artifact handoff, and per-task egress policy
(``public`` / ``no-network``) enforced by the SDK Docker workspace network
boundary. Unsupported task features are rejected during loading/preflight (see
``benchmarks/harbor/task.py``) instead of being silently relaxed.
"""

from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from ipaddress import IPv4Network
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from omegaconf import OmegaConf
from pydantic import Field, PrivateAttr

from benchmarks.harbor.judge import (
    apply_pre_verifier_failure,
    collect_artifacts,
    run_collect_hooks,
    run_separate_verifier,
    run_shared_verifier,
)
from benchmarks.harbor.task import (
    HARBOR_REFERENCE_COMMIT,
    HARBOR_REFERENCE_VERSION,
    VERIFIER_MODE_SEPARATE,
    HarborTask,
    HarborTaskConfig,
    HarborTaskError,
    HarborTaskSet,
    check_resume_compatible,
    compute_run_settings_hash,
    load_tasks,
    normalize_network_mode,
    resolve_env_templates,
    resolve_phase_network_modes,
    resolve_verifier_mode,
    should_upload_environment_dir,
    validate_supported,
    write_task_manifest,
)
from benchmarks.harbor.verifier_sandbox import image_workdir
from benchmarks.harbor.workspace import (
    HarborDockerWorkspace,
    container_cpu_limit,
    ensure_local_image,
    read_local_digest,
    resolve_effective_workdir,
    resolve_image_reference,
)
from benchmarks.utils.args_parser import get_parser
from benchmarks.utils.condenser import get_condenser
from benchmarks.utils.conversation import build_event_persistence_callback
from benchmarks.utils.critics import create_critic
from benchmarks.utils.evaluation import Evaluation, OnResult
from benchmarks.utils.evaluation_utils import (
    construct_eval_output_dir,
    get_default_on_result_writer,
)
from benchmarks.utils.fake_user_response import (
    FakeUserResponseFn,
    run_conversation_with_fake_user_response,
    run_conversation_with_smart_fake_user_response,
    sync_remote_conversation_state,
)
from benchmarks.utils.mirror_config import get_mirror_env_commands
from benchmarks.utils.models import EvalInstance, EvalMetadata, EvalOutput
from benchmarks.utils.trajectory import (
    build_messages,
    build_trajectories,
    pruning_metadata,
    resolve_pruning_config,
)
from benchmarks.utils.workspace_network import resolve_network_policy
from openhands.sdk import LLM, Agent, BaseConversation, Conversation, get_logger
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.event.llm_convertible.system import SystemPromptEvent
from openhands.sdk.tool import Tool
from openhands.sdk.tool.tool import ToolDefinition
from openhands.sdk.workspace import RemoteWorkspace
from openhands.tools.preset.default import get_default_tools
from openhands.tools.preset.legacy import ExecuteBashTool, get_legacy_tools
from openhands.tools.terminal import TerminalTool
from openhands.workspace.docker.network_policy import (
    AllowedEndpoint,
    WorkspaceNetworkPolicy,
    parse_network_mode,
)
from openhands.workspace.docker.nftables_renderer import (
    policy_digest,
    render_rules,
)


logger = get_logger(__name__)

AGENT_STATUS_COMPLETED = "completed"
AGENT_STATUS_TIMEOUT = "timeout"
AGENT_STATUS_ERROR = "error"
AGENT_STATUS_MAX_ITERATIONS = "max_iterations"

# Shared by the OpenHands and mini paths: commit the current worktree so Harbor
# collect hooks can diff a WIP rollout instead of dropping it.
GIT_FINALIZE = (
    "git add -A && "
    "git -c user.name='openhands' -c user.email='openhands@all-hands.dev' "
    "commit --no-verify --allow-empty-message -m 'openhands rollout' "
    ">/dev/null 2>&1 || true"
)

_BASELINE_UNTRACKED_MANIFEST = "/tmp/harbor-baseline-untracked.bin"
_OPENHANDS_COMMIT_INSTRUCTION = (
    "\n\nFinish requirements:\n"
    "- Before finishing, commit your work in the repository (for example "
    "`git add -A && git -c user.name=openhands -c user.email=openhands@all-hands.dev "
    "commit --allow-empty-message -m 'openhands rollout'`).\n"
    "- When the task is complete, call the finish tool; do not end with a plain "
    "status message.\n"
    "- If you are close to the iteration or time budget, stop exploring, commit "
    "the best work in progress, and call the finish tool immediately."
)
_OPENHANDS_FINISH_ONLY_INSTRUCTION = (
    "\n\nFinish requirement: when the task is complete (or you are close to the "
    "iteration/time budget), commit any repository changes, stop exploring, and "
    "call the finish tool; do not end with a plain status message."
)
_BUDGET_WARNING_TEXT = (
    "You are nearing the hard iteration budget. Stop exploring now: commit all "
    "repository changes (git add -A && git commit with the openhands identity), "
    "ensure the current best work is saved, and call the finish tool in this "
    "turn. Do not reply with a plain status message."
)

DEFAULT_AGENT_PLUGIN_IMAGE = os.getenv("AGENT_PLUGIN_IMAGE", "openhands/agent-plugin")
DEFAULT_WORKSPACE_MEMORY_LIMIT = os.getenv("HARBOR_WORKSPACE_MEMORY_LIMIT", "14g")

_TRIAL_JSON = "trial.json"
_HISTORY_JSON = "history.json"
_AGENT_STOP_TIMEOUT_SEC = 60.0


@dataclass
class AgentPhase:
    """Normalized result of one agent phase (OpenHands, harness or mini)."""

    status: str
    error: str | None
    duration_sec: float
    messages: list[dict[str, Any]] = field(default_factory=list)
    trajectories: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    events: list[Any] = field(default_factory=list)
    metrics: Any = None
    timeout_sec: float | None = None
    history_extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Image resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedTaskImage:
    """The image a trial will run, plus its provenance."""

    reference: str
    digest: str | None
    built: bool


def task_base_commit(task: HarborTask) -> str | None:
    """Baseline commit declared by the task's ``[metadata]``, if any.

    Harbor does not require a repository baseline, but SWE-style harness and
    mini-swe-agent rollouts need one to reset the checkout and extract a patch.
    DeepSWE declares ``base_commit_hash``; ``base_commit`` is accepted as a
    generic alias for other task families.
    """
    metadata = task.config.metadata or {}
    for key in ("base_commit_hash", "base_commit"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def effective_terminal_type(
    requested: Literal["auto", "tmux", "subprocess"], *, musl_plugin: bool
) -> Literal["auto", "tmux", "subprocess"]:
    """Pick the terminal backend, avoiding tmux on the musl plugin by default.

    tmux binaries shipped in the musl plugin volume are dynamically linked
    against the plugin's musl toolchain; in older task images they can start
    only partially, which makes libtmux raise TmuxObjectDoesNotExist while the
    agent server creates the conversation. The PTY/subprocess backend has no
    such dependency, so "auto" means subprocess whenever the musl plugin is in
    use. An explicit --terminal-type tmux/subprocess is always honored.
    """
    if requested == "auto" and musl_plugin:
        return "subprocess"
    return requested


def agent_tools(
    *,
    use_legacy_tools: bool = False,
    terminal_type: Literal["auto", "tmux", "subprocess"] = "auto",
) -> list[Tool]:
    """Build the agent tool list, optionally forcing a terminal backend.

    ``get_default_tools`` registers ``TerminalTool`` with its auto-detect
    defaults (tmux when available, subprocess otherwise). Setting
    ``terminal_type`` overrides that through the tool's ``params``.
    """
    tools = list(
        get_legacy_tools(enable_browser=False)
        if use_legacy_tools
        else get_default_tools(enable_browser=False)
    )
    if terminal_type == "auto":
        return tools
    # Legacy exposes the same terminal backend as ExecuteBashTool (a
    # TerminalTool subclass); patch whichever terminal tool the preset used.
    terminal_names = {TerminalTool.name, ExecuteBashTool.name}
    return [
        tool.model_copy(
            update={"params": {**tool.params, "terminal_type": terminal_type}}
        )
        if tool.name in terminal_names
        else tool
        for tool in tools
    ]


def dev_sdk_bind_volumes() -> list[str]:
    """Bind the vendored SDK modules into the injected agent server (dev mode).

    Mirrors the SWE-bench ``--bind-dev-sdk`` behavior: the agent-server process
    then imports the local SDK instead of the one baked into the plugin image,
    which is required for client/server features newer than the image (e.g. the
    replay condenser) and for SDK development.
    """
    sdk_base = Path(__file__).resolve().parents[2] / "vendor/software-agent-sdk"
    volumes: list[str] = []
    for module in ("tools", "sdk", "agent-server", "workspace"):
        package = module.replace("-", "_")
        source = sdk_base / f"openhands-{module}" / "openhands" / package
        if not source.is_dir():
            raise HarborTaskError(
                f"--bind-dev-sdk requires {source} to exist; initialize the "
                "vendor/software-agent-sdk submodule first"
            )
        volumes.append(
            f"{source}:/agent-server/.venv/lib/python3.12/site-packages/"
            f"openhands/{package}:ro"
        )
    return volumes


def build_agent_instruction(
    task: HarborTask, *, include_instructions: bool = True
) -> str:
    """Add explicit finish/commit guidance to the task instruction (optional)."""
    if not include_instructions:
        return task.instruction
    suffix = (
        _OPENHANDS_COMMIT_INSTRUCTION
        if task_base_commit(task) is not None
        else _OPENHANDS_FINISH_ONLY_INSTRUCTION
    )
    return f"{task.instruction.rstrip()}{suffix}"


def record_baseline_untracked(workspace: Any, workdir: str) -> set[str]:
    """Record files already untracked in the image before the agent runs.

    Mirrors the SWE-rebench-V2 baseline filter: image build artifacts (e.g. a Go
    toolchain tarball) must never be added to the agent's patch, otherwise the
    diff carries a binary blob and the verifier's ``git apply``/grading breaks.
    Also writes a NUL-delimited manifest the finalize command unstages from.
    """
    try:
        untracked = workspace.execute_command(
            "git ls-files --others --exclude-standard -z", cwd=workdir
        )
    except Exception as exc:
        logger.warning("Could not record baseline untracked files: %s", exc)
        return set()
    if untracked.exit_code != 0:
        logger.warning(
            "Could not list baseline untracked files: %s",
            (untracked.stderr or untracked.stdout or "").strip()[:1000],
        )
        return set()
    files = {path for path in (untracked.stdout or "").split("\0") if path.strip()}
    if files:
        logger.info(
            "Excluding %d pre-existing untracked file(s) from the patch: %s",
            len(files),
            sorted(files)[:10],
        )
        write_manifest = workspace.execute_command(
            "git ls-files --others --exclude-standard -z > "
            f"{_BASELINE_UNTRACKED_MANIFEST}",
            cwd=workdir,
        )
        if write_manifest.exit_code != 0:
            logger.warning(
                "Could not write baseline untracked manifest: %s",
                (write_manifest.stderr or "").strip()[:1000],
            )
    return files


def finalize_git_worktree(
    workspace: Any,
    workdir: str,
    trial_dir: str | Path,
    baseline_untracked: set[str] | None = None,
) -> dict[str, Any]:
    """Commit remaining worktree changes and dump git status into the trial.

    Runs before Harbor's collect hooks so a WIP/max-iteration rollout still has
    a committed diff for the verifier. Never raises: a missing git repo or a
    dead workspace is recorded in the status file/result instead of losing the
    trial.
    """
    result: dict[str, Any] = {
        "status": "skipped",
        "reason": "no declared base commit",
        "status_path": None,
    }
    try:
        finalize_command = GIT_FINALIZE
        if baseline_untracked:
            # Stage everything, then unstage the pre-existing image artifacts so
            # the WIP commit contains only agent changes.
            finalize_command = (
                "git add -A && "
                f"if [ -s {_BASELINE_UNTRACKED_MANIFEST} ]; then "
                f"xargs -0 git reset --quiet -- < {_BASELINE_UNTRACKED_MANIFEST} "
                "|| true; fi && "
                "git -c user.name='openhands' "
                "-c user.email='openhands@all-hands.dev' "
                "commit --no-verify --allow-empty-message "
                "-m 'openhands rollout' >/dev/null 2>&1 || true"
            )
        finalized = workspace.execute_command(finalize_command, cwd=workdir)
        result["exit_code"] = finalized.exit_code
        result["stdout"] = (finalized.stdout or "").strip()[-2000:]
        result["stderr"] = (finalized.stderr or "").strip()[-2000:]
        result["status"] = "finalized" if finalized.exit_code == 0 else "failed"
        result["baseline_untracked"] = sorted(baseline_untracked or ())
        status = workspace.execute_command(
            "git status --porcelain=v2 --branch; "
            "echo '--- HEAD ---'; git log -1 --oneline; "
            "echo '--- diff stat ---'; git diff --stat HEAD~1 2>/dev/null || true",
            cwd=workdir,
        )
        result["status_exit_code"] = status.exit_code
        text = (
            "=== git finalize ===\n"
            f"exit={finalized.exit_code}\n"
            f"stdout:\n{finalized.stdout or ''}\n"
            f"stderr:\n{finalized.stderr or ''}\n"
            "=== git status ===\n"
            f"exit={status.exit_code}\n"
            f"stdout:\n{status.stdout or ''}\n"
            f"stderr:\n{status.stderr or ''}\n"
        )
    except Exception as exc:  # keep grading even if finalize fails
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        text = f"=== git finalize ERROR ===\n{result['error']}\n"

    try:
        path = Path(trial_dir) / "git-status.txt"
        path.write_text(text, encoding="utf-8")
        result["status_path"] = str(path)
    except Exception as exc:
        result["status_path_error"] = f"{type(exc).__name__}: {exc}"
    return result


def max_iterations_reached(events: list[Any]) -> bool:
    """Whether the OpenHands run ended on the MaxIterationsReached error."""
    for event in events:
        code = getattr(event, "code", None)
        if code == "MaxIterationsReached":
            return True
        detail = str(getattr(event, "detail", "") or "")
        if "maximum iterations" in detail.lower():
            return True
    return False


def _sanitize_built_image_name(task_id: str, fingerprint: str) -> str:
    sanitized = "".join(
        char if char.isalnum() or char in "._-" else "-" for char in task_id.lower()
    ).strip("-.")
    suffix = fingerprint[:12]
    return f"harbor-task/{sanitized[:100] or 'task'}:{suffix}"


def resolve_task_image(
    task: HarborTask,
    docker_image_prefix: str | None,
    *,
    trial_dir: str | Path,
) -> ResolvedTaskImage:
    """Resolve the prebuilt image or build the task's Dockerfile."""
    docker_image = task.config.environment.docker_image
    if docker_image:
        reference = resolve_image_reference(docker_image, docker_image_prefix)
        # Pull first: the effective working directory falls back to the image
        # WORKDIR, which must be readable before the container starts.
        ensure_local_image(
            reference, timeout_sec=float(task.config.environment.build_timeout_sec)
        )
        return ResolvedTaskImage(
            reference=reference,
            digest=read_local_digest(reference),
            built=False,
        )

    dockerfile = task.environment_dir / "Dockerfile"
    if not dockerfile.is_file():
        raise HarborTaskError(
            f"Task {task.id!r} has no docker_image and no environment/Dockerfile."
        )
    reference = _sanitize_built_image_name(task.id, task.fingerprint)
    build_timeout = max(60.0, float(task.config.environment.build_timeout_sec))
    logger.info("Building %s from %s", reference, dockerfile)
    try:
        completed = subprocess.run(
            [
                "docker",
                "build",
                "--platform",
                "linux/amd64",
                "-f",
                str(dockerfile),
                "-t",
                reference,
                str(task.environment_dir),
            ],
            capture_output=True,
            text=True,
            timeout=build_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        _write_build_log(trial_dir, f"docker build timed out after {build_timeout}s\n")
        raise RuntimeError(
            f"Building task image for {task.id!r} timed out after {build_timeout}s"
        ) from exc
    build_log = completed.stdout + completed.stderr
    _write_build_log(trial_dir, build_log)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Building task image for {task.id!r} failed "
            f"(exit {completed.returncode}): {completed.stderr.strip()[-4000:]}"
        )
    return ResolvedTaskImage(
        reference=reference,
        digest=read_local_digest(reference),
        built=True,
    )


def _write_build_log(trial_dir: str | Path, text: str) -> None:
    try:
        path = Path(trial_dir) / "image-build.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:  # pragma: no cover - diagnostics only
        logger.debug("Failed to write image build log", exc_info=True)


def _llm_egress_config(
    base_url: str | None,
) -> tuple[tuple[AllowedEndpoint, ...], dict[str, str]]:
    """Harness-managed egress allowlist for the model API endpoint.

    Harbor's ``no-network`` mode only permits the internal 10.0.0.0/8 baseline,
    where the reference deployment hosts its LLM proxy. When the configured
    model endpoint is *public* (e.g. an external provider), the agent server
    inside the task container still needs to reach it; otherwise no model call
    can succeed and the phase cannot be benchmarked at all. The harness
    therefore adds exactly the model endpoint (IPs + port) to a
    ``static-allowlist`` policy and pins the model hostname via ``--add-host``
    (sidecar modes drop Docker's embedded DNS). No general internet egress is
    allowed.

    Returns ``(infrastructure_endpoints, extra_hosts)``. An endpoint already
    inside the 10.0.0.0/8 baseline needs no rule exception, but its hostname is
    still pinned: the sidecar drops Docker's embedded resolver, and "covered by
    the baseline" is a routing fact, not a name-resolution one.
    """
    if not base_url:
        return (), {}
    parsed = urlparse(base_url)
    host = parsed.hostname
    if not host:
        return (), {}
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return (), {}
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:  # pragma: no cover - depends on DNS
        logger.warning(
            "Could not resolve LLM endpoint %r for egress allowlisting: %s",
            host,
            exc,
        )
        return (), {}
    addresses = sorted(
        {
            address
            for info in infos
            if isinstance(address := info[4][0], str) and ":" not in address
        }
    )
    if not addresses:
        return (), {}
    internal = IPv4Network("10.0.0.0/8")
    try:
        internal_only = all(
            IPv4Network(f"{address}/32").subnet_of(internal) for address in addresses
        )
    except ValueError:  # pragma: no cover - malformed address
        return (), {}
    extra_hosts = {} if host in addresses else {host: addresses[0]}
    if internal_only:
        # Routing is covered by the no-network baseline, but keep the host
        # mapping: the egress sidecar blocks Docker's embedded DNS.
        return (), extra_hosts
    endpoints = tuple(
        AllowedEndpoint(
            destination=IPv4Network(f"{address}/32"),
            protocol="tcp",
            ports=(port,),
            description="harness-llm-api",
        )
        for address in addresses
    )
    return endpoints, extra_hosts


def resolve_task_network_policy(
    task: HarborTask,
    llm_base_url: str | None = None,
    infrastructure_endpoints: tuple[AllowedEndpoint, ...] = (),
    *,
    include_provider_egress: bool = True,
) -> tuple[WorkspaceNetworkPolicy, str, str | None, dict[str, str], str]:
    """Resolve a task's agent-phase egress policy for the Docker backend.

    ``[agent].network_mode`` (falling back to the environment baseline) is
    translated into the SDK policy. ``OH_NETWORK_MODE`` on the host must agree
    when set, so a run cannot silently mix an environment-wide mode with the
    per-task requirement. A ``no-network`` task whose model endpoint is outside
    the internal baseline keeps mode ``no-network`` and records the exact
    provider IP/port as an infrastructure exception (see
    :func:`_llm_egress_config`), rather than widening the whole policy to
    ``static-allowlist``.

    Returns ``(policy, task_mode, digest, extra_hosts, effective_policy_mode)``.
    """
    agent_mode, _verifier_mode = resolve_phase_network_modes(task.config)
    mode = parse_network_mode(agent_mode)
    extra_hosts: dict[str, str] = {}
    effective_mode: str = str(mode)
    if mode == "no-network":
        if include_provider_egress:
            endpoints, extra_hosts = _llm_egress_config(llm_base_url)
        else:
            endpoints, extra_hosts = (), {}
        policy = WorkspaceNetworkPolicy(
            mode="no-network",
            infrastructure_endpoints=(*endpoints, *infrastructure_endpoints),
        )
    elif mode == "public":
        # Public mode applies no policy at all; a runtime manager endpoint must
        # not make it invalid, but it also must not be recorded as a rule.
        policy = WorkspaceNetworkPolicy(mode="public")
    else:
        policy = WorkspaceNetworkPolicy(
            mode=mode,
            infrastructure_endpoints=infrastructure_endpoints,
        )
    policy = resolve_network_policy("docker", explicit=policy)
    digest = policy_digest(render_rules(policy)) if policy.requires_sidecar else None
    return policy, str(mode), digest, extra_hosts, effective_mode


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class HarborEvaluation(Evaluation):
    """Harbor task evaluation using the customized OpenHands agent harness."""

    tasks_path: str
    docker_image_prefix: str | None = Field(
        default=None,
        description=(
            "Optional registry/namespace prefix prepended to bare docker_image "
            "references (e.g. a local mirror). Never hard-coded."
        ),
    )
    agent_plugin_image: str = Field(default=DEFAULT_AGENT_PLUGIN_IMAGE)
    agent_plugin_image_musl: str | None = Field(
        default=None,
        description=(
            "Musl agent-plugin image used for task images with musl libc "
            "(e.g. Alpine). Required for such images; the glibc plugin cannot run."
        ),
    )
    verifier_enabled: bool = Field(default=True)
    allow_shared_verifier_network_mismatch: bool = Field(
        default=False,
        description=(
            "Allow a shared verifier whose requested network_mode differs from "
            "the agent container policy. The verifier then runs under the agent's "
            "(stricter) policy; the deviation is recorded per trial. Needed for "
            "datasets whose Harbor config asks for a public verifier on a "
            "no-network agent (e.g. SWE-bench Pro V2) but whose verifier scripts "
            "are hermetic. Separate verifier sandboxes honor the exact policy."
        ),
    )
    primary_reward_key: str = Field(default="reward")
    workspace_memory_limit: str | None = Field(default=DEFAULT_WORKSPACE_MEMORY_LIMIT)
    agent_timeout_override: float | None = Field(default=None)
    verifier_timeout_override: float | None = Field(default=None)
    detach_docker_logs: bool = Field(default=True)
    use_legacy_tools: bool = Field(
        default=False, description="Use the legacy OpenHands tool set"
    )
    terminal_type: Literal["auto", "tmux", "subprocess"] = Field(
        default="auto",
        description=(
            "TerminalTool backend: 'auto' (tmux if available, else subprocess), "
            "'tmux', or 'subprocess' to disable tmux-style persistent terminals."
        ),
    )
    smart_fake_user: bool = Field(
        default=False,
        description=(
            "Use the LLM-classified smart fake user response: when the agent's "
            "last message says the work is done, ask it to call the finish tool"
        ),
    )
    bind_dev_sdk: bool = Field(
        default=False,
        description=(
            "Bind the vendored software-agent-sdk modules into the injected "
            "agent server (development; also enables client/server features "
            "newer than the plugin image)"
        ),
    )
    include_finalize_instructions: bool = Field(
        default=False,
        description=(
            "Append commit/finish guidance to the OpenHands instruction "
            "(opt-in). The harness-side git finalize still runs either way."
        ),
    )

    _task_set: HarborTaskSet | None = PrivateAttr(default=None)
    _tasks_by_id: dict[str, HarborTask] = PrivateAttr(default_factory=dict)
    _active_trial_dirs: dict[str, str] = PrivateAttr(default_factory=dict)
    _trial_settings: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)

    # -- lifecycle ---------------------------------------------------------

    def model_post_init(self, __context: Any) -> None:
        """Create the output directory but defer metadata until tasks are loaded.

        The base class overwrites ``metadata.json`` immediately; resume
        validation needs the task fingerprints first, so the write happens in
        :meth:`run` after ``prepare_instances``.
        """
        os.makedirs(self.metadata.eval_output_dir, exist_ok=True)
        # A previous run killed hard cannot have cleaned up its egress sidecar
        # or network; reclaim those before this run starts.
        try:
            from openhands.workspace.docker.egress_runtime import (
                reconcile_orphans,
            )

            reclaimed = reconcile_orphans()
            if reclaimed:
                logger.info(
                    "Reclaimed %d orphaned egress workspace(s): %s",
                    len(reclaimed),
                    ", ".join(reclaimed),
                )
        except Exception as exc:  # pragma: no cover - best effort
            logger.debug("Egress orphan reconciliation failed: %s", exc)

    def run(self, *, on_result: OnResult | None = None) -> list[EvalOutput]:
        self.prepare_instances()
        self._validate_task_capabilities()
        self._write_run_metadata()
        return super().run(on_result=on_result)

    def _validate_task_capabilities(self) -> None:
        """Validate per-task execution capabilities before starting workers.

        Agent egress policies are resolved here, so an unsupported or
        conflicting network configuration fails the run before any container is
        created instead of degrading to public networking. Separate verifier
        sandboxes (including ``no-network`` verifiers), collect hooks, and
        bucket/``no-network`` agent phases are supported.
        """
        assert self._task_set is not None
        errors: list[tuple[str, str]] = []
        for task in self._task_set.tasks:
            try:
                resolve_task_network_policy(task, self.metadata.llm.base_url)
            except ValueError as exc:
                errors.append((task.id, str(exc)))
                continue
            agent_mode, _ = resolve_phase_network_modes(task.config)
            if resolve_verifier_mode(task.config) == VERIFIER_MODE_SEPARATE:
                continue
            # A shared verifier runs inside the agent container, so it cannot
            # have a different network policy. Only an explicit verifier (or
            # environment baseline) requirement can conflict; when nothing is
            # specified the verifier simply shares the agent's policy.
            config = task.config
            verifier_config = config.verifier
            verifier_override = verifier_config.network_mode
            if (
                verifier_config.environment is not None
                and verifier_config.environment.network_mode is not None
            ):
                verifier_override = (
                    verifier_override or verifier_config.environment.network_mode
                )
            desired_verifier_mode = normalize_network_mode(verifier_override)
            if desired_verifier_mode is None:
                desired_verifier_mode = normalize_network_mode(
                    config.environment.network_mode
                )
            if desired_verifier_mode is None and not config.environment.allow_internet:
                desired_verifier_mode = "no-network"
            if (
                desired_verifier_mode is not None
                and desired_verifier_mode != agent_mode
            ):
                if self.allow_shared_verifier_network_mismatch:
                    logger.warning(
                        "Shared verifier for %s requested network_mode=%r but the "
                        "agent container has %r; running it under the agent "
                        "policy (explicit --allow-shared-verifier-network-mismatch)",
                        task.id,
                        desired_verifier_mode,
                        agent_mode,
                    )
                else:
                    errors.append(
                        (
                            task.id,
                            "shared verifier requires network_mode="
                            f"{desired_verifier_mode!r} but the agent container "
                            f"has network_mode={agent_mode!r}; use a separate "
                            "verifier sandbox for a different verifier network "
                            "policy, or pass "
                            "--allow-shared-verifier-network-mismatch to run the "
                            "verifier under the agent's (stricter) policy",
                        )
                    )
        if errors:
            task_id, message = errors[0]
            raise HarborTaskError(
                f"{len(errors)} task(s) have an unsupported agent network "
                f"configuration (first: {task_id!r}): {message}"
            )

    def prepare_instances(self) -> list[EvalInstance]:
        if self._task_set is None:
            logger.info("Loading Harbor tasks from %s", self.tasks_path)
            self._task_set = load_tasks(
                self.tasks_path,
                selected_instances_file=self.metadata.selected_instances_file,
                eval_limit=self.metadata.eval_limit,
            )
            self._tasks_by_id = {task.id: task for task in self._task_set.tasks}
            logger.info(
                "Loaded %d Harbor task(s) (dataset revision %s)",
                len(self._task_set.tasks),
                self._task_set.dataset_revision,
            )
        return [
            EvalInstance(id=task.id, data=task.to_instance_data())
            for task in self._task_set.tasks
        ]

    def _run_settings(self) -> dict[str, Any]:
        return {
            "reference_version": HARBOR_REFERENCE_VERSION,
            "reference_commit": HARBOR_REFERENCE_COMMIT,
            "workspace_backend": "docker",
            "verifier_enabled": self.verifier_enabled,
            "primary_reward_key": self.primary_reward_key,
            "agent_plugin_image": self.agent_plugin_image,
            "docker_image_prefix": self.docker_image_prefix or "",
            "workspace_memory_limit": self.workspace_memory_limit or "",
            "agent_timeout_override": self.agent_timeout_override,
            "verifier_timeout_override": self.verifier_timeout_override,
            "max_iterations": self.metadata.max_iterations,
            "conversation_timeout": self.metadata.conversation_timeout,
            "condenser": self.metadata.condenser,
            "condenser_config": self.metadata.condenser_config,
            "llm_model": self.metadata.llm.model,
        }

    def _write_run_metadata(self) -> None:
        if self._task_set is None:
            self.prepare_instances()
        assert self._task_set is not None
        output_dir = Path(self.metadata.eval_output_dir)
        run_settings = self._run_settings()
        run_settings_hash = compute_run_settings_hash(run_settings)
        check_resume_compatible(
            output_dir,
            manifest_hash=self._task_set.manifest_hash,
            run_settings_hash=run_settings_hash,
        )
        manifest_file = write_task_manifest(output_dir, self._task_set)
        resolved_policies = [
            resolve_task_network_policy(
                task,
                self.metadata.llm.base_url,
                include_provider_egress=self._include_provider_egress(),
            )
            for task in self._task_set.tasks
        ]
        network_modes = sorted({resolved[1] for resolved in resolved_policies})
        effective_policy_modes = sorted({resolved[4] for resolved in resolved_policies})
        if len(network_modes) == 1:
            self.metadata.network_mode = network_modes[0]
            self.metadata.network_policy_digest = (
                resolved_policies[0][2] if resolved_policies else None
            )
        else:
            # A run may mix modes; each trial records its own effective policy.
            self.metadata.network_mode = "mixed"
            self.metadata.network_policy_digest = None
        details = dict(self.metadata.details or {})
        details["harbor"] = {
            "reference_version": HARBOR_REFERENCE_VERSION,
            "reference_commit": HARBOR_REFERENCE_COMMIT,
            "tasks_path": str(self._task_set.tasks_path),
            "dataset_revision": self._task_set.dataset_revision,
            "task_count": len(self._task_set.tasks),
            "manifest_file": manifest_file.name,
            "manifest_hash": self._task_set.manifest_hash,
            "run_settings_hash": run_settings_hash,
            "run_settings": run_settings,
            "network_modes": network_modes,
            "network_policy_modes": effective_policy_modes,
            "network_policy_scope": "requested-baseline",
            "network_policy_digest_scope": "requested-baseline",
            "provider_egress_in_container": self._include_provider_egress(),
            "runtime_policy_provenance": (
                "per-trial effective_settings.network_policy"
            ),
        }
        self.metadata.details = details
        metadata_file = output_dir / "metadata.json"
        metadata_file.write_text(
            self.metadata.model_dump_json(indent=2), encoding="utf-8"
        )
        logger.info("Saved Harbor run metadata to %s", metadata_file)

    # -- trial layout ------------------------------------------------------

    def _begin_trial(self, instance: EvalInstance) -> str:
        execution_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            + "-"
            + uuid.uuid4().hex[:8]
        )
        trial_dir = (
            Path(self.metadata.eval_output_dir)
            / "trials"
            / instance.id
            / f"attempt-{self.current_attempt}"
            / execution_id
        )
        (trial_dir / "verifier").mkdir(parents=True, exist_ok=True)
        (trial_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        trial_record = {
            "instance_id": instance.id,
            "task_id": instance.data.get("task_id"),
            "relative_path": instance.data.get("relative_path"),
            "attempt": self.current_attempt,
            "execution_id": execution_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "fingerprint": instance.data.get("fingerprint"),
        }
        (trial_dir / _TRIAL_JSON).write_text(
            json.dumps(trial_record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self._active_trial_dirs[instance.id] = str(trial_dir)
        return str(trial_dir)

    def _task_for_instance(self, instance: EvalInstance) -> HarborTask:
        task = self._tasks_by_id.get(instance.id)
        if task is None:
            task = task_from_instance_data(instance.data)
            self._tasks_by_id[instance.id] = task
        return task

    # -- hooks -------------------------------------------------------------

    def _include_provider_egress(self) -> bool:
        """Whether the in-container agent needs the provider endpoint.

        OpenHands calls the provider from inside the task container; blackbox
        harnesses route model traffic through the host rollout manager instead.
        """
        return True

    def _prepare_network_infrastructure(
        self, task: HarborTask, instance: EvalInstance
    ) -> tuple[tuple[AllowedEndpoint, ...], dict[str, str]]:
        """Hook for runtime infrastructure exceptions needed before launch."""
        del task, instance
        return (), {}

    def _cleanup_network_infrastructure(self, instance: EvalInstance) -> None:
        """Hook to release infrastructure started by the prepare hook."""
        del instance

    def prepare_workspace(
        self,
        instance: EvalInstance,
        resource_factor: int = 1,
        forward_env: list[str] | None = None,
    ) -> RemoteWorkspace:
        task = self._task_for_instance(instance)
        trial_dir = self._begin_trial(instance)

        image = resolve_task_image(task, self.docker_image_prefix, trial_dir=trial_dir)
        workdir = resolve_effective_workdir(
            task.config.environment.workdir, image_workdir(image.reference)
        )
        task_env = resolve_env_templates(task.config.environment.env)
        agent_phase_mode, verifier_phase_mode = resolve_phase_network_modes(task.config)
        shared_verifier = resolve_verifier_mode(task.config) != VERIFIER_MODE_SEPARATE
        verifier_effective_mode = (
            agent_phase_mode if shared_verifier else verifier_phase_mode
        )
        infrastructure_endpoints, infrastructure_hosts = (
            self._prepare_network_infrastructure(task, instance)
        )
        try:
            (
                network_policy,
                agent_network_mode,
                network_policy_digest,
                network_extra_hosts,
                effective_policy_mode,
            ) = resolve_task_network_policy(
                task,
                self.metadata.llm.base_url,
                infrastructure_endpoints,
                include_provider_egress=self._include_provider_egress(),
            )
        except BaseException:
            self._cleanup_network_infrastructure(instance)
            raise
        network_extra_hosts.update(infrastructure_hosts)
        settings = {
            "image": image.reference,
            "image_digest": image.digest,
            "image_built": image.built,
            "workdir": workdir,
            "cpus": task.config.environment.cpus,
            "container_cpu_cap": container_cpu_limit(),
            "memory_mb": task.config.environment.memory_mb,
            "workspace_memory_limit": self.workspace_memory_limit,
            "storage_mb": task.config.environment.storage_mb,
            "agent_plugin_image": self.agent_plugin_image,
            "env_keys": sorted(task_env),
            "network_mode": agent_network_mode,
            "verifier_network_mode": verifier_phase_mode,
            "verifier_network_mode_effective": verifier_effective_mode,
            "verifier_network_deviation": (
                shared_verifier and verifier_phase_mode != agent_phase_mode
            ),
            "network_policy_mode": effective_policy_mode,
            "network_policy_digest": network_policy_digest,
            "network_policy_scope": "applied",
            "network_policy_requested_mode": agent_network_mode,
            "network_infrastructure_endpoints": [
                endpoint.model_dump(mode="json")
                for endpoint in network_policy.infrastructure_endpoints
            ],
            "network_extra_hosts": sorted(network_extra_hosts),
            "network_extra_hosts_mapping": dict(network_extra_hosts),
            "agent_timeout_sec": self._agent_timeout(task),
            "verifier_timeout_sec": self._verifier_timeout(task),
            "verifier_mode": resolve_verifier_mode(task.config),
            "tests_baked": task.tests_baked,
        }
        self._trial_settings[instance.id] = settings

        bind_volumes = dev_sdk_bind_volumes() if self.bind_dev_sdk else []
        if self.bind_dev_sdk:
            settings["bind_dev_sdk"] = True
        environment_upload = None
        if should_upload_environment_dir(
            task.environment_dir, docker_image=task.config.environment.docker_image
        ):
            environment_upload = str(task.environment_dir)
            settings["environment_dir_uploaded_to"] = workdir
        try:
            workspace = HarborDockerWorkspace(
                base_image=image.reference,
                working_dir=workdir,
                agent_plugin_image=self.agent_plugin_image,
                agent_plugin_image_musl=self.agent_plugin_image_musl,
                task_env=task_env,
                cpus=task.config.environment.cpus,
                memory_mb=task.config.environment.memory_mb,
                memory_limit=self.workspace_memory_limit or "14g",
                healthcheck=task.config.environment.healthcheck,
                upload_environment_dir=environment_upload,
                network_policy=network_policy,
                extra_hosts=network_extra_hosts,
                bind_volumes=bind_volumes,
                forward_env=list(forward_env or []),
                detach_logs=self.detach_docker_logs,
            )
        except BaseException:
            self._cleanup_network_infrastructure(instance)
            raise
        settings["image_digest"] = workspace.image_digest or image.digest
        try:
            for command in self.metadata.env_setup_commands or []:
                result = workspace.execute_command(command, cwd=workdir)
                if result.exit_code != 0:
                    raise RuntimeError(
                        f"Environment setup command failed ({result.exit_code}): "
                        f"{command!r}: {result.stderr.strip()[:1000]}"
                    )
        except BaseException:
            # Release both resources independently: an interruption or a
            # cleanup failure must not leave the other one behind.
            try:
                workspace.cleanup()
            except Exception:  # pragma: no cover - best effort
                logger.warning(
                    "Workspace cleanup after setup failure failed",
                    exc_info=True,
                )
            try:
                self._cleanup_network_infrastructure(instance)
            except Exception:  # pragma: no cover - best effort
                logger.warning(
                    "Network infrastructure cleanup after setup failure failed",
                    exc_info=True,
                )
            raise
        logger.info(
            "Workspace ready for %s (image=%s workdir=%s)",
            instance.id,
            image.reference,
            workdir,
        )
        return workspace

    def _agent_timeout(self, task: HarborTask) -> float | None:
        if self.agent_timeout_override is not None:
            return self.agent_timeout_override
        return task.config.agent.timeout_sec

    def _verifier_timeout(self, task: HarborTask) -> float:
        if self.verifier_timeout_override is not None:
            return self.verifier_timeout_override
        return task.config.verifier.timeout_sec

    def _capture_baseline_untracked(
        self,
        task: HarborTask,
        workspace: RemoteWorkspace,
        settings: dict[str, Any],
    ) -> set[str]:
        """OpenHands path: snapshot pre-existing untracked image artifacts."""
        if task_base_commit(task) is None:
            return set()
        workdir = str(
            settings.get("workdir") or getattr(workspace, "working_dir", "/") or "/"
        )
        return record_baseline_untracked(workspace, workdir)

    def _finalize_before_collect(
        self,
        task: HarborTask,
        workspace: RemoteWorkspace,
        instance: EvalInstance,
        trial_dir: str,
        settings: dict[str, Any],
        baseline_untracked: set[str] | None = None,
    ) -> dict[str, Any]:
        """OpenHands path: commit WIP and record git status before collect."""
        del instance
        if task_base_commit(task) is None:
            return {"status": "skipped", "reason": "no declared base commit"}
        workdir = str(
            settings.get("workdir") or getattr(workspace, "working_dir", "/") or "/"
        )
        return finalize_git_worktree(workspace, workdir, trial_dir, baseline_untracked)

    def evaluate_instance(
        self, instance: EvalInstance, workspace: RemoteWorkspace
    ) -> EvalOutput:
        task = self._task_for_instance(instance)
        trial_dir = self._active_trial_dirs.get(instance.id) or self._begin_trial(
            instance
        )
        settings = dict(self._trial_settings.get(instance.id, {}))
        assert isinstance(workspace, HarborDockerWorkspace)

        instruction = build_agent_instruction(
            task, include_instructions=self.include_finalize_instructions
        )
        baseline_untracked = self._capture_baseline_untracked(task, workspace, settings)
        phase = self._run_agent_phase(task, workspace, instance, trial_dir)
        events = phase.events
        messages = phase.messages
        trajectories = phase.trajectories
        tools_list = phase.tools
        metrics = phase.metrics

        # A WIP or max-iteration rollout still needs a committed diff for the
        # collect hooks/verifier; OpenHands subclasses may skip this hook.
        git_finalize = self._finalize_before_collect(
            task,
            workspace,
            instance,
            trial_dir,
            settings,
            baseline_untracked=baseline_untracked,
        )

        # Harbor order: collect hooks -> artifacts -> (stop agent) -> verifier.
        collect_hooks = run_collect_hooks(
            workspace,
            task,
            trial_dir=trial_dir,
            run_dir=self.metadata.eval_output_dir,
        )
        artifacts = collect_artifacts(
            workspace,
            task,
            trial_dir=trial_dir,
            run_dir=self.metadata.eval_output_dir,
        )
        verifier_mode = resolve_verifier_mode(task.config)
        if verifier_mode == VERIFIER_MODE_SEPARATE:
            # The separate verifier must not reuse or depend on the agent
            # container; archive the conversation and stop it first.
            self._capture_conversation_archive(workspace, instance)
            workspace.cleanup()
            verifier = run_separate_verifier(
                task,
                trial_dir=trial_dir,
                run_dir=self.metadata.eval_output_dir,
                agent_image=str(settings.get("image") or ""),
                docker_image_prefix=self.docker_image_prefix,
                primary_reward_key=self.primary_reward_key,
                timeout_override=self.verifier_timeout_override,
                enabled=self.verifier_enabled,
                artifacts=artifacts,
            )
        else:
            verifier = run_shared_verifier(
                workspace,
                task,
                trial_dir=trial_dir,
                run_dir=self.metadata.eval_output_dir,
                primary_reward_key=self.primary_reward_key,
                timeout_override=self.verifier_timeout_override,
                enabled=self.verifier_enabled,
            )
        apply_pre_verifier_failure(verifier, collect_hooks)

        test_result = {
            "verifier": verifier,
            "agent": {
                "status": phase.status,
                "error": phase.error,
                "duration_sec": round(phase.duration_sec, 3),
                "timeout_sec": phase.timeout_sec,
                "git_finalize": git_finalize,
            },
            "collect": collect_hooks,
            "artifacts": artifacts,
            "trial": {
                "instance_id": instance.id,
                "attempt": self.current_attempt,
                "trial_dir": _relative_to_run_dir(
                    trial_dir, self.metadata.eval_output_dir
                ),
                "image": settings.get("image"),
                "image_digest": settings.get("image_digest"),
                "image_built": settings.get("image_built"),
                "workdir": settings.get("workdir"),
                "verifier_mode": verifier_mode,
                "network_mode": settings.get("network_mode"),
                "verifier_network_mode": settings.get("verifier_network_mode"),
                "verifier_network_mode_effective": settings.get(
                    "verifier_network_mode_effective"
                ),
                "verifier_network_deviation": settings.get(
                    "verifier_network_deviation"
                ),
                "network_policy_mode": settings.get("network_policy_mode"),
                "network_policy_digest": settings.get("network_policy_digest"),
                "effective_settings": settings,
            },
            "task": {
                "task_id": task.id,
                "relative_path": task.relative_path,
                "schema_version": task.config.schema_version,
                "fingerprint": task.fingerprint,
                "verifier_enabled": self.verifier_enabled,
                "primary_reward_key": self.primary_reward_key,
            },
        }

        history_dump = {
            "instance_id": instance.id,
            "messages": messages,
            "model": self.metadata.llm.model,
            "tools": tools_list,
            "temperature": self.metadata.llm.temperature,
            "top_p": self.metadata.llm.top_p,
            "test_result": test_result,
            "trajectories": trajectories,
        }
        history_dump.update(phase.history_extra)
        history_dump["git_finalize"] = git_finalize
        pruning = pruning_metadata(resolve_pruning_config(events))
        if pruning is not None:
            history_dump["pruning"] = pruning
        _write_history(trial_dir, history_dump)

        logger.info(
            "Trial %s finished: agent=%s verifier=%s reward=%s",
            instance.id,
            phase.status,
            verifier.get("status"),
            verifier.get("reward"),
        )
        return EvalOutput(
            instance_id=instance.id,
            attempt=self.current_attempt,
            test_result=test_result,
            instruction=instruction,
            error=None,
            history=events,
            metrics=metrics,
            instance=instance.data,
        )

    def _run_agent_phase(
        self,
        task: HarborTask,
        workspace: RemoteWorkspace,
        instance: EvalInstance,
        trial_dir: str,
    ) -> AgentPhase:
        """Run the default OpenHands agent for one trial.

        Subclasses replace this with another agent loop (blackbox harness or
        mini-swe-agent) while reusing the Harbor collect/artifact/verifier and
        record-writing pipeline in :meth:`evaluate_instance`.
        """
        del trial_dir  # OpenHands needs no trial-scoped state here
        instruction = self._instruction_for_agent(task, instance)
        agent_started = time.monotonic()
        agent_status = AGENT_STATUS_COMPLETED
        agent_error: str | None = None
        conversation: BaseConversation | None = None
        try:
            agent = Agent(
                llm=self.metadata.llm,
                condenser=get_condenser(
                    self.metadata.condenser,
                    self.metadata.llm,
                    self.metadata.condenser_config,
                ),
                tools=agent_tools(
                    use_legacy_tools=self.use_legacy_tools,
                    terminal_type=effective_terminal_type(
                        self.terminal_type,
                        musl_plugin=bool(
                            getattr(workspace, "musl_plugin_active", False)
                        ),
                    ),
                ),
                system_prompt_kwargs={"cli_mode": True},
            )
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
            conversation.send_message(instruction)

            agent_timeout = self._agent_timeout(task)
            deadline = time.monotonic() + agent_timeout if agent_timeout else None
            try:
                custom_fake_user = self._fake_user_response_fn()
                if custom_fake_user is not None:
                    # A stage-specific response overrides the harness-wide
                    # smart-fake-user switch: multi-stage prompts need a nudge
                    # toward their own terminal action (e.g. an audit report),
                    # not the generic "keep fixing" message.
                    fake_user_runner = run_conversation_with_fake_user_response
                    fake_user_kwargs: dict[str, Any] = {
                        "fake_user_response_fn": custom_fake_user
                    }
                elif self.smart_fake_user:
                    fake_user_runner = run_conversation_with_smart_fake_user_response
                    fake_user_kwargs = {}
                else:
                    fake_user_runner = run_conversation_with_fake_user_response
                    fake_user_kwargs = {}
                max_iterations = self.metadata.max_iterations
                budget_warning_after = (
                    max(1, int(max_iterations * 0.9))
                    if max_iterations and max_iterations > 1
                    else None
                )
                fake_user_runner(
                    conversation,
                    timeout=self.metadata.conversation_timeout,
                    deadline=deadline,
                    budget_warning_after=budget_warning_after,
                    budget_warning=_BUDGET_WARNING_TEXT,
                    **fake_user_kwargs,
                )
            except TimeoutError as exc:
                agent_status = AGENT_STATUS_TIMEOUT
                agent_error = str(exc) or "agent execution timed out"
                logger.warning(
                    "Agent timed out for %s after %ss; stopping execution before "
                    "grading",
                    instance.id,
                    agent_timeout,
                )
                _stop_agent_execution(conversation)
            except Exception as exc:
                agent_status = AGENT_STATUS_ERROR
                agent_error = f"{type(exc).__name__}: {exc}"
                logger.error("Agent run failed for %s: %s", instance.id, agent_error)
                _stop_agent_execution(conversation)
        except Exception:
            # A failure before the conversation can run means there is no usable
            # rollout; let the worker retry / record a top-level error.
            if conversation is not None:
                _close_conversation(conversation)
            raise

        duration = time.monotonic() - agent_started
        events, messages, trajectories, tools_list, metrics = _export_trajectory(
            conversation
        )
        if max_iterations_reached(events) and agent_status == AGENT_STATUS_COMPLETED:
            agent_status = AGENT_STATUS_MAX_ITERATIONS
            logger.info(
                "Agent for %s hit the iteration cap; finalizing WIP and grading it",
                instance.id,
            )
        _close_conversation(conversation)
        return AgentPhase(
            status=agent_status,
            error=agent_error,
            duration_sec=duration,
            messages=messages,
            trajectories=trajectories,
            tools=tools_list,
            events=events,
            metrics=metrics,
            timeout_sec=self._agent_timeout(task),
        )

    # -- stage hooks -------------------------------------------------------

    def _instruction_for_agent(self, task: HarborTask, instance: EvalInstance) -> str:
        """Return the user instruction delivered to the agent for this trial.

        Multi-stage workflows override this to inject a stage prompt while
        keeping the rest of the Harbor trial lifecycle unchanged.
        """
        del instance
        return build_agent_instruction(
            task, include_instructions=self.include_finalize_instructions
        )

    def _fake_user_response_fn(self) -> FakeUserResponseFn | None:
        """Optional stage-specific fake-user response generator.

        Returning ``None`` keeps the default (fixer-oriented) response and the
        ``--smart-fake-user`` switch. A workflow stage returns its own callable.
        """
        return None

    def _capture_conversation_archive(
        self, workspace: RemoteWorkspace, instance: EvalInstance
    ) -> None:
        """Archive the agent-server conversation store into the trial directory.

        The base worker writes ``conversations/<id>.tar.gz`` which would
        overwrite earlier attempts; Harbor trial directories are per execution.
        """
        if getattr(workspace, "container_id", None) is None:
            logger.debug(
                "Agent workspace for %s is already stopped; archive was captured "
                "before verification",
                instance.id,
            )
            return
        trial_dir = self._active_trial_dirs.get(instance.id)
        if not trial_dir:
            logger.debug("No trial directory for %s; skipping archive", instance.id)
            return
        conversations_dir = getattr(
            workspace, "conversations_dir", "/tmp/harbor/conversations"
        )
        remote_tar = "/tmp/harbor-conversations.tar.gz"
        relative = shlex.quote(str(conversations_dir).lstrip("/"))
        try:
            built = workspace.execute_command(
                f"if [ -d {shlex.quote(str(conversations_dir))} ]; then "
                f"tar -czf {remote_tar} -C / {relative}; else exit 3; fi",
                timeout=300,
            )
            if built.exit_code == 3:
                logger.debug(
                    "No conversation archive for %s (directory not found)",
                    instance.id,
                )
                return
            if built.exit_code != 0:
                logger.warning(
                    "Failed to build conversation archive for %s: %s",
                    instance.id,
                    built.stderr.strip()[:500],
                )
                return
            destination = Path(trial_dir) / "conversations.tar.gz"
            result = workspace.file_download(remote_tar, destination)
            if not result.success:
                logger.warning(
                    "Failed to download conversation archive for %s: %s",
                    instance.id,
                    result.error,
                )
        except Exception as exc:  # pragma: no cover - best-effort archive
            logger.warning(
                "Failed to capture conversation archive for %s: %s",
                instance.id,
                exc,
            )


# ---------------------------------------------------------------------------
# Helpers shared with tests
# ---------------------------------------------------------------------------


def task_from_instance_data(data: dict[str, Any]) -> HarborTask:
    """Rebuild a :class:`HarborTask` from normalized ``EvalInstance.data``."""
    config = HarborTaskConfig.model_validate(data["config"])
    validate_supported(config, str(data.get("relative_path", data.get("task_id", "?"))))
    return HarborTask(
        id=str(data["task_id"]),
        relative_path=str(data["relative_path"]),
        path=Path(str(data["task_dir"])),
        dataset_root=Path(str(data["dataset_root"])),
        config=config,
        instruction=str(data.get("instruction", "")),
        fingerprint=str(data.get("fingerprint", "")),
        test_script=str(data.get("test_script", "test.sh")),
        tests_baked=bool(data.get("tests_baked", False)),
    )


def _relative_to_run_dir(path: str | Path, run_dir: str) -> str:
    try:
        return Path(path).resolve().relative_to(Path(run_dir).resolve()).as_posix()
    except ValueError:
        return str(path)


def _stop_agent_execution(conversation: BaseConversation) -> None:
    """Ask the agent server to pause and wait for a non-running state."""
    try:
        conversation.pause()
    except Exception as exc:
        logger.warning("Failed to pause conversation: %s", exc)
        return
    deadline = time.monotonic() + _AGENT_STOP_TIMEOUT_SEC
    while time.monotonic() < deadline:
        try:
            status = conversation.state.execution_status
        except Exception:
            return
        if status.is_terminal() or status in (
            ConversationExecutionStatus.PAUSED,
            ConversationExecutionStatus.IDLE,
        ):
            return
        time.sleep(0.5)
    logger.warning(
        "Agent execution did not stop within %ss after pause",
        _AGENT_STOP_TIMEOUT_SEC,
    )


def _close_conversation(conversation: BaseConversation | None) -> None:
    if conversation is None:
        return
    try:
        conversation.close()
    except Exception as exc:  # pragma: no cover - best effort cleanup
        logger.debug("Failed to close conversation: %s", exc)


def _export_trajectory(
    conversation: BaseConversation | None,
) -> tuple[list[Any], list[dict[str, Any]], list[Any], list[Any], Any]:
    """Export events, model-view messages/trajectories, tools, and metrics."""
    events: list[Any] = []
    messages: list[dict[str, Any]] = []
    trajectories: list[Any] = []
    tools_list: list[Any] = []
    metrics = None
    if conversation is None:
        return events, messages, trajectories, tools_list, metrics
    try:
        sync_remote_conversation_state(conversation)
    except Exception:  # pragma: no cover - best effort resync
        logger.debug("Remote conversation resync failed", exc_info=True)
    try:
        events = list(conversation.state.events)
    except Exception:  # pragma: no cover - best effort export
        logger.warning("Failed to read conversation events")
        return events, messages, trajectories, tools_list, metrics
    try:
        pruning_config = resolve_pruning_config(events)
        messages = build_messages(events, pruning_config)
        trajectories = build_trajectories(events, pruning_config)
    except Exception:
        logger.warning("Failed to build model-view trajectory", exc_info=True)
        messages = []
        trajectories = []

    for event in events:
        if isinstance(event, SystemPromptEvent):
            for tool in event.tools:
                if isinstance(tool, ToolDefinition):
                    tools_list.append(tool.to_openai_tool())
    try:
        metrics = conversation.conversation_stats.get_combined_metrics()
    except Exception:  # pragma: no cover - remote stats may be unavailable
        logger.debug("Failed to read conversation metrics", exc_info=True)
    return events, messages, trajectories, tools_list, metrics


def _write_history(trial_dir: str | Path, dump_data: dict[str, Any]) -> None:
    path = Path(trial_dir) / _HISTORY_JSON
    try:
        path.write_text(
            json.dumps(dump_data, indent=2, default=str) + "\n", encoding="utf-8"
        )
        logger.info("Dumped conversation history to %s", path)
    except OSError:
        logger.warning("Failed to write history for %s", trial_dir, exc_info=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser():
    parser = get_parser()
    parser.set_defaults(
        dataset=None,
        workspace="docker",
        max_attempts=1,
        max_retries=0,
    )
    parser.add_argument(
        "--tasks-path",
        type=str,
        required=True,
        help=(
            "Path to an individual Harbor task directory or a dataset root "
            "(nested subsets are discovered recursively)."
        ),
    )
    parser.add_argument(
        "--docker-image-prefix",
        type=str,
        default=None,
        help=(
            "Registry/namespace prefix prepended to a bare docker_image "
            "reference (e.g. a local mirror). Ignored when the reference "
            "already contains a registry host."
        ),
    )
    parser.add_argument(
        "--agent-plugin-image-musl",
        default=None,
        help=(
            "Agent-plugin image for musl (Alpine) task images. The default "
            "glibc plugin cannot start there. Build one with "
            "benchmarks/harbor/docker/Dockerfile.agent-plugin-musl."
        ),
    )
    parser.add_argument(
        "--agent-plugin-image",
        type=str,
        default=DEFAULT_AGENT_PLUGIN_IMAGE,
        help=(
            "Image providing the /agent-server volume injected into task images "
            "(default: %(default)s, or AGENT_PLUGIN_IMAGE)."
        ),
    )
    parser.add_argument(
        "--skip-verifier",
        action="store_true",
        help=(
            "Run inference only and mark trials as unscored (explicit "
            "inference-only mode)."
        ),
    )
    parser.add_argument(
        "--primary-reward-key",
        type=str,
        default="reward",
        help=(
            "Reward key used as the primary score (default: 'reward'). A "
            "dataset with a different primary metric must pass it explicitly."
        ),
    )
    parser.add_argument(
        "--workspace-memory-limit",
        type=str,
        default=DEFAULT_WORKSPACE_MEMORY_LIMIT,
        help=(
            "Fallback Docker memory limit for task images without memory_mb "
            "(default: %(default)s, or HARBOR_WORKSPACE_MEMORY_LIMIT)."
        ),
    )
    parser.add_argument(
        "--agent-timeout",
        type=float,
        default=None,
        help="Override [agent].timeout_sec for every task (seconds).",
    )
    parser.add_argument(
        "--verifier-timeout",
        type=float,
        default=None,
        help="Override [verifier].timeout_sec for every task (seconds).",
    )
    parser.add_argument(
        "--allow-shared-verifier-network-mismatch",
        action="store_true",
        help=(
            "Allow a shared verifier whose requested network_mode differs from "
            "the agent container policy: the verifier runs under the agent's "
            "(stricter) policy and the deviation is recorded. Use for hermetic "
            "verifier scripts (e.g. SWE-bench Pro V2) when a separate verifier "
            "sandbox is not desired; separately sandboxed verifiers are exact."
        ),
    )
    parser.add_argument(
        "--terminal-type",
        choices=["auto", "tmux", "subprocess"],
        default="auto",
        help=(
            "Terminal backend for the default tool preset: 'auto' (tmux when "
            "available, else subprocess), 'tmux', or 'subprocess' to switch off "
            "tmux-style persistent terminals."
        ),
    )
    parser.add_argument(
        "--include-finalize-instructions",
        action="store_true",
        help=(
            "Append commit/finish guidance to the OpenHands instruction. The "
            "harness-side git finalize before collect runs regardless."
        ),
    )
    parser.add_argument(
        "--use-legacy-tools",
        action="store_true",
        help="Use the legacy OpenHands tool set instead of the default preset.",
    )
    parser.add_argument(
        "--smart-fake-user",
        action="store_true",
        help=(
            "Use the LLM-classified smart fake user response: when the agent's "
            "last message says the work is done, ask it to call the finish tool."
        ),
    )
    parser.add_argument(
        "--bind-dev-sdk",
        action="store_true",
        help=(
            "Bind the vendored vendor/software-agent-sdk modules into the "
            "injected agent server (development; enables features newer than "
            "the plugin image, e.g. the replay condenser)."
        ),
    )
    parser.add_argument(
        "--no-detach-docker-logs",
        action="store_true",
        help="Do not stream task container logs into the instance log.",
    )
    return parser


def _preflight_docker() -> None:
    try:
        completed = subprocess.run(
            ["docker", "version"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Docker is not available: {exc}") from exc
    if completed.returncode != 0:
        raise SystemExit(
            "Docker daemon is not available; harbor-infer requires local Docker:\n"
            f"{completed.stderr.strip()}"
        )


def _validate_cli(args: Any) -> None:
    if args.workspace != "docker":
        raise SystemExit(
            f"Unsupported --workspace {args.workspace!r}: Harbor Phase 1 supports "
            "only the local Docker backend (--workspace docker)."
        )
    if args.max_attempts != 1:
        raise SystemExit(
            "Harbor Phase 1 supports only --max-attempts 1: verifier-driven "
            "retries need Harbor-aware critic policies that are not implemented."
        )
    if args.critic != "pass":
        raise SystemExit(
            f"Unsupported --critic {args.critic!r}: Harbor Phase 1 requires the "
            "'pass' critic (rollout retries are separate from verifier grading)."
        )
    if args.max_retries < 0:
        raise SystemExit("--max-retries must be >= 0")
    if not os.path.isdir(args.tasks_path):
        raise SystemExit(f"--tasks-path is not a directory: {args.tasks_path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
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
    dataset_description = dataset_label.replace("/", "__")
    # All trial/verifier bind mounts are passed to Docker; a relative
    # output dir would become an invalid named-volume source.
    output_base = os.path.abspath(args.output_dir)
    structured_output_dir = construct_eval_output_dir(
        base_dir=output_base,
        dataset_name=dataset_description,
        model_name=llm.model,
        max_iterations=args.max_iterations,
        eval_note=args.note,
    )

    critic = create_critic(args)
    logger.info("Using critic: %s", type(critic).__name__)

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

    evaluator = HarborEvaluation(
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
        use_legacy_tools=args.use_legacy_tools,
        include_finalize_instructions=args.include_finalize_instructions,
        terminal_type=args.terminal_type,
        smart_fake_user=args.smart_fake_user,
        bind_dev_sdk=args.bind_dev_sdk,
    )
    evaluator.run(on_result=get_default_on_result_writer(evaluator.output_path))

    logger.info("Harbor evaluation completed!")


if __name__ == "__main__":
    main()
