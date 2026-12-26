"""Per-instance pipeline shared by every blackbox harness run.

The task-specific ``run_infer_harnesses.py`` entry points only decide the image,
the repository path and the prompt. This module does the rest for one instance:

1. install the portable harness distribution into the task container;
2. reset the repository to the dataset base commit and record pre-existing
   untracked files (image build artifacts must never leak into the patch);
3. start one ``rollout-manager`` proxy session on the host;
4. run the harness headless inside the container, with its model endpoint
   pointing at the proxy;
5. finalize the capture, export the trajectory series, and collect the patch;
6. optionally judge the patch and write the per-attempt history file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
from dataclasses import dataclass, field
from ipaddress import IPv4Network
from pathlib import Path
from typing import Any

import jinja2

from benchmarks.utils.execution_judge import ExecutionBasedJudge
from benchmarks.utils.harnesses.base import InstalledHarness, create_harness
from benchmarks.utils.harnesses.config import HarnessConfig
from benchmarks.utils.harnesses.distribution import ensure_distribution
from benchmarks.utils.harnesses.history_io import (
    ATTEMPTS_DIRNAME,
    HISTORY_GZ_SUFFIX,
    STREAMLINED_GZ_SUFFIX,
    STREAMLINED_LITE_SUFFIX,
    read_json,
    write_json_atomic,
)
from benchmarks.utils.harnesses.rollout import (
    FINISH_REQUEST_GRACE_SEC,
    RolloutManager,
    RolloutManagerConfig,
    RolloutManagerError,
    attach_stop_sequences_to_history,
    build_metrics,
    collect_tool_sets,
    embed_history_loss_mask,
    embed_history_reasoning,
    export_summary,
    load_rollout_export,
    main_trajectory,
    resolve_trajectory_tools,
    upstream_credentials,
)
from benchmarks.utils.harnesses.streamline import (
    build_streamlined_lite,
    streamline_history,
)
from benchmarks.utils.harnesses.workspace import (
    DockerContainerWorkspace,
    docker_network_gateway,
)
from benchmarks.utils.models import EvalInstance
from benchmarks.utils.patch_utils import remove_files_from_patch
from benchmarks.utils.routing_key import maybe_generate_routing_key
from openhands.sdk.llm import LLM, Metrics
from openhands.workspace.docker.network_policy import (
    AllowedEndpoint,
    WorkspaceNetworkPolicy,
)
from openhands.workspace.docker.nftables_renderer import (
    policy_digest,
    render_rules,
)


logger = logging.getLogger(__name__)

GIT_AUTHOR_NAME = "OpenHands Evaluation"
GIT_AUTHOR_EMAIL = "evaluation@openhands.dev"


@dataclass
class HarnessRunRequest:
    """Task-specific inputs for one harness run.

    ``label`` distinguishes several harness runs of the same instance/attempt
    inside one container (for example implementation, review and fix passes).
    It is appended to the rollout/log file names and the rollout-manager
    session id.
    """

    instance: EvalInstance
    attempt: int
    repo_path: str
    base_commit: str
    instruction: str
    output_dir: str
    max_iterations: int
    conversation_timeout: float | None = None
    extra_env: dict[str, str] = field(default_factory=dict)
    label: str = ""


@dataclass
class HarnessRunResult:
    """Everything the evaluation layer needs from one harness attempt."""

    git_patch: str
    instruction: str
    history: dict[str, Any]
    history_path: str
    evaluation: bool | None
    metrics: Metrics | None
    rollout_export_path: str | None = None
    streamlined_history_path: str | None = None
    warnings: list[str] = field(default_factory=list)
    installed: InstalledHarness | None = None


@dataclass
class FinalizedHistoryPaths:
    """Where the history files for one attempt were written."""

    history_path: str
    streamlined_history_path: str | None
    streamlined_lite_path: str | None


def attempt_file_tag(instance_id: str, attempt: int, label: str = "") -> str:
    """Stem shared by one attempt's rollout/log file names."""
    tag = f"{instance_id}.attempt{attempt}"
    return f"{tag}.{label}" if label else tag


@dataclass
class HarnessMemory:
    """One optional harness memory-file installation (CLAUDE.md / AGENTS.md)."""

    source: str
    target: str
    sha256: str
    content: str
    rendered: bool = False
    home_paths: list[str] = field(default_factory=list)
    project_paths: list[str] = field(default_factory=list)
    project_backups: dict[str, str | None] = field(default_factory=dict)
    restored: bool = False

    @property
    def destinations(self) -> list[str]:
        return [*self.home_paths, *self.project_paths]


def _memory_template_context(request: HarnessRunRequest) -> dict[str, Any]:
    """Template variables available to a harness memory file.

    Mirrors the common prompt-template context (``instance`` and derived names)
    plus the run request, so workflow fragments can be shared between the user
    instruction and the harness memory file.
    """
    repo = str(request.instance.data.get("repo") or "")
    return {
        "instance": request.instance.data,
        "request": request,
        "repo_path": request.repo_path,
        "base_commit": request.base_commit,
        "attempt": request.attempt,
        "max_iterations": request.max_iterations,
        "output_dir": request.output_dir,
        "lang": str(request.instance.data.get("language") or "").lower(),
        "workspace_dir_name": repo.split("/")[-1] if repo else "",
        "actual_workspace_path": request.repo_path,
    }


def _memory_should_render(path: Path, content: str, mode: str) -> bool:
    """Resolve ``--harness-memory-render`` for one file."""
    if mode == "on":
        return True
    if mode == "off":
        return False
    return path.suffix in {".j2", ".jinja", ".jinja2"} or (
        "{{" in content or "{%" in content
    )


def render_memory_content(
    content: str,
    *,
    source: str,
    mode: str,
    context: dict[str, Any] | None,
) -> tuple[str, bool]:
    """Render the optional memory file as a Jinja template when enabled."""
    if not _memory_should_render(Path(source), content, mode):
        return content, False
    source_path = Path(source)
    try:
        if source_path.is_file():
            env = jinja2.Environment(
                loader=jinja2.FileSystemLoader(str(source_path.parent)),
                undefined=jinja2.StrictUndefined,
                autoescape=False,
            )
            rendered = env.get_template(source_path.name).render(**(context or {}))
        else:
            rendered = (
                jinja2.Environment(undefined=jinja2.StrictUndefined, autoescape=False)
                .from_string(content)
                .render(**(context or {}))
            )
    except jinja2.TemplateError as exc:
        raise RuntimeError(
            f"Failed to render harness memory template {source!r}: {exc}"
        ) from exc
    return rendered, True


def _install_home_memory(
    workspace: DockerContainerWorkspace,
    harness: Any,
    installed: Any,
    config: HarnessConfig,
    repo_path: str,
    *,
    template_context: dict[str, Any] | None = None,
) -> HarnessMemory | None:
    """Install the optional memory file into the harness home/config dirs."""
    if not config.memory_file:
        return None
    source = Path(config.memory_file)
    raw = source.read_text(encoding="utf-8")
    content, rendered = render_memory_content(
        raw,
        source=str(source),
        mode=config.memory_render,
        context=template_context,
    )
    paths = harness.memory_paths(installed, repo_path)
    home_paths = (
        list(paths.get("home", [])) if config.memory_target in ("home", "both") else []
    )
    project_paths = (
        list(paths.get("project", []))
        if config.memory_target in ("project", "both")
        else []
    )
    for path in home_paths:
        workspace.write_text(content, path)
    logger.info(
        "Installed harness memory file %s into %d home path(s)",
        source,
        len(home_paths),
    )
    return HarnessMemory(
        source=str(source),
        target=config.memory_target,
        sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        content=content,
        rendered=rendered,
        home_paths=home_paths,
        project_paths=project_paths,
    )


def _install_project_memory(
    workspace: DockerContainerWorkspace, memory: HarnessMemory
) -> None:
    """Install project-root memory after the repo reset; remember originals."""
    for path in memory.project_paths:
        memory.project_backups[path] = (
            workspace.read_text(path) if workspace.path_exists(path) else None
        )
        workspace.write_text(memory.content, path)
    if memory.project_paths:
        logger.info(
            "Installed harness memory file into %d project path(s)",
            len(memory.project_paths),
        )


def _restore_project_memory(
    workspace: DockerContainerWorkspace, memory: HarnessMemory | None
) -> None:
    """Restore project-root memory so it never leaks into the candidate patch."""
    if memory is None or memory.restored:
        return
    memory.restored = True
    for path, original in memory.project_backups.items():
        if original is None:
            workspace.execute_command(f"rm -f {shlex.quote(path)}", timeout=30)
        else:
            workspace.write_text(original, path)


def run_harness_instance(
    request: HarnessRunRequest,
    *,
    workspace: DockerContainerWorkspace,
    config: HarnessConfig,
    llm: LLM,
    judge: ExecutionBasedJudge | None = None,
    manager: RolloutManager | None = None,
    proxy_host: str | None = None,
    write_files: bool = True,
    installed: InstalledHarness | None = None,
) -> HarnessRunResult:
    """Run one harness attempt and return the patch plus history payload.

    ``write_files=False`` returns the raw history payload without finalizing or
    writing the per-attempt history files. Callers that compose several harness
    runs into one record (for example implementation -> review -> fix) finalize
    the composed record once with :func:`write_finalized_history`.

    ``installed`` reuses a harness distribution already installed in the
    container by a previous pass, avoiding a second copy/mount of the portable
    distribution.
    """
    instance = request.instance
    instance_id = instance.id
    output_dir = request.output_dir
    rollout_dir = os.path.join(output_dir, "rollout")
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(rollout_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    warnings: list[str] = []
    harness = create_harness(config.name)
    if installed is None:
        distribution = ensure_distribution(config)
        installed = harness.install(workspace, distribution, config)
    memory = _install_home_memory(
        workspace,
        harness,
        installed,
        config,
        request.repo_path,
        template_context=_memory_template_context(request),
    )

    checkout_commit, baseline_untracked = prepare_repository(
        workspace, request.repo_path, request.base_commit
    )
    if memory is not None:
        memory_baseline = _untracked_project_memory_paths(
            workspace, request.repo_path, memory.project_paths
        )
        _install_project_memory(workspace, memory)
        baseline_untracked |= memory_baseline

    upstream_url, upstream_api_key, upstream_model, harness_model = (
        upstream_credentials(llm, config)
    )
    harness_model = config.harness_model or harness_model
    logger.info(
        "Harness %s upstream=%s model=%s harness_model=%s repo=%s base=%s",
        config.name,
        upstream_url,
        upstream_model,
        harness_model,
        request.repo_path,
        checkout_commit,
    )

    max_turns = config.resolve_max_turns(request.max_iterations)
    tag = attempt_file_tag(instance_id, request.attempt, request.label)
    harness_log = os.path.join(logs_dir, f"{tag}.harness.jsonl")
    rollout_export = os.path.join(rollout_dir, f"{tag}.json")
    rollout_log = os.path.join(logs_dir, f"{tag}.rollout-manager.log")

    if manager is None:
        manager = _start_rollout_manager(
            workspace=workspace,
            config=config,
            instance_id=instance_id,
            attempt=request.attempt,
            label=request.label,
            output_path=rollout_export,
            log_path=rollout_log,
            upstream_url=upstream_url,
            upstream_api_key=upstream_api_key,
            upstream_model=upstream_model,
            harness_name=config.name,
            harness_version=config.version,
        )
        manager_host = workspace.host_alias
    else:
        manager_host = proxy_host or manager.config.host

    run_record: dict[str, Any] = {}
    try:
        harness_run = harness.run(
            workspace,
            config,
            installed,
            proxy_url=f"http://{manager_host}:{manager.port}",
            harness_model=harness_model,
            instruction=request.instruction,
            max_turns=max_turns,
            repo_path=request.repo_path,
            log_path=harness_log,
            timeout_sec=request.conversation_timeout,
            extra_env=request.extra_env,
        )
        run_record = {
            "exit_code": harness_run.exit_code,
            "timed_out": harness_run.timed_out,
            "duration_seconds": round(harness_run.outcome.duration_seconds, 3),
            "log_path": harness_log,
            "result": harness_run.result_event,
        }
        if harness_run.timed_out:
            warnings.append(f"harness timed out after {request.conversation_timeout}s")
        if harness_run.exit_code != 0:
            warnings.append(f"harness exited with code {harness_run.exit_code}")
    finally:
        _restore_project_memory(workspace, memory)
        try:
            manager.finish(config.rollout_finish_timeout_sec + FINISH_REQUEST_GRACE_SEC)
        except RolloutManagerError as exc:
            warnings.append(f"rollout-manager finish failed: {exc}")
            logger.warning("rollout-manager finish failed for %s: %s", instance_id, exc)
        finally:
            manager.stop()

    export = _load_export(rollout_export, warnings)
    main_trajectory_payload = main_trajectory(export) if export else None
    metrics = build_metrics(export, model_name=llm.model) if export else None
    stats = export_summary(export) if export else {}
    if export is not None and int(stats.get("requests") or 0) == 0:
        warnings.append("rollout export contains no captured requests")
        logger.warning("No rollout requests captured for %s", instance_id)

    _restore_project_memory(workspace, memory)
    git_patch = collect_patch(
        workspace,
        request.repo_path,
        request.base_commit,
        baseline_untracked=baseline_untracked,
    )

    evaluation = _judge_instance(judge, instance_id, git_patch, instance.data)

    history = build_history_payload(
        request=request,
        config=config,
        installed_version=installed.version,
        model=getattr(llm, "model", None),
        upstream_model=upstream_model,
        harness_model=harness_model,
        rollout_export_path=rollout_export,
        export=export,
        main_trajectory_payload=main_trajectory_payload,
        stats=stats,
        run_record=run_record,
        git_patch=git_patch,
        evaluation=evaluation,
        baseline_untracked=baseline_untracked,
        warnings=warnings,
    )
    if memory is not None:
        history["memory"] = {
            "source": memory.source,
            "target": memory.target,
            "sha256": memory.sha256,
            "destinations": memory.destinations,
            "rendered": memory.rendered,
            "restored_after_run": memory.restored,
        }
    if not write_files:
        logger.info(
            "Harness run for %s finished without writing files: captures=%s, "
            "trajectories=%s",
            instance_id,
            stats.get("requests"),
            stats.get("trajectories"),
        )
        return HarnessRunResult(
            git_patch=git_patch,
            instruction=request.instruction,
            history=history,
            history_path=history_file_path(output_dir, instance_id, request.attempt),
            evaluation=evaluation,
            metrics=metrics,
            rollout_export_path=rollout_export if export is not None else None,
            warnings=warnings,
            installed=installed,
        )

    finalized = write_finalized_history(
        output_dir=output_dir,
        instance_id=instance_id,
        attempt=request.attempt,
        history=history,
        config=config,
        warnings=warnings,
    )
    logger.info(
        "Harness run for %s finished: patch=%d bytes, captures=%s, trajectories=%s",
        instance_id,
        len(git_patch),
        stats.get("requests"),
        stats.get("trajectories"),
    )
    return HarnessRunResult(
        git_patch=git_patch,
        instruction=request.instruction,
        history=history,
        history_path=finalized.history_path,
        streamlined_history_path=finalized.streamlined_history_path,
        evaluation=evaluation,
        metrics=metrics,
        rollout_export_path=rollout_export if export is not None else None,
        warnings=warnings,
        installed=installed,
    )


def write_finalized_history(
    *,
    output_dir: str,
    instance_id: str,
    attempt: int,
    history: dict[str, Any],
    config: HarnessConfig,
    warnings: list[str] | None = None,
) -> FinalizedHistoryPaths:
    """Finalize one history payload and write the per-attempt history files.

    The history is mutated in place: reasoning and loss masks are embedded in
    the messages, stop sequences are re-attached, and relative paths to the
    streamlined companions are recorded. Streamlining/embedding failures are
    non-fatal (they are recorded in ``warnings``) because the raw history is
    still valid training input.
    """
    warnings = warnings if warnings is not None else []
    history_path = history_file_path(output_dir, instance_id, attempt)
    streamlined_path = streamlined_history_file_path(output_dir, instance_id, attempt)
    streamlined_lite_path = streamlined_lite_history_file_path(
        output_dir, instance_id, attempt
    )
    streamlined: dict[str, Any] | None = None
    if config.write_streamlined_history:
        try:
            streamlined = streamline_history(history)
        except Exception as exc:  # noqa: BLE001 - never fail a scored attempt
            warnings.append(f"history streamlining failed: {exc}")
            logger.warning(
                "History streamlining failed for %s: %s",
                instance_id,
                exc,
                exc_info=True,
            )
    try:
        embedded_reasoning = embed_history_reasoning(history)
        if embedded_reasoning:
            history["reasoning_embedded_messages"] = embedded_reasoning
    except Exception as exc:  # noqa: BLE001 - best-effort normalization
        warnings.append(f"reasoning embedding failed: {exc}")
        logger.warning(
            "Reasoning embedding failed for %s: %s", instance_id, exc, exc_info=True
        )
    try:
        embedded_loss_mask = embed_history_loss_mask(history)
        if embedded_loss_mask:
            history["loss_mask_embedded_messages"] = embedded_loss_mask
    except Exception as exc:  # noqa: BLE001 - best-effort normalization
        warnings.append(f"loss-mask embedding failed: {exc}")
        logger.warning(
            "Loss-mask embedding failed for %s: %s", instance_id, exc, exc_info=True
        )
    try:
        restored_stops = attach_stop_sequences_to_history(history)
        if restored_stops:
            history["restored_stop_sequences"] = restored_stops
    except Exception as exc:  # noqa: BLE001 - best-effort normalization
        warnings.append(f"stop-sequence restoration failed: {exc}")
        logger.warning(
            "Stop-sequence restoration failed for %s: %s",
            instance_id,
            exc,
            exc_info=True,
        )
    if streamlined is not None:
        history["streamlined_history"] = os.path.relpath(streamlined_path, output_dir)
        history["streamlined_lite_history"] = os.path.relpath(
            streamlined_lite_path, output_dir
        )
    write_json_atomic(history_path, history)
    if streamlined is not None:
        write_json_atomic(streamlined_path, streamlined)
        write_json_atomic(streamlined_lite_path, build_streamlined_lite(streamlined))
    return FinalizedHistoryPaths(
        history_path=history_path,
        streamlined_history_path=streamlined_path if streamlined is not None else None,
        streamlined_lite_path=streamlined_lite_path
        if streamlined is not None
        else None,
    )


def env_from_setup_commands(commands: list[str] | None) -> dict[str, str]:
    """Convert ``EvalMetadata.env_setup_commands`` exports into harness env vars.

    Task metadata carries shell snippets such as ``export PIP_CACHE_DIR=...``
    and mirror configuration. A blackbox harness runs its own shell, so those
    values are passed through the harness process environment instead of being
    executed inside a long-lived agent-server shell.
    """
    env: dict[str, str] = {}
    pattern = re.compile(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
    for command in commands or []:
        for line in str(command).splitlines():
            match = pattern.match(line)
            if not match:
                continue
            key, raw = match.group(1), match.group(2).strip()
            try:
                parts = shlex.split(raw, posix=True)
            except ValueError:
                env[key] = raw
                continue
            env[key] = parts[0] if parts else ""
    return env


# ---------------------------------------------------------------------------
# rollout manager
# ---------------------------------------------------------------------------


def rollout_bind_host_without_workspace(config: HarnessConfig) -> str:
    """Pick a host interface before the task container exists.

    The explicit ``rollout_bind_host`` wins. Otherwise use the Docker bridge
    gateway, which is resolvable from the restricted sidecar namespace as a
    host address; never fall back to ``0.0.0.0`` for a restricted run because
    that would publish the unauthenticated capture proxy on every interface.
    """
    if config.rollout_bind_host:
        return config.rollout_bind_host
    gateway = docker_network_gateway()
    if gateway:
        return gateway
    raise RolloutManagerError(
        "cannot determine a container-reachable host interface for the "
        "rollout manager; pass --rollout-bind-host"
    )


def rollout_manager_endpoint(host: str, port: int) -> AllowedEndpoint:
    """Build the exact infrastructure exception for a rollout manager."""
    try:
        destination = IPv4Network(f"{host}/32")
    except ValueError as exc:
        raise RolloutManagerError(
            f"rollout manager must bind to an IPv4 address reachable by the "
            f"task container, got {host!r}"
        ) from exc
    return AllowedEndpoint(
        destination=destination,
        protocol="tcp",
        ports=(port,),
        description="harness-rollout-manager",
    )


def annotate_harness_metadata_scope(metadata: Any, output_dir: str) -> None:
    """Mark run metadata as baseline; per-instance provenance is authoritative."""
    details = dict(getattr(metadata, "details", None) or {})
    details["network_policy_scope"] = "per-instance"
    details["network_policy_digest_scope"] = "requested-baseline"
    details["runtime_policy_provenance"] = "output*.jsonl test_result.network_policy"
    metadata.details = details
    path = Path(output_dir) / "metadata.json"
    path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")


def network_policy_provenance(
    policy: WorkspaceNetworkPolicy,
    *,
    rollout_manager_host: str,
    rollout_manager_port: int,
) -> dict[str, Any]:
    """Describe the effective per-instance egress policy for history output.

    The run-level metadata is written before a rollout manager exists, so this
    per-instance record is the authoritative source for the infrastructure
    exception and rendered digest actually used by the container.
    """
    return {
        "mode": policy.mode,
        "policy_digest": (
            policy_digest(render_rules(policy)) if policy.requires_sidecar else None
        ),
        "allowed_endpoint_count": len(policy.allowed_endpoints),
        "infrastructure_endpoints": [
            endpoint.model_dump(mode="json")
            for endpoint in policy.infrastructure_endpoints
        ],
        "rollout_manager": {
            "host": rollout_manager_host,
            "port": rollout_manager_port,
        },
    }


def policy_with_rollout_manager_endpoint(
    policy: WorkspaceNetworkPolicy,
    host: str,
    port: int,
) -> WorkspaceNetworkPolicy:
    """Add the exact rollout-manager endpoint as an infrastructure exception."""
    if not policy.requires_sidecar:
        return policy
    endpoint = rollout_manager_endpoint(host, port)
    return policy.model_copy(
        update={
            "infrastructure_endpoints": (
                *policy.infrastructure_endpoints,
                endpoint,
            )
        }
    )


def prepare_rollout_manager(
    *,
    instance_id: str,
    attempt: int,
    output_dir: str,
    config: HarnessConfig,
    llm: LLM,
    routing_key: str | None = None,
    label: str = "",
) -> tuple[RolloutManager, str]:
    """Start one capture proxy before the restricted task container exists.

    ``routing_key`` is the current rollout's routing key when the caller already
    generated one (the evaluation worker does this per attempt); when omitted, a
    fresh key is generated unless routing keys are disabled via
    ``OH_ROUTING_KEY_ENABLED``.

    Returns ``(manager, host)``. The caller must stop the manager if it cannot
    finish starting the workspace.
    """
    if routing_key is None:
        routing_key = maybe_generate_routing_key()
    upstream_url, upstream_api_key, upstream_model, _harness_model = (
        upstream_credentials(llm, config)
    )
    rollout_dir = os.path.join(output_dir, "rollout")
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(rollout_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    tag = attempt_file_tag(instance_id, attempt, label)
    output_path = os.path.join(rollout_dir, f"{tag}.json")
    log_path = os.path.join(logs_dir, f"{tag}.rollout-manager.log")
    session_id = f"{instance_id}-attempt{attempt}"
    if label:
        session_id = f"{session_id}-{label}"
    bind_host = rollout_bind_host_without_workspace(config)
    manager = RolloutManager(
        RolloutManagerConfig(
            upstream_base_url=upstream_url,
            session_id=session_id,
            output_path=output_path,
            log_path=log_path,
            upstream_api_key=upstream_api_key,
            model=upstream_model,
            metadata={
                "instance_id": instance_id,
                "attempt": attempt,
                "label": label,
                "harness": config.name,
                "harness_version": config.version,
                "upstream_model": upstream_model,
            },
            exclude_request_classes=config.exclude_request_classes,
            request_params=config.request_params,
            routing_key=routing_key,
            log_upstream_requests=config.rollout_log_upstream,
            log_upstream_max_chars=config.rollout_log_upstream_max_chars,
            log_client_requests=config.rollout_log_client_requests,
            log_client_max_chars=config.rollout_log_client_max_chars,
            request_timeout_sec=config.rollout_request_timeout_sec,
            finish_wait_sec=config.rollout_finish_timeout_sec,
            start_timeout_sec=config.rollout_start_timeout_sec,
            host=bind_host,
        )
    )
    manager.start()
    return manager, bind_host


def rollout_bind_host(
    workspace: DockerContainerWorkspace, config: HarnessConfig
) -> str:
    """Interface the proxy binds to, reachable from the task container."""
    if config.rollout_bind_host:
        return config.rollout_bind_host
    if workspace.gateway_ip:
        return workspace.gateway_ip
    # No inspectable bridge: fall back to all interfaces so the container can
    # still reach it (the capture proxy has no auth and must stay local-only).
    logger.warning(
        "Cannot determine the Docker bridge gateway; binding the rollout "
        "manager to all host interfaces"
    )
    return "0.0.0.0"


def _start_rollout_manager(
    *,
    workspace: DockerContainerWorkspace,
    config: HarnessConfig,
    instance_id: str,
    attempt: int,
    label: str = "",
    output_path: str,
    log_path: str,
    upstream_url: str,
    upstream_api_key: str | None,
    upstream_model: str,
    harness_name: str,
    harness_version: str,
) -> RolloutManager:
    bind_host = rollout_bind_host(workspace, config)
    session_id = f"{instance_id}-attempt{attempt}"
    if label:
        session_id = f"{session_id}-{label}"
    metadata = {
        "instance_id": instance_id,
        "attempt": attempt,
        "label": label,
        "harness": harness_name,
        "harness_version": harness_version,
        "upstream_model": upstream_model,
    }
    manager = RolloutManager(
        RolloutManagerConfig(
            upstream_base_url=upstream_url,
            session_id=session_id,
            output_path=output_path,
            log_path=log_path,
            upstream_api_key=upstream_api_key,
            model=upstream_model,
            metadata=metadata,
            exclude_request_classes=config.exclude_request_classes,
            request_params=config.request_params,
            log_upstream_requests=config.rollout_log_upstream,
            log_upstream_max_chars=config.rollout_log_upstream_max_chars,
            log_client_requests=config.rollout_log_client_requests,
            log_client_max_chars=config.rollout_log_client_max_chars,
            request_timeout_sec=config.rollout_request_timeout_sec,
            finish_wait_sec=config.rollout_finish_timeout_sec,
            start_timeout_sec=config.rollout_start_timeout_sec,
            host=bind_host,
        )
    )
    manager.start()
    return manager


def _load_export(path: str, warnings: list[str]) -> dict[str, Any] | None:
    try:
        return load_rollout_export(path)
    except RolloutManagerError as exc:
        message = f"rollout export unavailable: {exc}"
        warnings.append(message)
        logger.warning(message)
        return None


# ---------------------------------------------------------------------------
# repository/patch handling
# ---------------------------------------------------------------------------


def _git(workspace: DockerContainerWorkspace, repo_path: str, command: str) -> Any:
    return workspace.execute_command(
        f"cd {shlex.quote(repo_path)} && {command}", timeout=300
    )


def prepare_repository(
    workspace: DockerContainerWorkspace, repo_path: str, base_commit: str
) -> tuple[str, set[str]]:
    """Reset the checkout to ``base_commit`` and record pre-existing untracked files.

    Returns the resolved commit and the baseline untracked file set.
    """
    # Some task images are owned by another user/root; make git accept the repo.
    workspace.execute_command(
        "git config --global --add safe.directory '*'", timeout=30
    )

    resolved = _git(
        workspace, repo_path, f"git rev-parse {shlex.quote(base_commit)}^{{commit}}"
    )
    if not resolved.ok:
        raise RuntimeError(
            f"Base commit {base_commit} is not present in {repo_path}: "
            f"{(resolved.stderr or resolved.stdout).strip()[:1000]}"
        )
    commit = (resolved.stdout or "").strip()
    reset = _git(workspace, repo_path, f"git reset --hard {shlex.quote(commit)}")
    if not reset.ok:
        raise RuntimeError(
            f"Failed to reset {repo_path} to {commit}: "
            f"{(reset.stderr or reset.stdout).strip()[:1000]}"
        )
    untracked = _git(workspace, repo_path, "git ls-files --others --exclude-standard")
    if not untracked.ok:
        raise RuntimeError(
            f"Failed to list untracked files in {repo_path}: {untracked.stderr}"
        )
    baseline = {
        line.strip() for line in (untracked.stdout or "").splitlines() if line.strip()
    }
    if baseline:
        logger.info(
            "Ignoring %d pre-existing untracked file(s) when extracting the "
            "patch (image build artifacts)",
            len(baseline),
        )
    return commit, baseline


def _untracked_project_memory_paths(
    workspace: DockerContainerWorkspace,
    repo_path: str,
    project_paths: list[str],
) -> set[str]:
    """Return project memory paths that are not tracked in the repository.

    A project-root memory file can already exist as a tracked ``CLAUDE.md`` /
    ``AGENTS.md``. It must not enter the baseline-untracked set: ``git rm
    --cached`` would then turn the memory restoration into a committed deletion
    of that file. Newly created (or pre-existing untracked) memory files still
    need baseline filtering so their installed content never leaks into the
    patch.
    """
    untracked: set[str] = set()
    for path in project_paths:
        relative = os.path.relpath(path, repo_path)
        if relative == os.pardir or relative.startswith(os.pardir + os.sep):
            untracked.add(path)
            continue
        tracked = _git(
            workspace,
            repo_path,
            f"git ls-files --error-unmatch -- {shlex.quote(relative)}",
        )
        if not tracked.ok:
            untracked.add(path)
    return untracked


def collect_patch(
    workspace: DockerContainerWorkspace,
    repo_path: str,
    base_commit: str,
    *,
    baseline_untracked: set[str] | None = None,
) -> str:
    """Stage, commit and diff the working tree against ``base_commit``."""
    add = _git(workspace, repo_path, "git add -A")
    if not add.ok:
        raise RuntimeError(
            f"Failed to stage changes in {repo_path}: {add.stderr.strip()[:1000]}"
        )
    if baseline_untracked:
        # ``git add -A`` stages image build artifacts too. Remove them from the
        # index before committing: the Harbor collect hooks diff ``base..HEAD``
        # independently and would otherwise carry the artifacts into the
        # verifier's patch even though the returned patch is filtered.
        quoted = " ".join(shlex.quote(path) for path in sorted(baseline_untracked))
        remove = _git(
            workspace,
            repo_path,
            f"git rm --cached --quiet --ignore-unmatch -- {quoted}",
        )
        if not remove.ok:
            raise RuntimeError(
                "Failed to unstage pre-existing untracked files: "
                f"{(remove.stderr or remove.stdout).strip()[:1000]}"
            )
    # The harness may have committed already; a failed commit then only means
    # "nothing to commit" and is expected.
    commit = _git(
        workspace,
        repo_path,
        "git -c user.name="
        f"{shlex.quote(GIT_AUTHOR_NAME)} -c user.email={shlex.quote(GIT_AUTHOR_EMAIL)} "
        "commit --no-verify --allow-empty-message -m 'harness patch'",
    )
    if not commit.ok:
        logger.debug("Commit after harness produced nothing: %s", commit.stderr.strip())
    # Hooks/aliases configured by the harness must not alter patch extraction.
    diff = _git(
        workspace,
        repo_path,
        f"git --no-pager diff --no-color --binary {shlex.quote(base_commit)} HEAD",
    )
    if not diff.ok:
        raise RuntimeError(
            f"Failed to extract the git patch: {(diff.stderr or diff.stdout)[:1000]}"
        )
    patch = diff.stdout or ""
    if baseline_untracked and patch:
        filtered = remove_files_from_patch(patch, baseline_untracked)
        if filtered != patch:
            logger.info(
                "Removed pre-existing untracked files from the patch so the "
                "judge's `git apply` does not fail"
            )
        patch = filtered
    return patch


# ---------------------------------------------------------------------------
# judge + history
# ---------------------------------------------------------------------------


def _judge_instance(
    judge: ExecutionBasedJudge | None,
    instance_id: str,
    git_patch: str,
    instance_data: dict[str, Any],
) -> bool | None:
    if judge is None:
        return None
    try:
        result = judge.judge(
            instance_id=instance_id,
            git_patch=git_patch,
            instance_data=instance_data,
        )
    except Exception as exc:  # noqa: BLE001 - a judge crash must not lose the patch
        logger.error("Judge failed for %s: %s", instance_id, exc)
        return None
    logger.info("Judge result for %s: %s", instance_id, result)
    return result


def build_history_payload(
    *,
    request: HarnessRunRequest,
    config: HarnessConfig,
    installed_version: str,
    model: str | None,
    upstream_model: str,
    harness_model: str,
    rollout_export_path: str,
    export: dict[str, Any] | None,
    main_trajectory_payload: dict[str, Any] | None,
    stats: dict[str, Any],
    run_record: dict[str, Any],
    git_patch: str,
    evaluation: bool | None,
    baseline_untracked: set[str],
    warnings: list[str],
) -> dict[str, Any]:
    """History JSON compatible with the other benchmark history dumps."""
    messages = (main_trajectory_payload or {}).get("messages") or []
    # ``tools`` is the OpenAI tool list actually used by the main trajectory
    # (directly usable by trainers); the deduplicated raw variants are kept
    # alongside as ``tool_sets`` for provenance.
    tools = (
        resolve_trajectory_tools(main_trajectory_payload, export)
        if export is not None and main_trajectory_payload is not None
        else []
    )
    tool_sets = collect_tool_sets(export) if export else []
    try:
        rollout_relative = os.path.relpath(rollout_export_path, request.output_dir)
    except ValueError:  # pragma: no cover - different drives on Windows
        rollout_relative = rollout_export_path
    payload: dict[str, Any] = {
        "instance_id": request.instance.id,
        "attempt": request.attempt,
        "label": request.label,
        "harness": config.name,
        "harness_version": config.version,
        "harness_install_version": installed_version,
        "model": model,
        "upstream_model": upstream_model,
        "harness_model": harness_model,
        "temperature": None,
        "top_p": None,
        "instruction": request.instruction,
        "messages": messages,
        "tools": tools,
        "tool_sets": tool_sets,
        "trajectories": (export or {}).get("trajectories") or [],
        "root_trajectory_id": (
            main_trajectory_payload.get("trajectory_id")
            if isinstance(main_trajectory_payload, dict)
            else None
        ),
        "request_log": (export or {}).get("request_log") or [],
        "stats": stats,
        "run": run_record,
        "rollout_export": rollout_relative,
        "repository": {
            "path": request.repo_path,
            "base_commit": request.base_commit,
            "ignored_untracked_files": sorted(baseline_untracked),
        },
        "test_result": {"git_patch": git_patch},
        "warnings": warnings,
    }
    if evaluation is not None:
        payload["evaluation"] = evaluation
    return payload


def _attempts_dir(output_dir: str) -> str:
    return os.path.join(output_dir, ATTEMPTS_DIRNAME)


def history_file_path(output_dir: str, instance_id: str, attempt: int) -> str:
    return os.path.join(
        _attempts_dir(output_dir),
        f"{instance_id}.attempt{attempt}{HISTORY_GZ_SUFFIX}",
    )


def streamlined_history_file_path(
    output_dir: str, instance_id: str, attempt: int
) -> str:
    return os.path.join(
        _attempts_dir(output_dir),
        f"{instance_id}.attempt{attempt}{STREAMLINED_GZ_SUFFIX}",
    )


def streamlined_lite_history_file_path(
    output_dir: str, instance_id: str, attempt: int
) -> str:
    return os.path.join(
        _attempts_dir(output_dir),
        f"{instance_id}.attempt{attempt}{STREAMLINED_LITE_SUFFIX}",
    )


def canonical_streamlined_history_path(output_dir: str, instance_id: str) -> str:
    return os.path.join(output_dir, f"{instance_id}{STREAMLINED_GZ_SUFFIX}")


def canonical_streamlined_lite_history_path(output_dir: str, instance_id: str) -> str:
    return os.path.join(output_dir, f"{instance_id}{STREAMLINED_LITE_SUFFIX}")


def canonical_history_path(output_dir: str, instance_id: str) -> str:
    return os.path.join(output_dir, f"{instance_id}{HISTORY_GZ_SUFFIX}")


def publish_canonical_histories(output_dir: str, output_path: str) -> None:
    """Publish each instance's winning-attempt history under the canonical names.

    Selection rule: the main output is authoritative. For each instance, the
    successful record (no infrastructure ``error``) with the highest numeric
    attempt wins. Error-only instances are a fallback, and use the highest
    numeric error attempt. Error records never override a successful selection.
    A selected successful attempt with no saved history is skipped; publication
    never falls back to an older error attempt merely because its file exists.

    Writes gzipped ``<id>.history.json.gz`` and
    ``<id>.history.streamlined.json.gz`` plus the plain-text
    ``<id>.history.streamlined-lite.json`` companion.
    """
    successful: dict[str, int] = {}
    error_attempts: dict[str, int] = {}
    main_output = os.path.normpath(output_path)
    candidates = [output_path, output_path.replace(".jsonl", "_errors.jsonl")]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        is_main = os.path.normpath(path) == main_output
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                instance_id = row.get("instance_id")
                if not instance_id:
                    continue
                instance_id = str(instance_id)
                try:
                    attempt = int(row.get("attempt") or 1)
                except (TypeError, ValueError):
                    attempt = 1
                if is_main and not row.get("error"):
                    successful[instance_id] = max(
                        attempt, successful.get(instance_id, 0)
                    )
                else:
                    error_attempts[instance_id] = max(
                        attempt, error_attempts.get(instance_id, 0)
                    )

    selected = dict(successful)
    for instance_id, attempt in error_attempts.items():
        selected.setdefault(instance_id, attempt)

    for instance_id, attempt in selected.items():
        source = history_file_path(output_dir, instance_id, attempt)
        if not os.path.isfile(source):
            logger.warning(
                "Selected attempt %d for %s has no saved history; skipping "
                "canonical publication",
                attempt,
                instance_id,
            )
            continue
        try:
            payload = read_json(source)
        except (OSError, ValueError) as exc:  # pragma: no cover - best effort
            logger.warning("Failed to publish history for %s: %s", instance_id, exc)
            continue
        try:
            embed_history_reasoning(payload)
            embed_history_loss_mask(payload)
            restored_stops = attach_stop_sequences_to_history(payload)
            if restored_stops:
                payload["restored_stop_sequences"] = restored_stops
            streamlined = streamline_history(payload)
        except Exception as exc:  # noqa: BLE001 - publish raw history regardless
            logger.warning(
                "Failed to streamline canonical history for %s: %s", instance_id, exc
            )
            streamlined = None
        canonical_streamlined = canonical_streamlined_history_path(
            output_dir, instance_id
        )
        canonical_lite = canonical_streamlined_lite_history_path(
            output_dir, instance_id
        )
        if streamlined is not None:
            # The canonical payload is loaded from an already-finalized attempt,
            # so stop sequences were attached before this pass; keep the count
            # visible in the streamlined summary.
            if not streamlined["streamlined"].get(
                "restored_stop_sequences"
            ) and payload.get("restored_stop_sequences"):
                streamlined["streamlined"]["restored_stop_sequences"] = payload[
                    "restored_stop_sequences"
                ]
            payload["streamlined_history"] = os.path.relpath(
                canonical_streamlined, output_dir
            )
            payload["streamlined_lite_history"] = os.path.relpath(
                canonical_lite, output_dir
            )
        try:
            write_json_atomic(canonical_history_path(output_dir, instance_id), payload)
            if streamlined is not None:
                write_json_atomic(canonical_streamlined, streamlined)
                write_json_atomic(canonical_lite, build_streamlined_lite(streamlined))
        except OSError as exc:  # pragma: no cover - best effort
            logger.warning(
                "Failed to write canonical history for %s: %s", instance_id, exc
            )
