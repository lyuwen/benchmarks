"""Local Docker workspace adapter for Harbor tasks.

Harbor's Docker environment starts the task image through ``docker compose`` and
runs commands with ``docker compose exec``.  This adapter keeps the same
execution semantics but starts the container directly so it can inject the
OpenHands agent server (via the ``openhands-agent-plugin`` volume pattern used
by :class:`~openhands.workspace.FlexWorkspace`) while preserving Harbor's
container settings.

The class owns the full lifecycle of two containers:

* the *agent server* container: the task image with the plugin volume mounted
  and an overridden entrypoint running ``openhands.agent_server``;
* a *plugin data* container whose volumes supply the self-contained agent
  server Python environment.

It exposes two execution paths:

* :meth:`execute_command`, inherited from :class:`RemoteWorkspace`, which talks
  to the in-container agent server (used by the agent harness);
* :meth:`docker_exec`, which runs a command directly with ``docker exec`` using
  Harbor's effective working directory, environment, and user (used for the
  verifier, healthcheck, and artifact collection).

Pinned reference: Harbor v0.9.0 ``environments/docker/docker.py``.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field, PrivateAttr

from benchmarks.harbor.task import HealthcheckConfig
from openhands.sdk.logger import get_logger
from openhands.workspace import DockerWorkspace
from openhands.workspace.docker.workspace import ContainerLaunchSpec


logger = get_logger(__name__)

AGENT_SERVER_PORT = 8000
_AGENT_SERVER_PYTHON = "/agent-server/.venv/bin/python"
_AGENT_SERVER_BIN = "/agent-server/bin"
_AGENT_SERVER_LIB = "/agent-server/lib"
_DEFAULT_SYSTEM_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_LOG_DIRS = ("/logs/agent", "/logs/verifier", "/logs/artifacts")
# Keep the agent-server's persisted conversations/bash events out of the task
# filesystem (Harbor tasks may use /workspace for their own files).  These are
# the OH_* environment variables the agent server's config reads.
CONVERSATIONS_DIR = "/tmp/harbor/conversations"
BASH_EVENTS_DIR = "/tmp/harbor/bash_events"


def container_cpu_limit() -> int | None:
    """Return the optional ``HARBOR_MAX_CONTAINER_CPUS`` host CPU cap.

    Large benchmark nodes and local workstations differ in available CPUs.  A
    task may request more CPUs than the Docker daemon exposes (for example
    ``[environment].cpus = 8`` on a 4-CPU node), which makes ``docker run
    --cpus`` fail before the trial can start.  Setting this variable clamps the
    container limit without rewriting the task specification or its fingerprint.
    """
    raw = os.getenv("HARBOR_MAX_CONTAINER_CPUS", "").strip()
    if not raw:
        return None
    try:
        limit = int(raw)
    except ValueError:
        logger.warning(
            "Ignoring invalid HARBOR_MAX_CONTAINER_CPUS=%r (expected an integer)",
            raw,
        )
        return None
    return limit if limit > 0 else None


def cap_container_cpus(cpus: int | None) -> int | None:
    """Clamp a task CPU request to ``HARBOR_MAX_CONTAINER_CPUS`` when set."""
    if not cpus:
        return cpus
    limit = container_cpu_limit()
    if limit is not None and cpus > limit:
        logger.warning(
            "Capping container CPUs from %d to %d (HARBOR_MAX_CONTAINER_CPUS)",
            cpus,
            limit,
        )
        return limit
    return cpus


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without Docker)
# ---------------------------------------------------------------------------


def has_registry_host(image_reference: str) -> bool:
    """True when the reference already carries a registry host component.

    Docker's rule: the first ``/``-separated component is a registry host when
    it contains ``.`` or ``:`` or equals ``localhost``.
    """
    head, separator, _ = image_reference.partition("/")
    if not separator:
        return False
    return "." in head or ":" in head or head == "localhost"


def split_image_reference(reference: str) -> tuple[str | None, list[str], str]:
    """Split an image reference into ``(registry, path_parts, suffix)``.

    ``suffix`` is the ``:tag`` / ``@digest`` portion (``""`` when absent).  The
    registry is detected with Docker's rule: the first component is a registry
    host when it contains ``.``/``:`` or equals ``localhost``.
    """
    if "@" in reference:
        name, _, digest = reference.partition("@")
        suffix = f"@{digest}"
    else:
        slash = reference.rfind("/")
        colon = reference.rfind(":")
        if colon > slash:
            name, suffix = reference[:colon], reference[colon:]
        else:
            name, suffix = reference, ""
    parts = [part for part in name.split("/") if part]
    registry: str | None = None
    if len(parts) >= 2 and (
        "." in parts[0] or ":" in parts[0] or parts[0] == "localhost"
    ):
        registry = parts[0]
        parts = parts[1:]
    return registry, parts, suffix


def _join_image_name(*parts: str) -> str:
    name = "/".join(part for part in parts if part)
    if not name:
        raise ValueError("Empty docker image reference")
    # Repository names must be lowercase; tags/digests are preserved verbatim.
    return name.lower()


def rewrite_image_reference(image_reference: str, prefix: str | None) -> str:
    """Rewrite an image reference against a runtime registry/namespace prefix.

    ``--docker-image-prefix`` selects where images are pulled from.  The rewrite
    swaps the registry (and, when the prefix includes one, the namespace)
    instead of blindly prepending, so already-qualified references such as
    ``public.ecr.aws/d3j8x8q7/swe-bench-202605:tag`` can be served from a
    mirror:

    * no prefix: the reference is returned with a lowercased name;
    * prefix = ``registry``: the registry host is swapped, the namespace path is
      kept (``<registry>/d3j8x8q7/swe-bench-202605:tag``); for bare references
      the host is prepended;
    * prefix = ``registry/namespace``: registry + namespace are replaced and the
      repository name (last path component) is kept
      (``<registry>/<namespace>/swe-bench-202605:tag``).

    Tags and digests are preserved exactly (tag case included).  The prefix is
    never hard-coded; it is supplied at runtime via ``--docker-image-prefix``.
    """
    reference = image_reference.strip()
    if not reference:
        raise ValueError("Empty docker image reference")
    registry, path_parts, suffix = split_image_reference(reference)
    if not path_parts:
        raise ValueError(f"Invalid docker image reference: {reference!r}")

    prefix = (prefix or "").strip().strip("/")
    prefix_parts = [part for part in prefix.split("/") if part] if prefix else []

    if not prefix_parts:
        if registry is not None:
            name = _join_image_name(registry, *path_parts)
        else:
            name = _join_image_name(*path_parts)
        return f"{name}{suffix}"

    prefix_host = prefix_parts[0]
    prefix_namespace = prefix_parts[1:]
    if prefix_namespace:
        # The prefix names both the host and the namespace: keep only the repo.
        name = _join_image_name(prefix_host, *prefix_namespace, path_parts[-1])
    else:
        # Host-only prefix: swap the registry host and keep the namespace path.
        name = _join_image_name(prefix_host, *path_parts)
    return f"{name}{suffix}"


def resolve_image_reference(image_reference: str, prefix: str | None) -> str:
    """Backwards-compatible alias for :func:`rewrite_image_reference`."""
    return rewrite_image_reference(image_reference, prefix)


def resolve_effective_workdir(
    config_workdir: str | None, image_workdir: str | None
) -> str:
    """Resolve Harbor's effective command cwd.

    Explicit ``[environment].workdir`` wins, then the image's ``WORKDIR`` (the
    container default), then ``/`` (Docker's default when no WORKDIR is set).
    """
    for candidate in (config_workdir, image_workdir):
        if candidate and candidate.strip():
            normalized = candidate.strip()
            return normalized if normalized.startswith("/") else f"/{normalized}"
    return "/"


def docker_run_flags(
    *,
    name: str,
    plugin_container_name: str,
    host_port: int,
    platform: str,
    env: dict[str, str],
    cpus: int | None,
    memory_mb: int | None,
    memory_limit: str | None,
) -> list[str]:
    """Build the ``docker run`` flags shared by every Harbor agent container."""
    flags: list[str] = [
        "-d",
        "--rm",
        "--name",
        name,
        "--platform",
        platform,
        "--volumes-from",
        plugin_container_name,
    ]
    for key, value in env.items():
        flags += ["-e", f"{key}={value}"]
    flags += ["-p", f"{host_port}:{AGENT_SERVER_PORT}"]
    cpus = cap_container_cpus(cpus)
    if cpus:
        flags += ["--cpus", str(cpus)]
    if memory_mb:
        flags += ["--memory", f"{memory_mb}m"]
    elif memory_limit:
        flags += ["--memory", memory_limit]
    # The agent server must start inside the image root; tool commands get the
    # task's effective working directory through RemoteWorkspace.working_dir.
    flags += ["-w", "/"]
    return flags


@dataclass(frozen=True)
class ExecOutcome:
    """Result of a direct ``docker exec`` command."""

    command: str
    exit_code: int | None
    stdout: str
    stderr: str
    duration_sec: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


def build_agent_server_env(
    base_path: str,
    variant_paths: tuple[str | None, str | None],
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Compose the environment for the injected agent server.

    Mirrors FlexWorkspace: prepend the plugin's ``bin``/``lib`` (or the detected
    glibc variant) to the base image's ``PATH`` and ``LD_LIBRARY_PATH``.
    """
    variant_bin, variant_lib = variant_paths
    path_parts = [variant_bin or _AGENT_SERVER_BIN]
    if variant_bin:
        path_parts.append(_AGENT_SERVER_BIN)
    path_parts.append(base_path)
    lib_parts = [variant_lib or _AGENT_SERVER_LIB]
    if variant_lib:
        lib_parts.append(_AGENT_SERVER_LIB)
    env = {
        "PATH": ":".join(path_parts),
        "LD_LIBRARY_PATH": ":".join(lib_parts),
        "UV_PYTHON_INSTALL_DIR": "/agent-server/uv-managed-python",
    }
    if extra_env:
        env.update(extra_env)
    return env


def _sanitize_name_suffix(value: str) -> str:
    sanitized = "".join(
        char if char.isalnum() or char in "._-" else "-" for char in value.lower()
    )
    return sanitized[:32] or "container"


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------


class HarborDockerWorkspace(DockerWorkspace):
    """Egress-aware local Docker workspace for a Harbor task environment.

    This subclasses the SDK :class:`DockerWorkspace` instead of re-implementing
    the container launch, so Harbor's agent phase goes through exactly the same
    network boundary and container lifecycle as the other benchmarks:
    ``network_policy`` decides whether an nftables egress sidecar is started
    (``no-network`` / allowlist modes) or the container keeps public
    networking.  Harbor-specific launch details arrive through
    ``_prepare_launch`` (agent-plugin volume, glibc-matched server env, task
    env, cpus) and post-start steps (log dirs, environment upload, healthcheck).

    Direct ``docker exec`` helpers are used for telemetry that must not go
    through the agent server: the verifier, healthcheck, collect hooks, and
    artifact/file transfer.
    """

    base_image: str = Field(description="Resolved task image reference.")
    agent_plugin_image: str = Field(
        default="openhands/agent-plugin",
        description="Image providing the /agent-server volume (glibc).",
    )
    agent_plugin_image_musl: str | None = Field(
        default=None,
        description=(
            "Optional musl agent-plugin image used when the task image uses "
            "musl libc (Alpine). The glibc plugin's interpreter cannot run there."
        ),
    )
    task_env: dict[str, str] = Field(
        default_factory=dict,
        description="Resolved [environment].env variables injected into the container.",
    )
    cpus: int | None = Field(default=None, description="CPU limit for the container.")
    memory_mb: int | None = Field(
        default=None, description="Memory limit in MiB from [environment].memory_mb."
    )
    extra_hosts: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Hostname → IP mappings added via --add-host (egress sidecar modes "
            "drop Docker's embedded DNS, so allowlisted hostnames must be pinned)."
        ),
    )
    healthcheck: HealthcheckConfig | None = Field(default=None)
    upload_environment_dir: str | None = Field(
        default=None,
        description=(
            "Local environment/ directory to copy into the working directory "
            "after startup (Harbor's prebuilt-image post-start upload)."
        ),
    )
    image_pull_timeout_sec: float = Field(default=1800.0)
    startup_timeout_sec: float = Field(
        default_factory=lambda: float(
            os.getenv("HARBOR_WORKSPACE_STARTUP_TIMEOUT", "180")
        ),
        description=(
            "Timeout for the injected agent server to become healthy "
            "(HARBOR_WORKSPACE_STARTUP_TIMEOUT)."
        ),
    )

    _plugin_container_name: str | None = PrivateAttr(default=None)
    _musl_plugin_active: bool = PrivateAttr(default=False)
    _image_digest_value: str | None = PrivateAttr(default=None)
    _started_at: float = PrivateAttr(default=0.0)

    # -- DockerWorkspace hooks -------------------------------------------

    def get_image(self) -> str:
        ensure_local_image(
            self.base_image,
            platform=self.platform,
            timeout_sec=self.image_pull_timeout_sec,
        )
        self._image_digest_value = read_local_digest(self.base_image)
        return self.base_image

    def _detect_task_libc(self, image: str) -> tuple[str, float | None]:
        """Classify the task image's libc and, for glibc, its version."""
        proc = self._run_docker(
            [
                "run",
                "--rm",
                "--platform",
                self.platform,
                "--entrypoint",
                "",
                image,
                "ldd",
                "--version",
            ],
            timeout=120,
        )
        text = f"{proc.stdout}\n{proc.stderr}".lower()
        if "musl" in text:
            return "musl", None
        if proc.returncode == 0:
            import re

            match = re.search(r"(\d+)\.(\d+)", proc.stdout)
            if match:
                return "glibc", float(f"{match.group(1)}.{match.group(2)}")
            return "glibc", None
        return "unknown", None

    def _prepare_launch(self, image: str) -> ContainerLaunchSpec:
        from openhands.workspace.docker.flex_workspace import (
            _get_base_image_path,
            _select_variant,
        )

        libc, glibc_version = self._detect_task_libc(image)
        if libc == "musl":
            if not self.agent_plugin_image_musl:
                raise RuntimeError(
                    "task image uses musl libc (e.g. Alpine), which the glibc "
                    "agent-plugin cannot run. Pass --agent-plugin-image-musl "
                    "with a musl agent-plugin image (see "
                    "benchmarks/harbor/docker/Dockerfile.agent-plugin-musl)."
                )
            plugin_image = self.agent_plugin_image_musl
            variant = None
            self._musl_plugin_active = True
            logger.info("Using musl agent-plugin for image %s", image)
        else:
            plugin_image = self.agent_plugin_image
            variant = _select_variant(glibc_version)
            self._musl_plugin_active = False

        plugin_name = f"harbor-plugin-{uuid.uuid4().hex[:12]}"
        created = self._run_docker(
            ["create", "--name", plugin_name, plugin_image, "true"],
            timeout=600,
        )
        if created.returncode != 0:
            raise RuntimeError(
                "Failed to create the agent-plugin data container: "
                f"{created.stderr.strip()[:2000]}"
            )
        self._plugin_container_name = plugin_name
        try:
            variant_paths = (
                (
                    f"/agent-server/variants/{variant}/bin",
                    f"/agent-server/variants/{variant}/lib",
                )
                if variant
                else (None, None)
            )
            if variant:
                logger.info("Using glibc variant %r for image %s", variant, image)
            env = build_agent_server_env(
                _get_base_image_path(image),
                variant_paths,
                extra_env={
                    "OH_CONVERSATIONS_PATH": CONVERSATIONS_DIR,
                    "OH_BASH_EVENTS_DIR": BASH_EVENTS_DIR,
                    **self.task_env,
                },
            )
        except BaseException:
            self._release_launch_artifacts()
            raise

        extra_flags = ["--volumes-from", plugin_name]
        for key, value in env.items():
            extra_flags += ["-e", f"{key}={value}"]
        effective_cpus = cap_container_cpus(self.cpus)
        if effective_cpus:
            extra_flags += ["--cpus", str(effective_cpus)]
        # The agent server runs from the image root; tool commands use the
        # Harbor-effective working directory through RemoteWorkspace.
        extra_flags += ["-w", "/"]
        return ContainerLaunchSpec(
            extra_flags=extra_flags,
            entrypoint=[_AGENT_SERVER_PYTHON],
            command=[
                "-E",
                "-m",
                "openhands.agent_server",
                "--host",
                "0.0.0.0",
                "--port",
                str(AGENT_SERVER_PORT),
            ],
        )

    def _release_launch_artifacts(self) -> None:
        plugin_name = self._plugin_container_name
        self._plugin_container_name = None
        if plugin_name:
            logger.info("Removing plugin data container: %s", plugin_name)
            self._run_docker(["rm", "-f", plugin_name], timeout=60)

    def model_post_init(self, context: Any) -> None:
        self._started_at = time.monotonic()
        if self.memory_mb:
            object.__setattr__(self, "memory_limit", f"{self.memory_mb}m")
        super().model_post_init(context)
        try:
            self._prepare_container_layout()
            self._append_extra_hosts()
            if self.upload_environment_dir is not None:
                self.upload_dir(self.upload_environment_dir, self.working_dir)
            if self.healthcheck is not None:
                self.run_healthcheck(self.healthcheck)
        except BaseException:
            self.cleanup()
            raise

    @property
    def musl_plugin_active(self) -> bool:
        """Whether this workspace is running on the musl agent-plugin volume."""
        return self._musl_plugin_active

    def _wait_for_health(self, timeout: float = 120.0) -> None:
        super()._wait_for_health(
            timeout=self.startup_timeout_sec if timeout == 120.0 else timeout
        )

    def _run_docker(
        self,
        args: list[str],
        *,
        timeout: float | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        logger.debug("$ docker %s", " ".join(args))
        try:
            completed = subprocess.run(
                ["docker", *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            if check:
                raise RuntimeError(
                    f"docker {' '.join(args)} timed out after {timeout}s"
                ) from exc
            completed = subprocess.CompletedProcess(
                ["docker", *args], returncode=124, stdout="", stderr=str(exc)
            )
        if check and completed.returncode != 0:
            raise RuntimeError(
                f"docker {' '.join(args)} failed (exit {completed.returncode}): "
                f"{completed.stderr.strip()[:2000]}"
            )
        return completed

    def docker_exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | int | None = None,
        timeout: float | None = None,
        kill_pattern: str | None = None,
    ) -> ExecOutcome:
        """Run ``command`` with ``docker exec`` inside the task container."""
        if not self._container_id:
            raise RuntimeError("Harbor workspace is not running")
        args = ["exec"]
        if cwd:
            args += ["-w", cwd]
        for key, value in (env or {}).items():
            args += ["-e", f"{key}={value}"]
        if user is not None:
            args += ["-u", str(user)]
        args += [self._container_id, "bash", "-c", command]

        started = time.monotonic()
        timed_out = False
        try:
            completed = subprocess.run(
                ["docker", *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            stdout, stderr, exit_code = (
                completed.stdout,
                completed.stderr,
                completed.returncode,
            )
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = _as_text(exc.stdout)
            stderr = _as_text(exc.stderr)
            exit_code = None
            stderr += f"\n[docker exec timed out after {timeout}s]"
            if kill_pattern:
                self._kill_matching_processes(kill_pattern)
        duration = time.monotonic() - started
        return ExecOutcome(
            command=command,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_sec=duration,
            timed_out=timed_out,
        )

    def _kill_matching_processes(self, pattern: str) -> None:
        """Best-effort kill of timed-out verifier processes in the container."""
        if not self._container_id:
            return
        try:
            subprocess.run(
                [
                    "docker",
                    "exec",
                    "-u",
                    "root",
                    self._container_id,
                    "pkill",
                    "-9",
                    "-f",
                    pattern,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            logger.debug("Failed to kill timed-out process %r", pattern)

    def run_healthcheck(self, healthcheck: HealthcheckConfig) -> None:
        """Run Harbor's post-start healthcheck/one-time-setup command."""
        started = time.monotonic()
        failures = 0
        while True:
            outcome = self.docker_exec(
                healthcheck.command, user="root", timeout=healthcheck.timeout_sec
            )
            if outcome.ok:
                logger.info(
                    "Healthcheck passed after %.1fs",
                    time.monotonic() - started,
                )
                return
            elapsed = time.monotonic() - started
            if elapsed >= healthcheck.start_period_sec:
                failures += 1
                logger.warning(
                    "Healthcheck failed (%d/%d): exit=%s stderr=%s",
                    failures,
                    healthcheck.retries,
                    outcome.exit_code,
                    outcome.stderr.strip()[:500],
                )
                if failures >= healthcheck.retries:
                    raise RuntimeError(
                        "Harbor environment healthcheck failed after "
                        f"{failures} consecutive failure(s): "
                        f"{outcome.stderr.strip()[:2000]}"
                    )
            interval = (
                healthcheck.start_interval_sec
                if elapsed < healthcheck.start_period_sec
                else healthcheck.interval_sec
            )
            time.sleep(max(0.0, interval))

    # -- file transfer -----------------------------------------------------

    def _append_extra_hosts(self) -> None:
        """Pin allowlisted hostnames in the running container's /etc/hosts.

        Docker rejects ``--add-host`` together with the sidecar's
        ``--network container:`` mode, and sidecar policies drop Docker's
        embedded DNS, so the mapping is appended after start instead. The
        agent server resolves lazily, so the entry is in place before the
        agent phase.
        """
        for hostname, address in self.extra_hosts.items():
            entry = shlex.quote(f"{address} {hostname}")
            outcome = self.docker_exec(
                f"echo {entry} >> /etc/hosts", user="root", timeout=60
            )
            if not outcome.ok:
                raise RuntimeError(
                    f"Failed to pin {hostname} -> {address} in /etc/hosts: "
                    f"{outcome.stderr[:1000]}"
                )

    def _prepare_container_layout(self) -> None:
        dirs = " ".join(shlex.quote(path) for path in _LOG_DIRS)
        outcome = self.docker_exec(
            f"mkdir -p {dirs} && chmod -R 777 /logs", user="root", timeout=60
        )
        if not outcome.ok:
            raise RuntimeError(
                "Failed to prepare /logs directories in the container: "
                f"{outcome.stderr.strip()[:2000]}"
            )

    def _chown_to_host_user(self, remote_path: str) -> None:
        if not self._container_id or not hasattr(os, "getuid"):
            return
        quoted = shlex.quote(remote_path)
        self.docker_exec(
            f"chown -R {os.getuid()}:{os.getgid()} {quoted}",
            user="root",
            timeout=120,
        )

    def upload_dir(self, source_dir: str | Path, target_dir: str) -> None:
        if not self._container_id:
            raise RuntimeError("Harbor workspace is not running")
        quoted = shlex.quote(target_dir)
        mkdir = self.docker_exec(f"mkdir -p {quoted}", user="root", timeout=60)
        if not mkdir.ok:
            raise RuntimeError(
                f"Failed to create {target_dir} in container: {mkdir.stderr.strip()}"
            )
        completed = self._run_docker(
            ["cp", f"{source_dir}/.", f"{self._container_id}:{target_dir}"],
            timeout=600,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"docker cp {source_dir} -> {target_dir} failed: "
                f"{completed.stderr.strip()[:2000]}"
            )

    def upload_file(self, source_path: str | Path, target_path: str) -> None:
        if not self._container_id:
            raise RuntimeError("Harbor workspace is not running")
        completed = self._run_docker(
            ["cp", str(source_path), f"{self._container_id}:{target_path}"],
            timeout=600,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"docker cp {source_path} -> {target_path} failed: "
                f"{completed.stderr.strip()[:2000]}"
            )

    def download_dir(self, source_dir: str, target_dir: str | Path) -> None:
        if not self._container_id:
            raise RuntimeError("Harbor workspace is not running")
        self._chown_to_host_user(source_dir)
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)
        completed = self._run_docker(
            ["cp", f"{self._container_id}:{source_dir}/.", str(target)],
            timeout=600,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"docker cp {source_dir} -> {target_dir} failed: "
                f"{completed.stderr.strip()[:2000]}"
            )

    def download_file(self, source_path: str, target_path: str | Path) -> None:
        if not self._container_id:
            raise RuntimeError("Harbor workspace is not running")
        self._chown_to_host_user(source_path)
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        completed = self._run_docker(
            ["cp", f"{self._container_id}:{source_path}", str(target)],
            timeout=600,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"docker cp {source_path} -> {target_path} failed: "
                f"{completed.stderr.strip()[:2000]}"
            )

    def download_dir_with_exclusions(
        self,
        source_dir: str,
        target_dir: str | Path,
        exclude: list[str],
    ) -> None:
        """Download a directory applying Harbor's ``tar --exclude`` semantics."""
        if not self._container_id:
            raise RuntimeError("Harbor workspace is not running")
        remote_tar = f"/tmp/harbor-artifact-{uuid.uuid4().hex[:8]}.tar.gz"
        exclude_flags = " ".join(
            f"--exclude={shlex.quote(pattern)}" for pattern in exclude
        )
        quoted_source = shlex.quote(source_dir)
        outcome = self.docker_exec(
            f"tar -czf {remote_tar} -C {quoted_source} {exclude_flags} .",
            user="root",
            timeout=600,
        )
        if not outcome.ok:
            raise RuntimeError(
                f"Failed to archive {source_dir} with exclusions: "
                f"{outcome.stderr.strip()[:2000]}"
            )
        local_tar = Path(target_dir).parent / f"{Path(remote_tar).name}"
        local_tar.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.download_file(remote_tar, local_tar)
            target = Path(target_dir)
            target.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_tar, "r:gz") as archive:
                for member in archive.getmembers():
                    member_path = Path(member.name)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        continue
                    archive.extract(member, path=target)
        finally:
            local_tar.unlink(missing_ok=True)
            self.docker_exec(
                f"rm -f {shlex.quote(remote_tar)}", user="root", timeout=60
            )

    def is_dir(self, remote_path: str) -> bool:
        outcome = self.docker_exec(
            f"test -d {shlex.quote(remote_path)}", user="root", timeout=60
        )
        return outcome.exit_code == 0

    def path_exists(self, remote_path: str) -> bool:
        outcome = self.docker_exec(
            f"test -e {shlex.quote(remote_path)}", user="root", timeout=60
        )
        return outcome.exit_code == 0

    @property
    def image_digest(self) -> str | None:
        return self._image_digest_value

    @property
    def container_id(self) -> str | None:
        return self._container_id

    @property
    def startup_duration_sec(self) -> float:
        return max(0.0, time.monotonic() - self._started_at)

    @property
    def conversations_dir(self) -> str:
        return CONVERSATIONS_DIR


def _as_text(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def ensure_local_image(
    image_reference: str,
    *,
    platform: str = "linux/amd64",
    timeout_sec: float = 1800.0,
) -> None:
    """Pull an image if it is not present locally.

    Harbor's compose ``up`` pulls a missing prebuilt image; the adapter needs
    the image *before* container start to read its ``WORKDIR`` (the effective
    working directory when the task does not set one).
    """
    inspect = subprocess.run(
        ["docker", "image", "inspect", image_reference],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if inspect.returncode == 0:
        return
    logger.info("Pulling task image %s", image_reference)
    try:
        pull = subprocess.run(
            ["docker", "pull", "--platform", platform, image_reference],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Pulling task image {image_reference} timed out after {timeout_sec}s"
        ) from exc
    if pull.returncode != 0:
        raise RuntimeError(
            f"Failed to pull task image {image_reference}: {pull.stderr.strip()[:2000]}"
        )


def read_local_digest(image_reference: str) -> str | None:
    """Return the local image digest/id for provenance, if the image exists."""
    try:
        completed = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}",
                image_reference,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


__all__ = [
    "AGENT_SERVER_PORT",
    "BASH_EVENTS_DIR",
    "CONVERSATIONS_DIR",
    "cap_container_cpus",
    "container_cpu_limit",
    "ensure_local_image",
    "ExecOutcome",
    "HarborDockerWorkspace",
    "build_agent_server_env",
    "docker_run_flags",
    "has_registry_host",
    "read_local_digest",
    "resolve_effective_workdir",
    "resolve_image_reference",
    "rewrite_image_reference",
    "split_image_reference",
]
