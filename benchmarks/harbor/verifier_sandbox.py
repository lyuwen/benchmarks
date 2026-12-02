"""Separate verifier sandboxes for Harbor tasks.

Harbor's ``separate`` verifier mode runs verification in a **fresh container**
that is not the agent's container.  The verifier is driven entirely through
``docker exec`` / ``docker cp`` and bind-mounted log directories, so it needs no
agent server, no plugin volume, and no host<->container network channel:

* a verifier image built from ``tests/Dockerfile`` (tests baked in), a prebuilt
  ``[verifier.environment].docker_image``, or a copy of the task image (tests
  uploaded at run time);
* ``/logs/verifier`` and ``/logs/artifacts`` are bind-mounted from the host, so
  the declared artifacts produced by the agent (e.g. a DeepSWE ``model.patch``)
  are visible to the verifier and its logs/rewards land directly on the host;
* the container may run with ``--network none`` because the verifier does not
  call an LLM or the agent server.  Only image build/pull needs host network.

This module is intentionally independent of the agent workspace so the separate
verifier path does not depend on agent-egress support.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from benchmarks.harbor.task import HarborTask
from benchmarks.harbor.workspace import (
    ExecOutcome,
    ensure_local_image,
    read_local_digest,
    resolve_image_reference,
)
from openhands.sdk.logger import get_logger


logger = get_logger(__name__)

DEFAULT_PLATFORM = "linux/amd64"
VERIFIER_DIR = "/logs/verifier"
ARTIFACTS_DIR = "/logs/artifacts"
TESTS_DIR = "/tests"
_SAFE_IMAGE_PART = re.compile(r"[^a-z0-9._-]+")


def _safe_image_name(task_id: str) -> str:
    safe = _SAFE_IMAGE_PART.sub("-", task_id.lower()).strip("-.")
    return (safe or "task")[:100]


def _run_docker(
    args: list[str],
    *,
    timeout: float | None = None,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a host-side ``docker`` command, capturing text output."""
    logger.debug("$ docker %s", " ".join(args))
    try:
        return subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            input=stdin_text,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            ["docker", *args], returncode=124, stdout="", stderr=str(exc)
        )


def image_workdir(image_reference: str) -> str | None:
    """Return the image's configured ``WORKDIR`` (``None`` when unset)."""
    completed = _run_docker(
        [
            "image",
            "inspect",
            "--format",
            "{{.Config.WorkingDir}}",
            image_reference,
        ],
        timeout=60,
    )
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip()
    return value or None


# ---------------------------------------------------------------------------
# Verifier image resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifierImage:
    """The image a separate verifier container runs, plus provenance."""

    reference: str
    built: bool
    digest: str | None
    baked_tests: bool


def rewrite_dockerfile_from(text: str, original: str, resolved: str) -> str:
    """Rewrite a Dockerfile's first ``FROM <original>`` to ``resolved``.

    Used when ``--docker-image-prefix`` redirects the task image to a mirror:
    the verifier image is built ``FROM`` the same base, so its ``FROM`` must be
    redirected too.  Only an exact-match ``FROM`` line is rewritten; unknown or
    parameterised ``FROM`` lines are left untouched.
    """
    pattern = re.compile(
        r"^(\s*FROM\s+)" + re.escape(original) + r"(\s*(?:AS\s+\S+)?\s*)$",
        re.IGNORECASE | re.MULTILINE,
    )
    rewritten, count = pattern.subn(rf"\g<1>{resolved}\g<2>", text, count=1)
    return rewritten if count else text


def _write_build_log(trial_dir: str | Path | None, text: str) -> None:
    if trial_dir is None:
        return
    try:
        path = Path(trial_dir) / "verifier-image-build.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:  # pragma: no cover - diagnostics only
        logger.debug("Failed to write verifier image build log", exc_info=True)


def resolve_verifier_image(
    task: HarborTask,
    *,
    agent_image: str,
    docker_image_prefix: str | None = None,
    platform: str = DEFAULT_PLATFORM,
    trial_dir: str | Path | None = None,
) -> VerifierImage:
    """Select/build the image for a separate verifier container.

    Precedence mirrors Harbor: an explicit
    ``[verifier.environment].docker_image`` wins; otherwise a
    ``tests/Dockerfile`` is built with ``tests/`` as the build context (tests
    baked into the image); otherwise a fresh copy of the task image is used and
    ``tests/`` is uploaded at verification time.
    """
    verifier_config = task.config.verifier
    verifier_environment = verifier_config.environment
    build_timeout = (
        verifier_environment.build_timeout_sec
        if verifier_environment is not None
        else task.config.environment.build_timeout_sec
    )

    if verifier_environment is not None and verifier_environment.docker_image:
        reference = resolve_image_reference(
            verifier_environment.docker_image, docker_image_prefix
        )
        ensure_local_image(reference, platform=platform, timeout_sec=build_timeout)
        return VerifierImage(
            reference=reference,
            built=False,
            digest=read_local_digest(reference),
            baked_tests=True,
        )

    dockerfile = task.tests_dir / "Dockerfile"
    if dockerfile.is_file():
        reference = (
            f"harbor-verifier/{_safe_image_name(task.id)}:{task.fingerprint[:12]}"
        )
        dockerfile_text = dockerfile.read_text(encoding="utf-8")
        original_image = task.config.environment.docker_image
        if original_image:
            resolved_agent_image = resolve_image_reference(
                original_image, docker_image_prefix
            )
            dockerfile_text = rewrite_dockerfile_from(
                dockerfile_text, original_image, resolved_agent_image
            )
        logger.info("Building verifier image %s from %s", reference, dockerfile)
        completed = _run_docker(
            [
                "build",
                "--platform",
                platform,
                "-f",
                "-",
                "-t",
                reference,
                str(task.tests_dir),
            ],
            timeout=build_timeout,
            stdin_text=dockerfile_text,
        )
        build_log = completed.stdout + completed.stderr
        _write_build_log(trial_dir, build_log)
        if completed.returncode != 0:
            raise RuntimeError(
                f"Building verifier image for {task.id!r} failed "
                f"(exit {completed.returncode}): {completed.stderr.strip()[-4000:]}"
            )
        return VerifierImage(
            reference=reference,
            built=True,
            digest=read_local_digest(reference),
            baked_tests=True,
        )

    # No dedicated verifier image: run the task image and upload tests/.
    ensure_local_image(agent_image, platform=platform, timeout_sec=build_timeout)
    return VerifierImage(
        reference=agent_image,
        built=False,
        digest=read_local_digest(agent_image),
        baked_tests=False,
    )


# ---------------------------------------------------------------------------
# Sandbox container
# ---------------------------------------------------------------------------


class HarborVerifierSandbox:
    """Fresh Docker container used to run a separate Harbor verifier.

    Exposes the same small surface as :class:`WorkspaceExecutor` in
    ``judge.py`` (``docker_exec``/``upload_dir``/``download_*``/``is_dir``), so
    the verifier adapter treats shared and separate modes uniformly.
    """

    def __init__(
        self,
        *,
        image: str,
        platform: str = DEFAULT_PLATFORM,
        cpus: int | None = None,
        memory_mb: int | None = None,
        network_mode: str = "public",
        env: dict[str, str] | None = None,
        binds: Iterable[tuple[str, str]] = (),
        detach_logs: bool = False,
    ) -> None:
        self.image = image
        self.platform = platform
        self.cpus = cpus
        self.memory_mb = memory_mb
        self.network_mode = network_mode
        self.env = dict(env or {})
        self.binds = list(binds)
        self.detach_logs = detach_logs
        self._container_id: str | None = None
        self._image_digest: str | None = None

    # -- lifecycle -----------------------------------------------------

    @property
    def container_id(self) -> str | None:
        return self._container_id

    @property
    def image_digest(self) -> str | None:
        return self._image_digest

    def start(self) -> None:
        """Start a long-lived container (``sleep infinity`` entrypoint)."""
        normalized_network = (self.network_mode or "public").lower()
        if normalized_network not in ("public", "no-network"):
            raise RuntimeError(
                f"Unsupported verifier network_mode={self.network_mode!r}; "
                "only 'public' and 'no-network' are supported."
            )
        inspect = _run_docker(["image", "inspect", self.image], timeout=60)
        if inspect.returncode != 0:
            raise RuntimeError(f"Verifier image {self.image!r} is not available")
        self._image_digest = read_local_digest(self.image)

        name = f"harbor-verifier-{uuid.uuid4().hex[:12]}"
        flags: list[str] = [
            "-d",
            "--rm",
            "--name",
            name,
            "--platform",
            self.platform,
        ]
        for key, value in self.env.items():
            flags += ["-e", f"{key}={value}"]
        if self.cpus:
            flags += ["--cpus", str(self.cpus)]
        if self.memory_mb:
            flags += ["--memory", f"{self.memory_mb}m"]
        if normalized_network == "no-network":
            flags += ["--network", "none"]
        for host_path, container_path in self.binds:
            # Docker treats a relative -v source as a named volume, so resolve
            # host paths against the process cwd before passing them through.
            host = Path(host_path).expanduser().resolve()
            host.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(host, 0o777)
            except OSError:  # pragma: no cover - best effort
                pass
            flags += ["-v", f"{host}:{container_path}"]
        if self.detach_logs:  # pragma: no cover - reserved for debugging
            logger.debug("Verifier sandbox logs are not streamed")

        started = _run_docker(
            [
                "run",
                *flags,
                "--entrypoint",
                "/bin/sh",
                self.image,
                "-c",
                "sleep infinity",
            ],
            timeout=300,
        )
        if started.returncode != 0:
            raise RuntimeError(
                "Failed to start the Harbor verifier container: "
                f"{started.stderr.strip()[:2000]}"
            )
        self._container_id = started.stdout.strip()
        logger.info(
            "Started Harbor verifier container %s (image=%s network=%s)",
            self._container_id,
            self.image,
            normalized_network,
        )

    def cleanup(self) -> None:
        container_id = self._container_id
        self._container_id = None
        if container_id:
            logger.info("Removing Harbor verifier container %s", container_id)
            _run_docker(["rm", "-f", container_id], timeout=120)

    def __enter__(self) -> "HarborVerifierSandbox":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.cleanup()

    def __del__(self) -> None:
        try:
            self.cleanup()
        except Exception:  # pragma: no cover - interpreter teardown
            pass

    # -- execution -----------------------------------------------------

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
        if not self._container_id:
            raise RuntimeError("Verifier sandbox is not running")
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
        return ExecOutcome(
            command=command,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_sec=time.monotonic() - started,
            timed_out=timed_out,
        )

    def _kill_matching_processes(self, pattern: str) -> None:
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

    # -- file transfer -------------------------------------------------

    def ensure_dir(self, remote_path: str) -> None:
        result = self.docker_exec(
            f"mkdir -p {shlex.quote(remote_path)}", user="root", timeout=60
        )
        if not result.ok:
            raise RuntimeError(
                f"Failed to create {remote_path} in verifier sandbox: "
                f"{result.stderr.strip()[:1000]}"
            )

    def upload_dir(self, source_dir: str | Path, target_dir: str) -> None:
        if not self._container_id:
            raise RuntimeError("Verifier sandbox is not running")
        self.ensure_dir(target_dir)
        completed = _run_docker(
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
            raise RuntimeError("Verifier sandbox is not running")
        completed = _run_docker(
            ["cp", str(source_path), f"{self._container_id}:{target_path}"],
            timeout=600,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"docker cp {source_path} -> {target_path} failed: "
                f"{completed.stderr.strip()[:2000]}"
            )

    def download_file(self, source_path: str, target_path: str | Path) -> None:
        if not self._container_id:
            raise RuntimeError("Verifier sandbox is not running")
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        completed = _run_docker(
            ["cp", f"{self._container_id}:{source_path}", str(target)],
            timeout=600,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"docker cp {source_path} -> {target_path} failed: "
                f"{completed.stderr.strip()[:2000]}"
            )

    def download_dir(self, source_dir: str, target_dir: str | Path) -> None:
        if not self._container_id:
            raise RuntimeError("Verifier sandbox is not running")
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)
        completed = _run_docker(
            ["cp", f"{self._container_id}:{source_dir}/.", str(target)],
            timeout=600,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"docker cp {source_dir} -> {target_dir} failed: "
                f"{completed.stderr.strip()[:2000]}"
            )

    def is_dir(self, remote_path: str) -> bool:
        return (
            self.docker_exec(
                f"test -d {shlex.quote(remote_path)}", user="root", timeout=60
            ).exit_code
            == 0
        )

    def path_exists(self, remote_path: str) -> bool:
        return (
            self.docker_exec(
                f"test -e {shlex.quote(remote_path)}", user="root", timeout=60
            ).exit_code
            == 0
        )

    def download_dir_with_exclusions(
        self, source_dir: str, target_dir: str | Path, exclude: list[str]
    ) -> None:  # pragma: no cover - artifact handoff uses bind mounts
        raise NotImplementedError(
            "Excluded artifact download is not needed for separate verifier "
            "sandboxes (artifacts are bind-mounted)."
        )


def _as_text(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def default_verifier_sandbox(
    *,
    image: VerifierImage,
    task: HarborTask,
    network_mode: str,
    binds: Iterable[tuple[str, str]],
    env: dict[str, str] | None = None,
) -> HarborVerifierSandbox:
    """Create a sandbox honoring ``[verifier.environment]`` resources."""
    verifier_environment = task.config.verifier.environment
    return HarborVerifierSandbox(
        image=image.reference,
        cpus=verifier_environment.cpus if verifier_environment else None,
        memory_mb=verifier_environment.memory_mb if verifier_environment else None,
        network_mode=network_mode,
        env=env,
        binds=binds,
    )


__all__ = [
    "ARTIFACTS_DIR",
    "DEFAULT_PLATFORM",
    "TESTS_DIR",
    "VERIFIER_DIR",
    "HarborVerifierSandbox",
    "VerifierImage",
    "default_verifier_sandbox",
    "image_workdir",
    "resolve_verifier_image",
    "rewrite_dockerfile_from",
]
