"""DeNovoSWE execution-based judge.

Evaluates an agent patch by running the reference DeNovoSWE procedure inside a
fresh container started from the instance's official image: clean the original
source, apply the agent patch plus the golden test patch, reinstall the package
and run the expected tests.  The resolved/score logic mirrors
``thirdparty/AweAgent-2/aweagent/tasks/denovo_swe/evaluator.py``.

Unlike Scale-SWE's judge (which imports the ``awe_agent`` package), this judge
is self-contained: the whole procedure runs in the container through a bundled
stdlib-only driver (:mod:`benchmarks.denovoswe._eval_driver`).  That keeps the
judge working in this repo's venv, which does not install AweAgent, and makes
the score independent of an external package's version.

The judge returns:

* ``True``  -- the instance was resolved (every ``passed_ptp`` test passed);
* ``False`` -- the agent's submission failed evaluation (bad patch, broken
  install, failing tests, ...);
* ``None``  -- the judge could not run (no docker CLI, timeout, missing image,
  instance/test-harness errors).  Callers treat this as "unscored".
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import traceback
import uuid
from pathlib import Path
from typing import Any

from pydantic import Field, PrivateAttr

from benchmarks.utils.execution_judge import ExecutionBasedJudge, register_judge


logger = logging.getLogger(__name__)


def _judge_scratch_base() -> str:
    """Return a host directory the Docker daemon can bind-mount.

    The sandbox's ``/tmp`` is not necessarily the Docker daemon's ``/tmp`` (the
    daemon resolves host paths), so the judge payload must live under a
    docker-visible tree.  The repository working directory is mounted fine and
    is always writable while a run is in progress.
    """
    base = os.environ.get("DENOVOSWE_JUDGE_SCRATCH_DIR") or os.getcwd()
    if not os.path.isdir(base):
        base = tempfile.gettempdir()
    return base


_PACKAGE_DIR = Path(__file__).resolve().parent
_DRIVER_PATH = _PACKAGE_DIR / "_eval_driver.py"
_CLEAN_SH_PATH = _PACKAGE_DIR / "clean.sh"

# Errors that describe the harness/image/instance rather than the agent's
# submission.  They are reported as "unscored" (``None``) instead of failed.
_INFRA_ERRORS = frozenset(
    {
        "checkout_failed",
        "eval_clean_failed",
        "missing_clean_script",
        "test_patch_partial_apply",
        "test_patch_apply_failed",
        "no_test_patch",
        "binary_archive_apply_failed",
        "driver_crash",
        "no_test_ids",
    }
)


def resolve_image_url(image_url: str, prefix: str | None = None) -> str:
    """Resolve a DeNovoSWE image URL with an optional registry/namespace override.

    Mirrors ``benchmarks.scaleswe.run_infer.resolve_image_url``: the prefix
    replaces everything before the last ``/`` so
    ``aweaiteam/denovoswe:<id>`` becomes ``myregistry.com/myorg/denovoswe:<id>``.
    """
    if not prefix:
        return image_url
    _, _, image_name = image_url.rpartition("/")
    return f"{prefix.rstrip('/')}/{image_name}"


def _as_str_list(raw: Any) -> list[str]:
    """Normalize a dataset list field (native list or JSON-encoded string)."""
    if not raw:
        return []
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return [raw]
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if item]
        if isinstance(parsed, str):
            return [parsed.strip()] if parsed.strip() else []
    if isinstance(raw, (list, tuple)):
        return [str(item).strip() for item in raw if item]
    return []


def _write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8", errors="replace")


def _decode_binary_archive(raw: str, instance_id: str) -> bytes | None:
    if not raw:
        return None
    try:
        data = base64.b64decode(raw, validate=True)
    except (ValueError, binascii.Error) as exc:
        logger.warning(
            "DeNovoSWE judge: invalid test_binary_archive_b64 for %s: %s",
            instance_id,
            exc,
        )
        return None
    return data or None


@register_judge("denovoswe")
class DeNovoSWEJudge(ExecutionBasedJudge):
    """Judge that reproduces the DeNovoSWE evaluation procedure in Docker."""

    docker_image_prefix: str | None = Field(
        default=None,
        description="Override image namespace/registry prefix",
    )
    rm_image: bool = Field(
        default=False,
        description="Remove the Docker image after evaluation",
    )
    validate_run: bool = Field(
        default=False,
        description=(
            "Skip the agent patch and evaluate the golden test patch against the "
            "image's original source (used to verify an instance's tests)."
        ),
    )

    # Raw driver result (accepted/score/details) from the most recent judge
    # call.  ``run_infer.py`` copies it into the history JSON so the continuous
    # pass rate survives even though the judge interface returns a bool.
    _last_result: dict[str, Any] = PrivateAttr(default_factory=dict)

    @property
    def last_result(self) -> dict[str, Any]:
        """The raw ``{accepted, score, details}`` result of the last call."""
        return self._last_result

    def judge(
        self,
        instance_id: str,
        git_patch: str,
        instance_data: dict[str, Any],
    ) -> bool | None:
        self._last_result = {}
        if not self.validate_run and (not git_patch or not git_patch.strip()):
            logger.warning("Empty or missing git patch for %s", instance_id)
            self._last_result = {
                "accepted": False,
                "score": 0.0,
                "details": {"error": "empty_patch"},
            }
            return False

        try:
            return self._judge_in_container(instance_id, git_patch, instance_data)
        except Exception as exc:  # noqa: BLE001 - a judge crash must not lose a run
            logger.error(
                "DeNovoSWEJudge failed for %s: %s\n%s",
                instance_id,
                exc,
                traceback.format_exc(),
            )
            return None

    # ---- internals -------------------------------------------------------

    def _judge_in_container(
        self,
        instance_id: str,
        git_patch: str,
        instance_data: dict[str, Any],
    ) -> bool | None:
        docker = shutil.which("docker")
        if docker is None:
            logger.warning(
                "DeNovoSWE judge: docker CLI is not available; skipping %s",
                instance_id,
            )
            return None

        image_url = str(
            instance_data.get("image_url") or instance_data.get("image") or ""
        )
        if not image_url:
            logger.error("DeNovoSWE judge: %s has no image/image_url", instance_id)
            return None
        image = resolve_image_url(image_url, self.docker_image_prefix)

        workdir = str(instance_data.get("workdir") or "/workspace")
        parent_commit = str(instance_data.get("parent_commit") or "")
        if not parent_commit:
            logger.error("DeNovoSWE judge: %s has no parent_commit", instance_id)
            return None

        test_patch = str(instance_data.get("test_patch") or "")
        document = str(instance_data.get("document") or "")
        passed_ptp = _as_str_list(instance_data.get("passed_ptp"))
        failed_ptp = _as_str_list(instance_data.get("failed_ptp"))
        test_binary_files = _as_str_list(instance_data.get("test_binary_files"))
        bug_b_overrides = instance_data.get("bug_b_overrides_agent_code") or []
        binary_archive = _decode_binary_archive(
            str(instance_data.get("test_binary_archive_b64") or ""), instance_id
        )

        with tempfile.TemporaryDirectory(
            prefix=".denovoswe_judge_", dir=_judge_scratch_base()
        ) as tmp:
            tmp_path = Path(tmp)
            payload = tmp_path / "payload"
            output = tmp_path / "out"
            payload.mkdir()
            output.mkdir()

            shutil.copyfile(_DRIVER_PATH, payload / "_eval_driver.py")
            shutil.copyfile(_CLEAN_SH_PATH, payload / "clean.sh")
            _write_text(payload / "agent.patch", git_patch)
            _write_text(payload / "test_patch.diff", test_patch)
            if document:
                _write_text(payload / "README.md", document)
            if binary_archive is not None:
                (payload / "test_binaries.tar.gz").write_bytes(binary_archive)

            config = {
                "instance_id": instance_id,
                "workdir": workdir,
                "parent_commit": parent_commit,
                "validate_run": self.validate_run,
                "agent_patch": "/awe_eval/agent.patch",
                "test_patch": "/awe_eval/test_patch.diff",
                "readme": "/awe_eval/README.md" if document else "",
                "clean_script": "/awe_eval/clean.sh",
                "binary_archive": (
                    "/awe_eval/test_binaries.tar.gz"
                    if binary_archive is not None
                    else ""
                ),
                "test_binary_files": test_binary_files,
                "passed_ptp": passed_ptp,
                "failed_ptp": failed_ptp,
                "bug_b_overrides_agent_code": bug_b_overrides,
                "eval_timeout": self.timeout,
                "result_file": "/awe_out/result.json",
            }
            _write_text(payload / "config.json", json.dumps(config))

            container_name = (
                "denovoswe_judge_"
                + re.sub(r"[^A-Za-z0-9_.-]", "-", instance_id)[:64]
                + "_"
                + uuid.uuid4().hex[:8]
            )
            # Mirror the reference DockerRuntime: start the image with a
            # harmless command (so any image ENTRYPOINT/CMD semantics are
            # preserved) and run the driver through ``docker exec``.
            start_cmd = [
                docker,
                "run",
                "-d",
                "--name",
                container_name,
                "-v",
                f"{payload}:/awe_eval:ro",
                "-v",
                f"{output}:/awe_out",
                "-w",
                workdir,
                image,
                "sleep",
                "infinity",
            ]
            exec_cmd = [
                docker,
                "exec",
                "-w",
                workdir,
                container_name,
                "python",
                "-u",
                "/awe_eval/_eval_driver.py",
                "/awe_eval/config.json",
            ]
            logger.info(
                "DeNovoSWE judge: evaluating %s in image %s (workdir=%s)",
                instance_id,
                image,
                workdir,
            )

            timed_out = False
            exit_code: int | None = None
            output_text = ""
            try:
                started = subprocess.run(
                    start_cmd,
                    check=False,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=300,
                )
                if started.returncode != 0:
                    logger.warning(
                        "DeNovoSWE judge %s: failed to start container from %s: %s",
                        instance_id,
                        image,
                        ((started.stderr or "") + (started.stdout or ""))[-2000:],
                    )
                    return None
                try:
                    completed = subprocess.run(
                        exec_cmd,
                        check=False,
                        capture_output=True,
                        text=True,
                        errors="replace",
                        timeout=self.timeout,
                    )
                    output_text = (completed.stdout or "") + (completed.stderr or "")
                    exit_code = completed.returncode
                except subprocess.TimeoutExpired as exc:
                    timed_out = True

                    def _as_text(chunk: object) -> str:
                        if chunk is None:
                            return ""
                        if isinstance(chunk, bytes):
                            return chunk.decode("utf-8", errors="replace")
                        return str(chunk)

                    output_text = _as_text(exc.stdout) + _as_text(exc.stderr)
                    logger.warning(
                        "DeNovoSWE judge %s: timed out after %ss; removing container %s",
                        instance_id,
                        self.timeout,
                        container_name,
                    )
            finally:
                subprocess.run(
                    [docker, "rm", "-f", container_name],
                    check=False,
                    capture_output=True,
                )

            if self.rm_image:
                subprocess.run(
                    [docker, "rmi", "-f", image],
                    check=False,
                    capture_output=True,
                )

            if timed_out:
                return None

            result_path = output / "result.json"
            if not result_path.is_file():
                logger.warning(
                    "DeNovoSWE judge %s: no result written (docker exit=%s). "
                    "Docker/agent output tail:\n%s",
                    instance_id,
                    exit_code,
                    output_text[-4000:],
                )
                return None

            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                logger.warning(
                    "DeNovoSWE judge %s: unreadable result JSON: %s", instance_id, exc
                )
                return None

        self._last_result = result
        details = result.get("details") or {}
        error = str(details.get("error") or "")
        accepted = bool(result.get("accepted"))
        score = result.get("score")
        pass_rate = details.get("pass_rate")
        logger.info(
            "DeNovoSWE judge %s: accepted=%s score=%s pass_rate=%s passed=%s/%s%s",
            instance_id,
            accepted,
            score,
            pass_rate,
            details.get("passed"),
            details.get("total_expected"),
            f" error={error}" if error else "",
        )
        if error:
            if error in _INFRA_ERRORS or error.startswith("driver_exception:"):
                logger.warning(
                    "DeNovoSWE judge %s: unscored infrastructure/harness error: %s",
                    instance_id,
                    error,
                )
                return None
            logger.info(
                "DeNovoSWE judge %s: evaluation failed with %s", instance_id, error
            )
            return False
        return accepted
