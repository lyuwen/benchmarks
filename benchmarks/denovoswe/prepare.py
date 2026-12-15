"""Pre-agent workspace preparation for DeNovoSWE.

DeNovoSWE ships images that still contain the original source code.  Before the
agent may look at the workspace we must:

1. check out the instance's ``parent_commit``;
2. run the vendored ``clean.sh`` (removes source + tests, uninstalls the target
   package and re-creates ``.git`` with a fresh baseline commit);
3. re-upload the specification document as ``README.md`` and fold it into the
   baseline commit so it never appears in the agent's patch;
4. record ``pip freeze`` for the prompt and capture the post-clean ``HEAD`` as
   the patch/diff base.

This module is shared by the agent-server entry point (``run_infer.py``) and the
blackbox-harness entry point (``run_infer_harnesses.py``).  Those two paths use
different workspace objects, so the two I/O operations we need are injected via
the :class:`PrepareIO` protocol.

Reference implementation:
``thirdparty/AweAgent-2/aweagent/tasks/denovo_swe/task.py`` (``prepare_session``).
"""

from __future__ import annotations

import logging
import shlex
from pathlib import Path
from typing import Any, Protocol


logger = logging.getLogger(__name__)

CLEAN_SH_PATH = Path(__file__).with_name("clean.sh")


class CommandResultLike(Protocol):
    """Subset of ``CommandResult`` this module reads."""

    @property
    def exit_code(self) -> int: ...

    @property
    def stdout(self) -> str: ...

    @property
    def stderr(self) -> str: ...


class PrepareIO(Protocol):
    """Workspace operations needed to prepare a cleaned DeNovoSWE workspace.

    Implemented twice:

    * ``RemoteWorkspace`` (agent-server / flex / docker workspaces) --
      ``execute_command`` + ``file_upload``;
    * ``DockerContainerWorkspace`` (blackbox harness) --
      ``execute_command`` + ``write_text``.
    """

    def run(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float = 300.0,
    ) -> CommandResultLike: ...

    def write(self, content: bytes, remote_path: str) -> None: ...


def _run_or_raise(
    io: PrepareIO,
    command: str,
    *,
    cwd: str | None = None,
    timeout: float = 300.0,
    what: str,
) -> CommandResultLike:
    result = io.run(command, cwd=cwd, timeout=timeout)
    if result.exit_code != 0:
        raise RuntimeError(
            f"DeNovoSWE preparation step failed ({what}) with exit code "
            f"{result.exit_code}: {(result.stderr or result.stdout or '').strip()[:2000]}"
        )
    return result


def prepare_cleaned_workspace(
    instance_data: dict[str, Any],
    io: PrepareIO,
) -> None:
    """Turn a raw DeNovoSWE image into the state the agent must see.

    Mutates ``instance_data`` in place:

    * ``repo_path`` -- trailing-slash workspace directory;
    * ``repo`` -- normalized to ``user/repo`` when the dataset row splits it;
    * ``installed_packages`` -- ``pip freeze`` output for the prompt;
    * ``base_commit`` -- post-clean ``HEAD``; this is the diff base.
    """
    workdir = str(instance_data.get("workdir") or "/workspace")
    repo_path = workdir if workdir.endswith("/") else workdir + "/"
    instance_data["repo_path"] = repo_path

    if "/" not in str(instance_data.get("repo") or ""):
        user = str(instance_data.get("user") or "")
        repo = str(instance_data.get("repo") or "")
        if user and repo:
            instance_data["repo"] = f"{user}/{repo}"

    parent_commit = str(
        instance_data.get("parent_commit") or instance_data.get("base_commit") or ""
    )
    if not parent_commit:
        raise ValueError(
            f"Instance {instance_data.get('instance_id')!r} has no parent_commit"
        )

    instance_id = str(instance_data.get("instance_id") or "")
    logger.info("Preparing cleaned DeNovoSWE workspace for %s", instance_id)

    # 1. Check out the instance baseline.  Some images run as a different user
    #    than the one executing git, so make git accept the repository.
    io.run("git config --global --add safe.directory '*'", timeout=30)
    _run_or_raise(
        io,
        f"git checkout -f {shlex.quote(parent_commit)}",
        cwd=repo_path,
        what="git checkout parent_commit",
    )

    # 2. Run the vendored source-cleaning script (re-creates .git + baseline).
    clean_script_remote = f"{repo_path}clean.sh"
    io.write(CLEAN_SH_PATH.read_bytes(), clean_script_remote)
    # clean.sh scans every discovered interpreter and purges pip caches; on
    # slow images this can take several minutes, so budget well beyond the
    # reference runner's 300 s.
    clean_result = io.run(
        f"bash {shlex.quote(clean_script_remote)} {shlex.quote(repo_path)}",
        cwd=repo_path,
        timeout=900,
    )
    io.run(f"rm -f {shlex.quote(clean_script_remote)}", cwd=repo_path, timeout=30)
    if clean_result.exit_code != 0:
        raise RuntimeError(
            f"clean.sh failed for {instance_id} (exit {clean_result.exit_code}): "
            f"{(clean_result.stderr or clean_result.stdout or '').strip()[:2000]}"
        )

    # 3. Re-inject the specification as README.md and fold it into the baseline
    #    commit.  Without the amend the agent's patch would carry the whole
    #    document as an addition and the evaluator would see it as their work.
    #    The amend also stages the clean.sh removal: clean.sh is still on disk
    #    when it re-initialises git, so it would otherwise remain tracked in
    #    the baseline and its deletion would leak into every agent patch.
    document = str(instance_data.get("document") or "")
    if document:
        io.write(document.encode("utf-8"), f"{repo_path}README.md")
    _run_or_raise(
        io,
        "git add -A && git commit --amend --no-edit --allow-empty 2>/dev/null || true",
        cwd=repo_path,
        timeout=60,
        what="fold README/clean.sh into baseline commit",
    )
    if document:
        logger.info("Uploaded README.md spec for %s", instance_id)

    # 4. Record the installed environment for the prompt.  ``pip freeze`` runs
    #    after cleaning, so the target package is already uninstalled.
    freeze = io.run("pip freeze", cwd=repo_path, timeout=60)
    if freeze.exit_code == 0:
        instance_data["installed_packages"] = freeze.stdout.strip()
    else:
        logger.warning("pip freeze failed for %s: %s", instance_id, freeze.stderr[:500])
        instance_data["installed_packages"] = ""

    # 5. Capture the post-clean commit -- this is the diff base from here on.
    head = io.run("git rev-parse HEAD", cwd=repo_path, timeout=30)
    commit = head.stdout.strip()
    if head.exit_code != 0 or not commit:
        raise RuntimeError(
            f"Failed to read post-clean HEAD for {instance_id}: "
            f"{(head.stderr or head.stdout or '').strip()[:1000]}"
        )
    instance_data["base_commit"] = commit

    history = io.run("git --no-pager log --oneline -3", cwd=repo_path, timeout=30)
    logger.info(
        "Cleaned workspace for %s: base_commit=%s\npost-clean history:\n%s",
        instance_id,
        commit,
        (history.stdout or "").strip(),
    )
