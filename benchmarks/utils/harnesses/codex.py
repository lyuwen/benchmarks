"""The OpenAI Codex CLI blackbox harness.

Codex CLI speaks the OpenAI **Responses** API. We point a benchmark-only model
provider at the rollout-manager proxy, whose ``/v1/responses`` endpoint converts
the traffic to Chat-Completions for the real backend and records every exchange.
The proxy is the only party that sees credentials; the container gets a dummy
token.

The harness is distributed as one statically linked (musl) native binary per
architecture, so task containers need neither Node.js nor a matching libc.
``codex exec --json`` runs one non-interactive turn to completion and streams
newline-delimited JSON events.
"""

from __future__ import annotations

import logging
from typing import Any

import toml

from benchmarks.utils.harnesses.base import HarnessRun, InstalledHarness
from benchmarks.utils.harnesses.config import HarnessConfig
from benchmarks.utils.harnesses.distribution import HarnessDistribution
from benchmarks.utils.harnesses.rollout import (
    RolloutManagerError,
    parse_codex_json_result,
)
from benchmarks.utils.harnesses.workspace import DockerContainerWorkspace


logger = logging.getLogger(__name__)

HARNESS_NAME = "codex"

# The proxy ignores client auth; the real upstream credential never enters the
# container.
CAPTURE_AUTH_TOKEN = "rollout-manager-capture"
API_KEY_ENV = "CODEX_CAPTURE_API_KEY"

# Benchmark-only provider route configured through $CODEX_HOME/config.toml.
PROVIDER_ID = "benchmark"

WORK_DIR = "/tmp/harness"
HOME_DIR = f"{WORK_DIR}/home"
CODEX_HOME = f"{WORK_DIR}/codex-home"
CONFIG_PATH = f"{CODEX_HOME}/config.toml"
INSTRUCTION_PATH = f"{WORK_DIR}/task.txt"
MEMORY_FILENAME = "AGENTS.md"

# Map the shared --harness-permission-mode vocabulary onto Codex sandbox modes.
# Approvals are always disabled: headless runs have no live approval responder,
# so a sandbox-confined command that needs escalation fails and is reported to
# the model instead of hanging the rollout.
_PERMISSION_MODES = {
    "bypassPermissions": "danger-full-access",
    "danger-full-access": "danger-full-access",
    "auto": "danger-full-access",
    "workspace-write": "workspace-write",
    "acceptEdits": "workspace-write",
    "default": "workspace-write",
    "plan": "read-only",
    "read-only": "read-only",
}


class CodexHarness:
    """Install and drive the Codex CLI inside the task container."""

    name = HARNESS_NAME

    # -------------------- installation ------------------------------------

    def install(
        self,
        workspace: DockerContainerWorkspace,
        distribution: HarnessDistribution,
        config: HarnessConfig,
    ) -> InstalledHarness:
        """Copy (or mount) the static binary into the container and verify it."""
        install_dir = config.install_dir.rstrip("/") or "/opt/harness"
        binary_path = f"{install_dir}/{distribution.binary_path.name}"
        if config.dist_mode == "copy":
            workspace.copy_in(distribution.binary_path, binary_path)
            chmod = workspace.execute_command(f"chmod 0755 {binary_path}", timeout=30)
            if not chmod.ok:
                raise RolloutManagerError(
                    f"Cannot chmod harness binary in the container: {chmod.stderr}"
                )
        elif not workspace.path_exists(binary_path):
            raise RolloutManagerError(
                f"Harness binary {binary_path} is not present; the distribution "
                "mount is missing (dist_mode=mount)"
            )

        setup = workspace.execute_command(
            f"mkdir -p {HOME_DIR} {CODEX_HOME} {WORK_DIR}", timeout=30
        )
        if not setup.ok:
            raise RolloutManagerError(
                f"Cannot create harness work dirs in the container: {setup.stderr}"
            )

        version = workspace.execute_command(f"{binary_path} --version", timeout=120)
        if not version.ok:
            raise RolloutManagerError(
                f"Harness binary {binary_path} does not run in the task container: "
                f"{(version.stderr or version.stdout).strip()[:2000]}"
            )
        version_text = (version.stdout or version.stderr or "").strip()
        logger.info("Installed %s in container: %s", self.name, version_text)
        return InstalledHarness(
            binary_path=binary_path,
            install_dir=install_dir,
            work_dir=WORK_DIR,
            settings_path=CONFIG_PATH,
            instruction_path=INSTRUCTION_PATH,
            version=version_text,
        )

    def memory_paths(
        self, installed: InstalledHarness, repo_path: str
    ) -> dict[str, list[str]]:
        """AGENTS.md read locations: Codex home and project root."""
        return {
            "home": [f"{CODEX_HOME}/{MEMORY_FILENAME}"],
            "project": [f"{repo_path}/{MEMORY_FILENAME}"],
        }

    # -------------------- configuration -----------------------------------

    def sandbox_mode(self, config: HarnessConfig) -> str:
        """Resolve the Codex sandbox mode for this run."""
        requested = config.permission_mode or (
            "danger-full-access" if config.skip_permissions else "workspace-write"
        )
        try:
            return _PERMISSION_MODES[requested]
        except KeyError as exc:
            supported = ", ".join(sorted(_PERMISSION_MODES))
            raise ValueError(
                f"Unsupported permission mode {requested!r} for "
                f"{HARNESS_NAME}; supported: {supported}"
            ) from exc

    def build_config(
        self,
        config: HarnessConfig,
        *,
        proxy_url: str,
        harness_model: str,
    ) -> dict[str, Any]:
        """The ``$CODEX_HOME/config.toml`` document for this run."""
        provider: dict[str, Any] = {
            "name": "Benchmark",
            "base_url": f"{proxy_url.rstrip('/')}/v1",
            # Responses is the only wire API current Codex versions support; the
            # capture proxy implements it and converts to Chat-Completions.
            "wire_api": "responses",
            "env_key": API_KEY_ENV,
            # Custom providers must never fall back to a ChatGPT login flow.
            "requires_openai_auth": False,
            # The proxy speaks plain HTTP; skip the Responses WebSocket attempt.
            "supports_websockets": False,
            # The proxy is a chat-translating gateway, so provider-side
            # compaction is unsupported (local compaction stays client-side).
            "capabilities": {"remote_compaction": "unsupported"},
            # Retries would multiply captured turns and stall rollouts; the
            # benchmark's conversation timeout is the single outer bound.
            "request_max_retries": 0,
            "stream_max_retries": 0,
        }
        if config.api_timeout_ms:
            provider["stream_idle_timeout_ms"] = config.api_timeout_ms
        if config.custom_headers:
            provider["http_headers"] = dict(config.custom_headers)

        document: dict[str, Any] = {
            "model": harness_model,
            "model_provider": PROVIDER_ID,
            "approval_policy": "never",
            "sandbox_mode": self.sandbox_mode(config),
            # Update checks, analytics and memory generation are non-essential
            # network traffic that benchmarks never need.
            "check_for_update_on_startup": False,
            "web_search": "disabled",
            "model_reasoning_summary": "none",
            "analytics": {"enabled": False},
            "feedback": {"enabled": False},
            "features": {"multi_agent": False, "goals": False},
            "memories": {"generate_memories": False, "use_memories": False},
            # No bundled skills: drops an extra developer message from the
            # prompt and keeps sessions smaller.
            "skills": {"bundled": {"enabled": False}},
            "model_providers": {PROVIDER_ID: provider},
        }
        if config.context_window > 0:
            document["model_context_window"] = config.context_window
            if config.compaction_threshold > 0:
                document["model_auto_compact_token_limit"] = max(
                    1024,
                    int(config.context_window * config.compaction_threshold / 100),
                )
        return document

    def build_env(
        self,
        config: HarnessConfig,
        *,
        proxy_url: str,
        harness_model: str,
    ) -> dict[str, str]:
        """Environment for the in-container Codex process."""
        env: dict[str, str] = {
            "HOME": HOME_DIR,
            "CODEX_HOME": CODEX_HOME,
            API_KEY_ENV: CAPTURE_AUTH_TOKEN,
            "RUST_LOG": "error",
            "NO_PROXY": "127.0.0.1,localhost,host.docker.internal",
            "no_proxy": "127.0.0.1,localhost,host.docker.internal",
        }
        env.update(config.extra_env)
        return env

    def build_command(
        self,
        config: HarnessConfig,
        installed: InstalledHarness,
        *,
        instruction: str,
        harness_model: str,
    ) -> list[str]:
        """Argv for one headless Codex run."""
        argv = [
            installed.binary_path,
            "exec",
            "--json",
            # The repository is checked out by the pipeline; still tolerate
            # images where the task directory is not a git work tree.
            "--skip-git-repo-check",
            "--ephemeral",
            "--sandbox",
            self.sandbox_mode(config),
            "-m",
            harness_model,
        ]
        argv.extend(config.extra_args)
        # Codex takes the task as its positional prompt.
        argv.append(instruction)
        return argv

    # -------------------- execution ---------------------------------------

    def run(
        self,
        workspace: DockerContainerWorkspace,
        config: HarnessConfig,
        installed: InstalledHarness,
        *,
        proxy_url: str,
        harness_model: str,
        instruction: str,
        max_turns: int,
        repo_path: str,
        log_path: str,
        timeout_sec: float | None,
        extra_env: dict[str, str] | None = None,
    ) -> HarnessRun:
        """Write the provider config and run Codex headless."""
        if max_turns > 0:
            logger.debug(
                "codex has no max-turn flag; ignoring max_turns=%d (the "
                "conversation timeout bounds the run)",
                max_turns,
            )
        workspace.write_text(instruction, installed.instruction_path)
        document = self.build_config(
            config, proxy_url=proxy_url, harness_model=harness_model
        )
        workspace.write_text(toml.dumps(document), installed.settings_path)
        env = self.build_env(config, proxy_url=proxy_url, harness_model=harness_model)
        if extra_env:
            env.update(extra_env)
        argv = self.build_command(
            config, installed, instruction=instruction, harness_model=harness_model
        )
        outcome = workspace.run_streaming(
            argv,
            cwd=repo_path,
            env=env,
            log_path=log_path,
            timeout_sec=timeout_sec,
        )
        return HarnessRun(
            argv=argv,
            env=env,
            outcome=outcome,
            result_event=parse_codex_json_result(log_path),
        )


__all__ = ["CodexHarness", "HARNESS_NAME"]
