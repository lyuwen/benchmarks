"""The Pi (``@earendil-works/pi-coding-agent``) blackbox harness.

Pi speaks OpenAI Chat-Completions through a custom provider entry in
``models.json``. We point a benchmark-only provider at the rollout-manager
proxy, which records every exchange and forwards it to the real backend. The
proxy is the only party that sees the upstream credential; the container gets a
dummy capture key.

Pi is published as a self-contained (Bun-compiled) native binary per platform,
so task containers need neither Node.js nor Bun. ``pi --mode json`` runs one
prompt to completion and streams newline-delimited JSON events.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from benchmarks.utils.harnesses.base import HarnessRun, InstalledHarness
from benchmarks.utils.harnesses.config import HarnessConfig
from benchmarks.utils.harnesses.distribution import HarnessDistribution
from benchmarks.utils.harnesses.rollout import (
    RolloutManagerError,
    parse_pi_json_result,
)
from benchmarks.utils.harnesses.workspace import DockerContainerWorkspace


logger = logging.getLogger(__name__)

HARNESS_NAME = "pi"

# The proxy ignores client auth; the real upstream credential never enters the
# container.
CAPTURE_AUTH_TOKEN = "rollout-manager-capture"
API_KEY_ENV = "PI_CAPTURE_API_KEY"

# Benchmark-only provider route configured through $PI_CODING_AGENT_DIR.
PROVIDER_ID = "benchmark"

# The base tool set for a software-engineering task: read/run/edit code.
DEFAULT_TOOLS = "read,bash,edit,write"

WORK_DIR = "/tmp/harness"
HOME_DIR = f"{WORK_DIR}/home"
AGENT_DIR = f"{WORK_DIR}/pi-agent"
MODELS_PATH = f"{AGENT_DIR}/models.json"
SETTINGS_PATH = f"{AGENT_DIR}/settings.json"
INSTRUCTION_PATH = f"{WORK_DIR}/task.txt"
MEMORY_FILENAME = "AGENTS.md"


class PiHarness:
    """Install and drive Pi inside the task container."""

    name = HARNESS_NAME

    # -------------------- installation ------------------------------------

    def install(
        self,
        workspace: DockerContainerWorkspace,
        distribution: HarnessDistribution,
        config: HarnessConfig,
    ) -> InstalledHarness:
        """Copy (or mount) the standalone binary into the container and verify it."""
        install_dir = config.install_dir.rstrip("/") or "/opt/harness"
        binary_path = f"{install_dir}/{distribution.binary_path.name}"
        setup = workspace.execute_command(
            f"mkdir -p {install_dir} {HOME_DIR} {AGENT_DIR} {WORK_DIR}", timeout=30
        )
        if not setup.ok:
            raise RolloutManagerError(
                f"Cannot create harness work dirs in the container: {setup.stderr}"
            )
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

        # Pi writes its agent-dir state even for --version; give the check the
        # same isolated HOME/agent dir as the real run.
        version = workspace.execute_command(
            f"HOME={HOME_DIR} PI_CODING_AGENT_DIR={AGENT_DIR} {binary_path} --version",
            timeout=120,
        )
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
            settings_path=SETTINGS_PATH,
            instruction_path=INSTRUCTION_PATH,
            version=version_text,
        )

    def memory_paths(
        self, installed: InstalledHarness, repo_path: str
    ) -> dict[str, list[str]]:
        """AGENTS.md read locations: Pi agent dir and project root."""
        return {
            "home": [f"{AGENT_DIR}/{MEMORY_FILENAME}"],
            "project": [f"{repo_path}/{MEMORY_FILENAME}"],
        }

    # -------------------- configuration -----------------------------------

    def build_models(
        self,
        config: HarnessConfig,
        *,
        proxy_url: str,
        harness_model: str,
    ) -> dict[str, Any]:
        """The ``models.json`` document defining the benchmark provider route."""
        model: dict[str, Any] = {
            "id": harness_model,
            # Custom benchmark models are not probed for reasoning support;
            # the proxy forces the benchmark's sampling parameters upstream.
            "reasoning": False,
            "input": ["text"],
        }
        if config.context_window > 0:
            model["contextWindow"] = config.context_window
        if config.max_output_tokens:
            model["maxTokens"] = config.max_output_tokens
        provider: dict[str, Any] = {
            "name": "Benchmark",
            "baseUrl": f"{proxy_url.rstrip('/')}/v1",
            # Pi talks OpenAI Chat-Completions to the proxy (no conversion).
            "api": "openai-completions",
            "apiKey": f"${API_KEY_ENV}",
            # The proxy's backend is an OpenAI-compatible gateway of unknown
            # flavor; stop Pi from assuming OpenAI's own wire details.
            "compat": {
                "supportsStore": False,
                "supportsDeveloperRole": False,
                "supportsReasoningEffort": False,
                "maxTokensField": "max_tokens",
                "promptCacheKeyMode": "disabled",
            },
            "models": [model],
        }
        if config.custom_headers:
            provider["headers"] = dict(config.custom_headers)
        return {"providers": {PROVIDER_ID: provider}}

    def build_settings(
        self,
        config: HarnessConfig,
        *,
        harness_model: str,
    ) -> dict[str, Any]:
        """The ``settings.json`` document for this run."""
        settings: dict[str, Any] = {
            "defaultProvider": PROVIDER_ID,
            "defaultModel": harness_model,
            "defaultThinkingLevel": "off",
            # Analytics, cache warming and automatic retries are
            # non-essential for benchmarks; the conversation timeout is the
            # single outer bound.
            "enableAnalytics": False,
            "cacheWarming": "off",
            "quietStartup": True,
            "retry": {
                "enabled": False,
                "maxRetries": 0,
                "provider": {
                    "maxRetries": 0,
                    "timeoutMs": config.api_timeout_ms,
                },
            },
        }
        if config.compaction_threshold > 0 and config.context_window > 0:
            # Pi compacts when the prompt approaches contextWindow-reserveTokens,
            # so an 80% threshold means a 20% reserve.
            reserve = max(
                1024,
                int(config.context_window * (100 - config.compaction_threshold) / 100),
            )
            keep_recent = min(20_000, max(1024, int(config.context_window * 0.1)))
            settings["compaction"] = {
                "enabled": True,
                "reserveTokens": reserve,
                "keepRecentTokens": keep_recent,
            }
        return settings

    def build_env(
        self,
        config: HarnessConfig,
        *,
        proxy_url: str,
        harness_model: str,
    ) -> dict[str, str]:
        """Environment for the in-container Pi process."""
        env: dict[str, str] = {
            "HOME": HOME_DIR,
            "PI_CODING_AGENT_DIR": AGENT_DIR,
            # Disable startup network requests to pi.dev (version checks and
            # model catalog refreshes).
            "PI_OFFLINE": "1",
            API_KEY_ENV: CAPTURE_AUTH_TOKEN,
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
        """Argv for one headless Pi run."""
        argv = [
            installed.binary_path,
            "--mode",
            "json",
            "--no-session",
            "--agent-dir",
            AGENT_DIR,
            "--provider",
            PROVIDER_ID,
            "--model",
            harness_model,
            "--tools",
            DEFAULT_TOOLS,
            # Keep benchmark runs deterministic: no thinking/auxiliary traffic
            # and no project-provided extensions or trust prompts.
            "--thinking",
            "off",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-mcp",
            "--no-approve",
        ]
        argv.extend(config.extra_args)
        # Pi takes the prompts as positional arguments after its flags.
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
        """Write the provider/settings files and run Pi headless."""
        if max_turns > 0:
            logger.debug(
                "pi has no max-turn flag; ignoring max_turns=%d (the "
                "conversation timeout bounds the run)",
                max_turns,
            )
        workspace.write_text(instruction, installed.instruction_path)
        models = self.build_models(
            config, proxy_url=proxy_url, harness_model=harness_model
        )
        workspace.write_text(json.dumps(models, indent=2) + "\n", MODELS_PATH)
        settings = self.build_settings(config, harness_model=harness_model)
        workspace.write_text(json.dumps(settings, indent=2) + "\n", SETTINGS_PATH)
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
            result_event=parse_pi_json_result(log_path),
        )


__all__ = ["PiHarness", "HARNESS_NAME"]
