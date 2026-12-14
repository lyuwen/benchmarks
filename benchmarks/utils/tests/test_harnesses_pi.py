"""Tests for the Pi adapter (no container, no model calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from benchmarks.utils.harnesses.base import InstalledHarness, create_harness
from benchmarks.utils.harnesses.config import HarnessConfig
from benchmarks.utils.harnesses.distribution import HarnessDistribution
from benchmarks.utils.harnesses.pi import (
    API_KEY_ENV,
    CAPTURE_AUTH_TOKEN,
    PiHarness,
)
from benchmarks.utils.harnesses.rollout import (
    RolloutManagerError,
    parse_pi_json_result,
)
from benchmarks.utils.tests.harness_fakes import FakeWorkspace, command_result


def make_installed() -> InstalledHarness:
    return InstalledHarness(
        binary_path="/opt/harness/pi",
        install_dir="/opt/harness",
        work_dir="/tmp/harness",
        settings_path="/tmp/harness/pi-agent/settings.json",
        instruction_path="/tmp/harness/task.txt",
        version="1.10.0",
    )


def make_distribution(tmp_path: Path) -> HarnessDistribution:
    root = tmp_path / "dist"
    root.mkdir(parents=True)
    executable = root / "pi"
    executable.write_bytes(b"binary")
    return HarnessDistribution(
        harness="pi",
        version="1.10.0",
        platform="linux-x64",
        directory=root,
        binary_path=executable,
        sha256="deadbeef",
        size_bytes=6,
        files=("pi",),
    )


def test_registry_and_defaults() -> None:
    harness = create_harness("pi")
    assert isinstance(harness, PiHarness)
    assert harness.name == "pi"


def test_build_models_configures_provider() -> None:
    config = HarnessConfig(
        name="pi",
        version="1.10.0",
        context_window=128_000,
        max_output_tokens=8192,
        custom_headers={"x-custom": "value"},
    )
    document = PiHarness().build_models(
        config, proxy_url="http://host.docker.internal:34567/", harness_model="served"
    )
    provider = document["providers"]["benchmark"]
    assert provider["baseUrl"] == "http://host.docker.internal:34567/v1"
    assert provider["api"] == "openai-completions"
    assert provider["apiKey"] == f"${API_KEY_ENV}"
    assert provider["compat"] == {
        "supportsStore": False,
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
        "maxTokensField": "max_tokens",
        "promptCacheKeyMode": "disabled",
    }
    assert provider["models"] == [
        {
            "id": "served",
            "reasoning": False,
            "input": ["text"],
            "contextWindow": 128_000,
            "maxTokens": 8192,
        }
    ]
    assert provider["headers"] == {"x-custom": "value"}

    minimal = PiHarness().build_models(
        HarnessConfig(name="pi", version="1.10.0", context_window=0),
        proxy_url="http://proxy",
        harness_model="served",
    )
    model = minimal["providers"]["benchmark"]["models"][0]
    assert "contextWindow" not in model
    assert "maxTokens" not in model


def test_build_settings_maps_compaction() -> None:
    config = HarnessConfig(
        name="pi", version="1.10.0", context_window=128_000, compaction_threshold=50
    )
    settings = PiHarness().build_settings(config, harness_model="served")
    assert settings["defaultProvider"] == "benchmark"
    assert settings["defaultModel"] == "served"
    assert settings["enableAnalytics"] is False
    assert settings["cacheWarming"] == "off"
    assert settings["defaultThinkingLevel"] == "off"
    assert settings["retry"]["enabled"] is False
    assert settings["retry"]["provider"]["maxRetries"] == 0
    compaction = settings["compaction"]
    assert compaction["enabled"] is True
    assert compaction["reserveTokens"] == 64_000
    assert compaction["keepRecentTokens"] == 12_800

    no_compaction = PiHarness().build_settings(
        HarnessConfig(
            name="pi", version="1.10.0", context_window=128_000, compaction_threshold=0
        ),
        harness_model="served",
    )
    assert "compaction" not in no_compaction


def test_build_env_and_command() -> None:
    config = HarnessConfig(
        name="pi",
        version="1.10.0",
        extra_args=["--session-name", "smoke"],
    )
    harness = PiHarness()
    env = harness.build_env(config, proxy_url="http://proxy", harness_model="served")
    assert env["HOME"] == "/tmp/harness/home"
    assert env["PI_CODING_AGENT_DIR"] == "/tmp/harness/pi-agent"
    assert env["PI_OFFLINE"] == "1"
    assert env[API_KEY_ENV] == CAPTURE_AUTH_TOKEN
    assert "host.docker.internal" in env["NO_PROXY"]

    argv = harness.build_command(
        config, make_installed(), instruction="fix the bug", harness_model="served"
    )
    assert argv[0] == "/opt/harness/pi"
    assert argv[argv.index("--mode") + 1] == "json"
    assert "--no-session" in argv
    assert argv[argv.index("--agent-dir") + 1] == "/tmp/harness/pi-agent"
    assert argv[argv.index("--provider") + 1] == "benchmark"
    assert argv[argv.index("--model") + 1] == "served"
    assert argv[argv.index("--tools") + 1] == "read,bash,edit,write"
    assert argv[argv.index("--thinking") + 1] == "off"
    assert "--no-extensions" in argv
    assert "--no-approve" in argv
    # extra_args stay ahead of the positional prompt.
    assert argv[-1] == "fix the bug"
    assert argv[-3:-1] == ["--session-name", "smoke"]


def test_install_copy_mode_copies_binary(tmp_path: Path) -> None:
    distribution = make_distribution(tmp_path)
    workspace = FakeWorkspace(
        result_for=lambda command: command_result(stdout="1.10.0")
    )
    installed = PiHarness().install(
        cast(Any, workspace), distribution, HarnessConfig(dist_mode="copy")
    )
    assert installed.binary_path == "/opt/harness/pi"
    assert installed.version == "1.10.0"
    assert [remote for _, remote in workspace.copied] == ["/opt/harness/pi"]
    version_call = next(call for call in workspace.calls if "--version" in call)
    assert version_call.startswith(
        "HOME=/tmp/harness/home PI_CODING_AGENT_DIR=/tmp/harness/pi-agent"
    )


def test_install_reports_missing_mount_payload(tmp_path: Path) -> None:
    distribution = make_distribution(tmp_path)
    workspace = FakeWorkspace()
    with pytest.raises(RolloutManagerError, match="distribution mount"):
        PiHarness().install(
            cast(Any, workspace),
            distribution,
            HarnessConfig(dist_mode="mount"),
        )


def test_install_reports_unrunnable_binary(tmp_path: Path) -> None:
    distribution = make_distribution(tmp_path)
    workspace = FakeWorkspace(
        result_for=lambda command: (
            command_result(stderr="GLIBC_2.28 not found", exit_code=127)
            if "--version" in command
            else command_result()
        )
    )
    with pytest.raises(RolloutManagerError, match="does not run"):
        PiHarness().install(
            cast(Any, workspace), distribution, HarnessConfig(dist_mode="copy")
        )


def test_run_writes_configs_and_parses_settled(tmp_path: Path) -> None:
    workspace = FakeWorkspace()
    log_path = tmp_path / "harness.jsonl"
    events = [
        {"type": "session", "version": 3, "id": "s-1"},
        {"type": "agent_start"},
        {
            "type": "turn_end",
            "message": {"role": "assistant", "stopReason": "stop"},
        },
        {"type": "agent_end", "messages": [], "willRetry": False},
        {"type": "agent_settled", "aborted": False},
    ]
    log_path.write_text("\n".join(json.dumps(event) for event in events) + "\n")

    def run_streaming(argv, **kwargs):
        from benchmarks.utils.harnesses.workspace import ProcessOutcome

        return ProcessOutcome(
            exit_code=0,
            duration_seconds=1.0,
            timed_out=False,
            log_path=str(log_path),
            tail="",
        )

    workspace.run_streaming = run_streaming  # type: ignore[method-assign]
    harness = PiHarness()
    result = harness.run(
        cast(Any, workspace),
        HarnessConfig(name="pi", version="1.10.0"),
        make_installed(),
        proxy_url="http://proxy",
        harness_model="served",
        instruction="fix it",
        max_turns=10,
        repo_path="/testbed",
        log_path=str(log_path),
        timeout_sec=60,
    )
    models = json.loads(workspace.written["/tmp/harness/pi-agent/models.json"])
    assert models["providers"]["benchmark"]["models"][0]["id"] == "served"
    settings = json.loads(workspace.written["/tmp/harness/pi-agent/settings.json"])
    assert settings["defaultProvider"] == "benchmark"
    assert workspace.written["/tmp/harness/task.txt"] == "fix it"
    assert result.exit_code == 0
    assert result.result_event is not None
    assert result.result_event["type"] == "agent_settled"
    assert result.result_event["stop_reason"] == "stop"


def test_parse_pi_json_result_settled_and_errors(tmp_path: Path) -> None:
    log = tmp_path / "run.jsonl"
    log.write_text(
        "not json\n"
        + json.dumps({"type": "agent_end", "messages": []})
        + "\n"
        + json.dumps({"type": "agent_settled", "aborted": False})
        + "\n"
    )
    assert parse_pi_json_result(log) == {
        "type": "agent_settled",
        "aborted": False,
    }

    log.write_text(
        json.dumps({"type": "agent_end", "messages": []})
        + "\n"
        + json.dumps({"type": "agent_settled", "aborted": True})
        + "\n"
    )
    assert parse_pi_json_result(log) == {
        "type": "agent_settled",
        "aborted": True,
    }

    # --mode json exits 0 on a failed model call; the stop reason carries it.
    log.write_text(
        json.dumps(
            {
                "type": "turn_end",
                "message": {
                    "role": "assistant",
                    "stopReason": "error",
                    "errorMessage": "Connection error",
                },
            }
        )
        + "\n"
        + json.dumps({"type": "agent_settled", "aborted": False})
        + "\n"
    )
    result = parse_pi_json_result(log)
    assert result is not None
    assert result["stop_reason"] == "error"
    assert result["error_message"] == "Connection error"

    log.write_text("no events\n")
    assert parse_pi_json_result(log) is None
