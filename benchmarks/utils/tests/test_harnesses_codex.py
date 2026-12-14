"""Tests for the Codex CLI adapter (no container, no model calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
import toml

from benchmarks.utils.harnesses.base import InstalledHarness, create_harness
from benchmarks.utils.harnesses.codex import (
    API_KEY_ENV,
    CAPTURE_AUTH_TOKEN,
    CodexHarness,
)
from benchmarks.utils.harnesses.config import HarnessConfig
from benchmarks.utils.harnesses.distribution import HarnessDistribution
from benchmarks.utils.harnesses.rollout import (
    RolloutManagerError,
    parse_codex_json_result,
)
from benchmarks.utils.tests.harness_fakes import FakeWorkspace, command_result


def make_installed() -> InstalledHarness:
    return InstalledHarness(
        binary_path="/opt/harness/codex",
        install_dir="/opt/harness",
        work_dir="/tmp/harness",
        settings_path="/tmp/harness/codex-home/config.toml",
        instruction_path="/tmp/harness/task.txt",
        version="codex-cli 0.177.4",
    )


def make_distribution(tmp_path: Path) -> HarnessDistribution:
    root = tmp_path / "dist"
    root.mkdir(parents=True)
    executable = root / "codex"
    executable.write_bytes(b"binary")
    return HarnessDistribution(
        harness="codex",
        version="0.177.4",
        platform="linux-x64",
        directory=root,
        binary_path=executable,
        sha256="deadbeef",
        size_bytes=6,
        files=("codex",),
    )


def test_registry_and_defaults() -> None:
    harness = create_harness("codex")
    assert isinstance(harness, CodexHarness)
    assert harness.name == "codex"
    assert (
        harness.sandbox_mode(HarnessConfig(name="codex", version="0.177.4"))
        == "danger-full-access"
    )
    assert (
        CodexHarness().sandbox_mode(
            HarnessConfig(
                name="codex", version="0.177.4", permission_mode="workspace-write"
            )
        )
        == "workspace-write"
    )
    assert (
        CodexHarness().sandbox_mode(
            HarnessConfig(
                name="codex",
                version="0.177.4",
                skip_permissions=False,
            )
        )
        == "workspace-write"
    )


def test_build_config_configures_provider_and_limits() -> None:
    config = HarnessConfig(
        name="codex",
        version="0.177.4",
        context_window=128_000,
        compaction_threshold=50,
        custom_headers={"x-custom": "value"},
        api_timeout_ms=600_000,
    )
    document = CodexHarness().build_config(
        config, proxy_url="http://host.docker.internal:34567/", harness_model="served"
    )
    assert document["model"] == "served"
    assert document["model_provider"] == "benchmark"
    assert document["sandbox_mode"] == "danger-full-access"
    assert document["approval_policy"] == "never"
    assert document["model_context_window"] == 128_000
    assert document["model_auto_compact_token_limit"] == 64_000
    assert document["analytics"] == {"enabled": False}
    assert document["features"]["multi_agent"] is False
    assert document["web_search"] == "disabled"
    provider = document["model_providers"]["benchmark"]
    assert provider["base_url"] == "http://host.docker.internal:34567/v1"
    assert provider["wire_api"] == "responses"
    assert provider["env_key"] == API_KEY_ENV
    assert provider["supports_websockets"] is False
    assert provider["request_max_retries"] == 0
    assert provider["stream_idle_timeout_ms"] == 600_000
    assert provider["http_headers"] == {"x-custom": "value"}
    # The document must round-trip through TOML (what the adapter writes).
    reloaded = toml.loads(toml.dumps(document))
    assert reloaded["model_providers"]["benchmark"]["wire_api"] == "responses"


def test_build_config_without_compaction_or_headers() -> None:
    config = HarnessConfig(
        name="codex",
        version="0.177.4",
        context_window=0,
        compaction_threshold=0,
    )
    document = CodexHarness().build_config(
        config, proxy_url="http://proxy", harness_model="served"
    )
    assert "model_context_window" not in document
    assert "model_auto_compact_token_limit" not in document
    assert "http_headers" not in document["model_providers"]["benchmark"]


def test_build_env_and_command() -> None:
    config = HarnessConfig(
        name="codex",
        version="0.177.4",
        extra_args=["--add-dir", "/testbed/.git"],
    )
    harness = CodexHarness()
    env = harness.build_env(config, proxy_url="http://proxy", harness_model="served")
    assert env["CODEX_HOME"] == "/tmp/harness/codex-home"
    assert env["HOME"] == "/tmp/harness/home"
    assert env[API_KEY_ENV] == CAPTURE_AUTH_TOKEN
    assert "host.docker.internal" in env["NO_PROXY"]

    argv = harness.build_command(
        config, make_installed(), instruction="fix the bug", harness_model="served"
    )
    assert argv[:2] == ["/opt/harness/codex", "exec"]
    assert "--json" in argv
    assert "--skip-git-repo-check" in argv
    assert argv[argv.index("--sandbox") + 1] == "danger-full-access"
    assert argv[argv.index("-m") + 1] == "served"
    # extra_args stay ahead of the positional prompt.
    assert argv[-1] == "fix the bug"
    assert argv[-3:-1] == ["--add-dir", "/testbed/.git"]


def test_install_copy_mode_copies_binary(tmp_path: Path) -> None:
    distribution = make_distribution(tmp_path)
    workspace = FakeWorkspace(
        result_for=lambda command: command_result(stdout="codex-cli 0.177.4")
    )
    installed = CodexHarness().install(
        cast(Any, workspace), distribution, HarnessConfig(dist_mode="copy")
    )
    assert installed.binary_path == "/opt/harness/codex"
    assert installed.version == "codex-cli 0.177.4"
    assert [remote for _, remote in workspace.copied] == ["/opt/harness/codex"]
    assert any("mkdir -p /tmp/harness/home" in call for call in workspace.calls)
    assert any("chmod 0755 /opt/harness/codex" in call for call in workspace.calls)


def test_install_reports_missing_mount_payload(tmp_path: Path) -> None:
    distribution = make_distribution(tmp_path)
    workspace = FakeWorkspace()
    with pytest.raises(RolloutManagerError, match="distribution mount"):
        CodexHarness().install(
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
        CodexHarness().install(
            cast(Any, workspace), distribution, HarnessConfig(dist_mode="copy")
        )


def test_run_writes_config_and_parses_turn_completed(tmp_path: Path) -> None:
    workspace = FakeWorkspace()
    log_path = tmp_path / "harness.jsonl"
    events = [
        {"type": "thread.started", "thread_id": "t-1"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {"id": "item_1", "type": "agent_message", "text": "DONE"},
        },
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}},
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
    harness = CodexHarness()
    result = harness.run(
        cast(Any, workspace),
        HarnessConfig(name="codex", version="0.177.4"),
        make_installed(),
        proxy_url="http://proxy",
        harness_model="served",
        instruction="fix it",
        max_turns=10,
        repo_path="/testbed",
        log_path=str(log_path),
        timeout_sec=60,
    )
    config_text = workspace.written["/tmp/harness/codex-home/config.toml"]
    assert 'wire_api = "responses"' in config_text
    assert workspace.written["/tmp/harness/task.txt"] == "fix it"
    assert result.exit_code == 0
    assert result.result_event is not None
    assert result.result_event["type"] == "turn.completed"
    assert result.result_event["text"] == "DONE"


def test_parse_codex_json_result_terminal_and_error(tmp_path: Path) -> None:
    log = tmp_path / "run.jsonl"
    log.write_text(
        "not json\n"
        + json.dumps({"type": "item.completed", "item": {"type": "reasoning"}})
        + "\n"
        + json.dumps(
            {"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}}
        )
        + "\n"
        + json.dumps({"type": "turn.completed", "usage": {"output_tokens": 3}})
        + "\n"
    )
    assert parse_codex_json_result(log) == {
        "type": "turn.completed",
        "usage": {"output_tokens": 3},
        "text": "ok",
    }

    log.write_text(
        json.dumps({"type": "turn.failed", "error": {"message": "boom"}}) + "\n"
    )
    assert parse_codex_json_result(log) == {
        "type": "turn.failed",
        "error": {"message": "boom"},
    }

    log.write_text("no events\n")
    assert parse_codex_json_result(log) is None
