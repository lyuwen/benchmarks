"""Tests for DeNovoSWE prompt rendering."""

from __future__ import annotations

from pathlib import Path

from benchmarks.denovoswe.run_infer import get_instruction
from benchmarks.utils.models import EvalMetadata
from openhands.sdk.critic import PassCritic
from openhands.sdk.llm import LLM


_PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _metadata(prompt_name: str) -> EvalMetadata:
    llm = LLM(
        model="litellm_proxy/anthropic/claude-sonnet-4",
        base_url="http://127.0.0.1:9/",
        api_key="test-key",
    )
    return EvalMetadata(
        llm=llm,
        dataset="thirdparty/DeNovoSWE/denovoswe_public-sample100.jsonl",
        dataset_split="train",
        max_iterations=10,
        eval_output_dir="/tmp/denovoswe-tests",
        details={},
        prompt_path=str((_PROMPT_DIR / prompt_name).resolve()),
        critic=PassCritic(),
    )


def _instance() -> dict:
    return {
        "instance_id": "owner_repo_pr1",
        "workdir": "/workspace/repo",
        "repo_path": "/workspace/repo/",
        "repo": "owner/repo",
        "user": "owner",
        "parent_commit": "abc123",
        "document": "# Specification\n\nImplement `pkg.mod.func`.",
        "installed_packages": "pytest==8.4.2\nsetuptools==69.0.0",
    }


def test_default_prompt_inlines_spec_and_environment() -> None:
    instruction = get_instruction(
        instance=_instance(),
        metadata=_metadata("default.j2"),
        workspace_path="/workspace",
    )
    assert "Implement `pkg.mod.func`." in instruction
    assert "pytest==8.4.2" in instruction
    assert "/workspace/repo/" in instruction
    assert "ANTI_CHEAT_CONSTRAINT" in instruction
    # Jinja leftovers are a sign of a broken template.
    assert "{{" not in instruction
    assert "{%" not in instruction


def test_harness_prompt_extends_default_prompt() -> None:
    instruction = get_instruction(
        instance=_instance(),
        metadata=_metadata("harness-default.j2"),
        workspace_path="/workspace",
    )
    assert "Implement `pkg.mod.func`." in instruction
    assert "<harness_instructions>" in instruction
    assert "end your turn" in instruction
