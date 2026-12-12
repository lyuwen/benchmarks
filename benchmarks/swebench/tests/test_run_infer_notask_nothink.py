"""Tests for the restricted-tool SWE-bench entry point.

The variant differs from ``run_infer.py`` only in the tool set exposed to the
model, so these tests pin exactly that: the restricted tool list, the absence of
the think/task-tracker tools, and the delegation from the variant's ``main`` to
the shared runner.
"""

import importlib
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest
from pydantic import SecretStr

from benchmarks.swebench import run_infer
from benchmarks.utils.models import EvalMetadata
from openhands.sdk import LLM
from openhands.sdk.critic import PassCritic
from openhands.tools.preset.default import get_default_tools
from openhands.tools.preset.legacy import ExecuteBashTool, StrReplaceEditorTool


VARIANT_MODULE = "benchmarks.swebench.run_infer-notask-nothink"


def _variant_module() -> ModuleType:
    return importlib.import_module(VARIANT_MODULE)


def _variant() -> type[run_infer.SWEBenchEvaluation]:
    cls = getattr(_variant_module(), "SWEBenchNoTaskNoThinkEvaluation")
    assert isinstance(cls, type)
    assert issubclass(cls, run_infer.SWEBenchEvaluation)
    return cast(type[run_infer.SWEBenchEvaluation], cls)


def _metadata(output_dir: Path) -> EvalMetadata:
    return EvalMetadata(
        llm=LLM(
            model="openai/gpt-4o-mini",
            api_key=SecretStr("sk-test"),
            base_url="http://localhost:1/v1",
        ),
        dataset="test/swebench",
        max_iterations=7,
        eval_output_dir=str(output_dir),
        details={},
        prompt_path=str(Path(__file__).parent.parent / "prompts" / "default.j2"),
        critic=PassCritic(),
        workspace_type="docker",
    )


def _evaluator(
    tmp_path: Path, *, use_legacy_tools: bool = False
) -> run_infer.SWEBenchEvaluation:
    return _variant()(
        metadata=_metadata(tmp_path),
        num_workers=1,
        use_legacy_tools=use_legacy_tools,
    )


def test_restricted_agent_has_only_editor_bash_and_finish(tmp_path: Path) -> None:
    agent = _evaluator(tmp_path).build_agent()

    assert [tool.name for tool in agent.tools] == [
        StrReplaceEditorTool.name,
        ExecuteBashTool.name,
    ]
    # ThinkTool is excluded too, so FinishTool is the only built-in tool.
    assert agent.include_default_tools == ["FinishTool"]


def test_restricted_agent_ignores_use_legacy_tools_flag(tmp_path: Path) -> None:
    # The shared parser still accepts --use-legacy-tools; the variant fixes the
    # tool set regardless so both values must produce the restricted agent.
    agent = _evaluator(tmp_path, use_legacy_tools=True).build_agent()

    assert [tool.name for tool in agent.tools] == [
        StrReplaceEditorTool.name,
        ExecuteBashTool.name,
    ]
    assert agent.include_default_tools == ["FinishTool"]


def test_base_runner_tool_set_is_unchanged(tmp_path: Path) -> None:
    evaluator = run_infer.SWEBenchEvaluation(
        metadata=_metadata(tmp_path), num_workers=1
    )
    agent = evaluator.build_agent()

    assert [tool.name for tool in agent.tools] == [
        tool.name for tool in get_default_tools(enable_browser=False)
    ]
    assert "ThinkTool" in agent.include_default_tools


def test_main_delegates_to_shared_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _variant_module()
    seen: list[type[run_infer.SWEBenchEvaluation]] = []
    monkeypatch.setattr(module, "swebench_main", seen.append)

    module.main()

    assert seen == [_variant()]
