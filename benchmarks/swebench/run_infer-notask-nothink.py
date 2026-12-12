"""SWE-bench inference with a restricted legacy tool set.

Identical to :mod:`benchmarks.swebench.run_infer` except for the tools exposed to
the model: the legacy ``str_replace_editor`` and ``execute_bash`` tools plus the
built-in ``FinishTool``, and nothing else. ``get_legacy_tools`` additionally
ships the task-tracker tool, and the agent's default tool list adds the built-in
think tool - so this variant drops both the task tracker and the think tool. The
tool set mirrors ``benchmarks/swerebenchv2/run_infer-no-think-no-task.py``.

Everything else is inherited from ``SWEBenchEvaluation``: image resolution,
workspace provisioning, the ``/testbed`` checkout, the judge, fake-user
responses, and history/JSONL export stay byte-for-byte the same as the base
runner.

Usage::

    uv run python -m benchmarks.swebench.run_infer-notask-nothink \
        .llm_config/model.json \
        --dataset princeton-nlp/SWE-bench_Verified --split test \
        --workspace docker --n-limit 10 --num-workers 4 \
        --max-attempts 1 --judge swebench
"""

from benchmarks.swebench.run_infer import (
    SWEBenchEvaluation,
    main as swebench_main,
)
from benchmarks.utils.condenser import get_condenser
from openhands.sdk import Agent
from openhands.tools.preset.legacy import (
    ExecuteBashTool,
    StrReplaceEditorTool,
    Tool,
    register_legacy_tools,
)


class SWEBenchNoTaskNoThinkEvaluation(SWEBenchEvaluation):
    """SWE-bench evaluation with the no-think/no-task-tracker tool set.

    The inherited ``--use-legacy-tools`` flag is accepted for CLI compatibility
    with ``run_infer.py`` but has no effect: the tool set is fixed here.
    """

    def build_agent(self) -> Agent:
        """Build an agent limited to the editor, bash, and finish tools."""
        register_legacy_tools(enable_browser=False)
        tools = [
            Tool(name=StrReplaceEditorTool.name),
            Tool(name=ExecuteBashTool.name),
        ]
        return Agent(
            llm=self.metadata.llm,
            tools=tools,
            system_prompt_kwargs={"cli_mode": True},
            condenser=get_condenser(
                self.metadata.condenser,
                self.metadata.llm,
                self.metadata.condenser_config,
            ),
            include_default_tools=["FinishTool"],
        )


def main() -> None:
    swebench_main(SWEBenchNoTaskNoThinkEvaluation)


if __name__ == "__main__":
    main()
