"""The psf/requests local-httpbin addon must reach every SWE-bench agent path."""

from __future__ import annotations

from typing import cast

from benchmarks.swebench.run_infer import prepare_httpbin_if_needed
from benchmarks.utils.models import EvalInstance
from openhands.sdk.workspace import RemoteWorkspace


class _FakeWorkspace:
    def __init__(self) -> None:
        self.commands: list[str] = []

    def execute_command(self, command: str):  # noqa: ANN201 - test fake
        self.commands.append(command)

        class _Result:
            exit_code = 0
            stdout = "ok"
            stderr = ""

        return _Result()


def test_psf_requests_runs_httpbin_setup(monkeypatch) -> None:
    monkeypatch.setattr(
        "benchmarks.swebench.run_infer.make_httpbin_setup_commands",
        lambda: ["setup-1", "setup-2"],
    )
    workspace = _FakeWorkspace()
    prepare_httpbin_if_needed(
        cast(RemoteWorkspace, workspace),
        EvalInstance(id="psf__requests-1", data={"repo": "psf/requests"}),
    )
    assert workspace.commands == ["setup-1", "setup-2"]


def test_other_repos_skip_httpbin_setup(monkeypatch) -> None:
    monkeypatch.setattr(
        "benchmarks.swebench.run_infer.make_httpbin_setup_commands",
        lambda: ["setup-1"],
    )
    workspace = _FakeWorkspace()
    prepare_httpbin_if_needed(
        cast(RemoteWorkspace, workspace),
        EvalInstance(id="django__django-1", data={"repo": "django/django"}),
    )
    assert workspace.commands == []
