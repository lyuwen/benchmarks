"""Regression test for the extracted SWE-bench checkout preparation helper."""

from typing import cast

from benchmarks.swebench.run_infer import (
    SWEBenchEvaluation,
    build_testbed_link_command,
)
from benchmarks.utils.models import EvalInstance
from benchmarks.utils.tests.fakes import FakeWorkspace
from openhands.sdk.workspace import RemoteWorkspace


def test_prepare_repo_copies_links_and_resets_testbed() -> None:
    workspace = FakeWorkspace()
    instance = EvalInstance(
        id="django__django-1",
        data={"repo": "django/django", "base_commit": "abc"},
    )

    evaluator = cast(SWEBenchEvaluation, object())
    repo_path = SWEBenchEvaluation.prepare_repo(
        evaluator, cast(RemoteWorkspace, workspace), instance
    )

    assert repo_path == "/workspace/django/"
    assert instance.data["repo_path"] == "/workspace/django/"
    commands = workspace.commands
    assert (
        commands[0]
        == "mkdir -p /workspace/django/ ; cp -r /testbed/. /workspace/django/"
    )
    assert commands[1] == build_testbed_link_command("/workspace/django/")
    assert commands[2] == "cd /workspace/django/ ; git reset --hard"


def test_prepare_repo_resets_to_requested_baseline() -> None:
    workspace = FakeWorkspace()
    instance = EvalInstance(
        id="scikit-learn__scikit-learn-13439",
        data={
            "repo": "scikit-learn/scikit-learn",
            "base_commit": "a62775e99f2a5ea3d51db7160fad783f6cd8a4c5",
        },
    )

    evaluator = cast(SWEBenchEvaluation, object())
    SWEBenchEvaluation.prepare_repo(
        evaluator,
        cast(RemoteWorkspace, workspace),
        instance,
        checkout_commit="a62775e99f2a5ea3d51db7160fad783f6cd8a4c5",
    )

    assert workspace.commands[2] == (
        "cd /workspace/scikit-learn/ ; git reset --hard "
        "a62775e99f2a5ea3d51db7160fad783f6cd8a4c5"
    )


def test_testbed_link_command_is_root_and_sudo_tolerant() -> None:
    command = build_testbed_link_command("/workspace/my repo/")
    # Works as root without sudo, and falls back to non-interactive sudo only
    # when the current identity cannot replace /testbed.
    assert "id -u" in command
    assert "command -v sudo" in command
    assert "sudo -n rm -rf /testbed" in command
    assert "ln -s '/workspace/my repo/' /testbed" in command
    assert "test -d /testbed/" in command
