"""Tests for the DeNovoSWE judge wiring and host-side helpers."""

from __future__ import annotations

import argparse

import pytest

from benchmarks.denovoswe import judge as judge_module
from benchmarks.denovoswe.judge import (
    DeNovoSWEJudge,
    _as_str_list,
    _decode_binary_archive,
    resolve_image_url,
)
from benchmarks.utils.execution_judge import create_judge, get_registered_judges


def test_judge_is_registered() -> None:
    assert "denovoswe" in get_registered_judges()


def test_create_judge_forwards_docker_image_prefix() -> None:
    args = argparse.Namespace(
        judge="denovoswe",
        judge_timeout=1800,
        judge_rm_image=False,
        judge_force_rebuild=False,
        docker_image_prefix="mirror.example.org/team",
    )
    judge = create_judge(args)
    assert isinstance(judge, DeNovoSWEJudge)
    assert judge.docker_image_prefix == "mirror.example.org/team"


def test_resolve_image_url() -> None:
    assert resolve_image_url("aweaiteam/denovoswe:inst1", None) == (
        "aweaiteam/denovoswe:inst1"
    )
    assert (
        resolve_image_url("aweaiteam/denovoswe:inst1", "mirror.example.org")
        == "mirror.example.org/denovoswe:inst1"
    )


def test_as_str_list_handles_native_and_json_fields() -> None:
    assert _as_str_list(["a", "b"]) == ["a", "b"]
    assert _as_str_list('["a", "b"]') == ["a", "b"]
    assert _as_str_list("single") == ["single"]
    assert _as_str_list(None) == []


def test_decode_binary_archive() -> None:
    assert _decode_binary_archive("", "inst") is None
    assert _decode_binary_archive("aGVsbG8=", "inst") == b"hello"
    assert _decode_binary_archive("not-base64!!", "inst") is None


def test_empty_patch_is_false_without_docker() -> None:
    judge = DeNovoSWEJudge()
    assert (
        judge.judge(
            instance_id="owner_repo_pr1",
            git_patch="",
            instance_data={},
        )
        is False
    )


def test_missing_docker_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_module.shutil, "which", lambda _name: None)
    judge = DeNovoSWEJudge()
    result = judge.judge(
        instance_id="owner_repo_pr1",
        git_patch="diff --git a/x b/x\n",
        instance_data={
            "image_url": "aweaiteam/denovoswe:inst1",
            "workdir": "/workspace/repo",
            "parent_commit": "abc123",
        },
    )
    assert result is None
