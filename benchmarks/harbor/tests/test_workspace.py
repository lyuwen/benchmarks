"""Unit tests for pure workspace helpers (no Docker required)."""

from __future__ import annotations

import pytest

from benchmarks.harbor.verifier_sandbox import rewrite_dockerfile_from
from benchmarks.harbor.workspace import (
    ExecOutcome,
    build_agent_server_env,
    cap_container_cpus,
    container_cpu_limit,
    docker_run_flags,
    has_registry_host,
    resolve_effective_workdir,
    rewrite_image_reference,
)


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("aweaiteam/calibforge:tag", False),
        ("docker.io/library/python:3.12", True),
        ("localhost/foo:tag", True),
        ("registry:5000/foo", True),
        ("busybox", False),
    ],
)
def test_has_registry_host(reference: str, expected: bool) -> None:
    assert has_registry_host(reference) is expected


def test_rewrite_image_reference_without_prefix() -> None:
    # No prefix: reference kept, repository lowercased, tag case preserved.
    assert rewrite_image_reference("aweaiteam/calibforge:Tag", None) == (
        "aweaiteam/calibforge:Tag"
    )
    qualified = "Docker.IO/library/Python:3.12"
    assert rewrite_image_reference(qualified, None) == "docker.io/library/python:3.12"


def test_rewrite_image_reference_swaps_registry_host() -> None:
    # A bare reference gets the prefix host prepended.
    assert (
        rewrite_image_reference("aweaiteam/calibforge:tag", "mirror.example.org")
        == "mirror.example.org/aweaiteam/calibforge:tag"
    )
    # A qualified reference keeps its namespace path but swaps the registry.
    assert (
        rewrite_image_reference(
            "public.ecr.aws/d3j8x8q7/swe-bench-202605:tag", "mirror.example.org"
        )
        == "mirror.example.org/d3j8x8q7/swe-bench-202605:tag"
    )
    # Digest-pinned references are rewritten the same way.
    assert (
        rewrite_image_reference(
            "docker.io/xiaomimimo/mimo@sha256:abc", "mirror.example.org"
        )
        == "mirror.example.org/xiaomimimo/mimo@sha256:abc"
    )


def test_rewrite_image_reference_swaps_registry_and_namespace() -> None:
    assert (
        rewrite_image_reference(
            "public.ecr.aws/d3j8x8q7/swe-bench-202605:tag",
            "mirror.example.org/team",
        )
        == "mirror.example.org/team/swe-bench-202605:tag"
    )
    assert (
        rewrite_image_reference("aweaiteam/calibforge:tag", "mirror.example.org/team/")
        == "mirror.example.org/team/calibforge:tag"
    )


def test_rewrite_image_reference_single_component() -> None:
    assert rewrite_image_reference("busybox", "mirror.example.org") == (
        "mirror.example.org/busybox"
    )


def test_rewrite_image_reference_rejects_invalid() -> None:
    with pytest.raises(ValueError):
        rewrite_image_reference("   ", None)
    with pytest.raises(ValueError):
        rewrite_image_reference("/", None)


def test_rewrite_dockerfile_from() -> None:
    original_image = "public.ecr.aws/d3j8x8q7/swe-bench-202605:kh77-v1.1"
    resolved = "021harbor.zero2x.org/d3j8x8q7/swe-bench-202605:kh77-v1.1"
    text = (
        "# verifier image\n"
        "FROM public.ecr.aws/d3j8x8q7/swe-bench-202605:kh77-v1.1\n"
        "COPY test.sh /tests/test.sh\n"
    )
    rewritten = rewrite_dockerfile_from(text, original_image, resolved)
    assert resolved in rewritten
    assert "public.ecr.aws" not in rewritten
    assert "COPY test.sh /tests/test.sh" in rewritten


def test_rewrite_dockerfile_from_left_untouched_when_not_matching() -> None:
    text = "FROM ${BASE_IMAGE}\nCOPY test.sh /tests/test.sh\n"
    assert rewrite_dockerfile_from(text, "other/image:tag", "mirror/x") == text


def test_resolve_effective_workdir_precedence() -> None:
    assert resolve_effective_workdir("/app", "/image") == "/app"
    assert resolve_effective_workdir(None, "/image") == "/image"
    assert resolve_effective_workdir(None, None) == "/"
    assert resolve_effective_workdir(None, "") == "/"
    assert resolve_effective_workdir("relative", None) == "/relative"


def test_docker_run_flags_include_task_settings() -> None:
    flags = docker_run_flags(
        name="harbor-agent-x",
        plugin_container_name="harbor-plugin-x",
        host_port=34567,
        platform="linux/amd64",
        env={"PATH": "/agent-server/bin:/usr/bin", "FOO": "bar"},
        cpus=2,
        memory_mb=4096,
        memory_limit="14g",
    )
    joined = " ".join(flags)
    assert "--volumes-from harbor-plugin-x" in joined
    assert "-p 34567:8000" in joined
    assert "-e FOO=bar" in joined
    assert "--cpus 2" in joined
    assert "--memory 4096m" in joined
    # Task memory wins over the fallback limit.
    assert "--memory 14g" not in joined
    assert "--platform linux/amd64" in joined
    assert ["-w", "/"] == flags[-2:]


def test_docker_run_flags_fall_back_to_memory_limit() -> None:
    flags = docker_run_flags(
        name="n",
        plugin_container_name="p",
        host_port=1,
        platform="linux/amd64",
        env={},
        cpus=None,
        memory_mb=None,
        memory_limit="14g",
    )
    assert "--memory 14g" in " ".join(flags)
    assert "--cpus" not in flags


def test_container_cpu_cap_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARBOR_MAX_CONTAINER_CPUS", raising=False)
    assert container_cpu_limit() is None
    assert cap_container_cpus(8) == 8

    monkeypatch.setenv("HARBOR_MAX_CONTAINER_CPUS", "4")
    assert container_cpu_limit() == 4
    assert cap_container_cpus(8) == 4
    assert cap_container_cpus(2) == 2
    assert cap_container_cpus(None) is None

    flags = docker_run_flags(
        name="n",
        plugin_container_name="p",
        host_port=1,
        platform="linux/amd64",
        env={},
        cpus=8,
        memory_mb=None,
        memory_limit="14g",
    )
    assert "--cpus 4" in " ".join(flags)


def test_container_cpu_cap_env_rejects_invalid_or_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARBOR_MAX_CONTAINER_CPUS", "not-a-number")
    assert container_cpu_limit() is None
    assert cap_container_cpus(8) == 8

    monkeypatch.setenv("HARBOR_MAX_CONTAINER_CPUS", "0")
    assert container_cpu_limit() is None
    assert cap_container_cpus(8) == 8


def test_build_agent_server_env_with_variant() -> None:
    env = build_agent_server_env(
        "/usr/bin:/bin",
        ("/agent-server/variants/buster/bin", "/agent-server/variants/buster/lib"),
        extra_env={"TASK_VAR": "1"},
    )
    assert env["PATH"] == (
        "/agent-server/variants/buster/bin:/agent-server/bin:/usr/bin:/bin"
    )
    assert env["LD_LIBRARY_PATH"] == (
        "/agent-server/variants/buster/lib:/agent-server/lib"
    )
    assert env["UV_PYTHON_INSTALL_DIR"] == "/agent-server/uv-managed-python"
    assert env["TASK_VAR"] == "1"


def test_build_agent_server_env_without_variant() -> None:
    env = build_agent_server_env(
        "/usr/bin", (None, None), extra_env={"OH_CONVERSATIONS_PATH": "/tmp/c"}
    )
    assert env["PATH"] == "/agent-server/bin:/usr/bin"
    assert env["LD_LIBRARY_PATH"] == "/agent-server/lib"
    assert env["OH_CONVERSATIONS_PATH"] == "/tmp/c"


def test_exec_outcome_ok() -> None:
    assert ExecOutcome("c", 0, "", "", 0.1).ok
    assert not ExecOutcome("c", 1, "", "", 0.1).ok
    assert not ExecOutcome("c", None, "", "", 0.1, timed_out=True).ok
