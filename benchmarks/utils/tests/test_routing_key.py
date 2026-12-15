"""Tests for the shared routing/rollout key configuration and helpers."""

from __future__ import annotations

import pytest

from benchmarks.utils.routing_key import (
    DEFAULT_ROUTING_KEY_HEADERS,
    DEFAULT_ROUTING_KEY_PREFIX,
    ROUTING_KEY_ENABLED_ENV,
    ROUTING_KEY_HEADERS_ENV,
    ROUTING_KEY_PREFIX_ENV,
    apply_routing_key_headers,
    apply_routing_key_to_extra_headers,
    apply_routing_key_to_llm,
    generate_routing_key,
    maybe_generate_routing_key,
    routing_key_enabled,
    routing_key_headers,
    routing_key_prefix,
)
from openhands.sdk import LLM


def clear_routing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        ROUTING_KEY_ENABLED_ENV,
        ROUTING_KEY_PREFIX_ENV,
        ROUTING_KEY_HEADERS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def make_llm(**overrides) -> LLM:
    config = {
        "model": "openai/gpt-4o-mini",
        "api_key": "sk-test",
        "base_url": "http://localhost:1/v1",
    }
    config.update(overrides)
    return LLM.model_validate(config)


def test_defaults_are_enabled_with_both_headers(monkeypatch) -> None:
    clear_routing_env(monkeypatch)

    assert routing_key_enabled() is True
    assert routing_key_prefix() == DEFAULT_ROUTING_KEY_PREFIX
    assert routing_key_headers() == DEFAULT_ROUTING_KEY_HEADERS
    assert DEFAULT_ROUTING_KEY_HEADERS == ("X-SMG-Routing-Key", "X-Session-ID")

    key = generate_routing_key()
    assert key.startswith(DEFAULT_ROUTING_KEY_PREFIX)
    assert len(key) == len(DEFAULT_ROUTING_KEY_PREFIX) + 32


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "off", " 0 "])
def test_enabled_env_false_values_disable(monkeypatch, value: str) -> None:
    clear_routing_env(monkeypatch)
    monkeypatch.setenv(ROUTING_KEY_ENABLED_ENV, value)

    assert routing_key_enabled() is False
    assert maybe_generate_routing_key() is None


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", ""])
def test_enabled_env_truthy_values_keep_enabled(monkeypatch, value: str) -> None:
    clear_routing_env(monkeypatch)
    monkeypatch.setenv(ROUTING_KEY_ENABLED_ENV, value)

    assert routing_key_enabled() is True
    assert maybe_generate_routing_key() is not None


def test_prefix_env_overrides_default(monkeypatch) -> None:
    clear_routing_env(monkeypatch)
    monkeypatch.setenv(ROUTING_KEY_PREFIX_ENV, "eval-")

    assert routing_key_prefix() == "eval-"
    assert generate_routing_key().startswith("eval-")


def test_empty_prefix_env_removes_prefix(monkeypatch) -> None:
    clear_routing_env(monkeypatch)
    monkeypatch.setenv(ROUTING_KEY_PREFIX_ENV, "")

    key = generate_routing_key()
    assert key == key.strip()
    assert "-" not in key
    assert len(key) == 32


def test_headers_env_appends_without_duplicating(monkeypatch) -> None:
    clear_routing_env(monkeypatch)
    monkeypatch.setenv(
        ROUTING_KEY_HEADERS_ENV,
        " X-Custom , x-custom , X-SMG-Routing-Key , , X-Other ",
    )

    assert routing_key_headers() == (
        "X-SMG-Routing-Key",
        "X-Session-ID",
        "X-Custom",
        "X-Other",
    )


def test_apply_routing_key_headers_overwrites_routing_names() -> None:
    merged = apply_routing_key_headers(
        {
            "x-smg-routing-key": "stale",
            "X-Session-ID": "stale-session",
            "X-Test": "1",
        },
        "rerun-key",
        names=("X-SMG-Routing-Key", "X-Session-ID", "X-Custom"),
    )

    assert merged == {
        "X-Test": "1",
        "X-SMG-Routing-Key": "rerun-key",
        "X-Session-ID": "rerun-key",
        "X-Custom": "rerun-key",
    }


def test_apply_routing_key_to_llm_updates_top_level_headers(monkeypatch) -> None:
    clear_routing_env(monkeypatch)
    llm = make_llm(
        extra_headers={"anthropic-beta": "flag", "X-SMG-Routing-Key": "stale"}
    )

    key = apply_routing_key_to_llm(llm, "rollout-fixed")

    assert key == "rollout-fixed"
    assert llm.extra_headers == {
        "anthropic-beta": "flag",
        "X-SMG-Routing-Key": "rollout-fixed",
        "X-Session-ID": "rollout-fixed",
    }
    assert llm.litellm_params == {}


def test_apply_routing_key_to_llm_updates_litellm_params_when_present(
    monkeypatch,
) -> None:
    clear_routing_env(monkeypatch)
    llm = make_llm(
        litellm_params={
            "extra_headers": {"X-Custom": "kept", "X-Session-ID": "stale"},
            "drop_params": True,
        }
    )

    key = apply_routing_key_to_llm(llm, "rollout-fixed")

    assert key == "rollout-fixed"
    assert llm.litellm_params["extra_headers"] == {
        "X-Custom": "kept",
        "X-SMG-Routing-Key": "rollout-fixed",
        "X-Session-ID": "rollout-fixed",
    }
    assert llm.litellm_params["drop_params"] is True
    assert llm.extra_headers is None


def test_apply_routing_key_to_llm_handles_null_litellm_extra_headers(
    monkeypatch,
) -> None:
    clear_routing_env(monkeypatch)
    llm = make_llm(
        litellm_params={"extra_headers": None, "drop_params": True},
        extra_headers={"X-Top-Level": "ignored"},
    )

    key = apply_routing_key_to_llm(llm, "rollout-fixed")

    assert key == "rollout-fixed"
    assert llm.litellm_params == {
        "extra_headers": {
            "X-SMG-Routing-Key": "rollout-fixed",
            "X-Session-ID": "rollout-fixed",
        },
        "drop_params": True,
    }
    assert llm.extra_headers == {"X-Top-Level": "ignored"}


def test_apply_routing_key_to_llm_creates_headers_and_generates_key(
    monkeypatch,
) -> None:
    clear_routing_env(monkeypatch)
    llm = make_llm()

    key = apply_routing_key_to_llm(llm)

    assert key is not None
    assert key.startswith(DEFAULT_ROUTING_KEY_PREFIX)
    assert llm.extra_headers == {
        "X-SMG-Routing-Key": key,
        "X-Session-ID": key,
    }


def test_apply_routing_key_to_llm_respects_disable_and_extra_headers(
    monkeypatch,
) -> None:
    clear_routing_env(monkeypatch)
    monkeypatch.setenv(ROUTING_KEY_HEADERS_ENV, "X-Custom")
    llm = make_llm(extra_headers={"X-Test": "1"})

    key = apply_routing_key_to_llm(llm, "rollout-fixed")
    assert key == "rollout-fixed"
    assert llm.extra_headers == {
        "X-Test": "1",
        "X-SMG-Routing-Key": "rollout-fixed",
        "X-Session-ID": "rollout-fixed",
        "X-Custom": "rollout-fixed",
    }

    monkeypatch.setenv(ROUTING_KEY_ENABLED_ENV, "0")
    llm_static = make_llm(extra_headers={"X-SMG-Routing-Key": "static"})
    assert apply_routing_key_to_llm(llm_static, "ignored") is None
    assert llm_static.extra_headers == {"X-SMG-Routing-Key": "static"}


def test_apply_routing_key_to_extra_headers_default_on(monkeypatch) -> None:
    clear_routing_env(monkeypatch)
    kwargs: dict[str, object] = {"extra_headers": {"X-Test": "1"}}

    key = apply_routing_key_to_extra_headers(kwargs, "rollout-1")

    assert key == "rollout-1"
    assert kwargs["extra_headers"] == {
        "X-Test": "1",
        "X-SMG-Routing-Key": "rollout-1",
        "X-Session-ID": "rollout-1",
    }

    generated = {}
    key = apply_routing_key_to_extra_headers(generated)
    assert key is not None
    assert generated["extra_headers"] == {
        "X-SMG-Routing-Key": key,
        "X-Session-ID": key,
    }


def test_apply_routing_key_to_extra_headers_disabled_is_noop(monkeypatch) -> None:
    clear_routing_env(monkeypatch)
    monkeypatch.setenv(ROUTING_KEY_ENABLED_ENV, "0")
    kwargs: dict[str, object] = {"extra_headers": {"X-Test": "1"}}

    assert apply_routing_key_to_extra_headers(kwargs, "rollout-1") is None
    assert kwargs == {"extra_headers": {"X-Test": "1"}}

    empty: dict[str, object] = {}
    assert apply_routing_key_to_extra_headers(empty, "rollout-1") is None
    assert empty == {}
