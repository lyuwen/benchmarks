"""Routing / rollout keys shared by every inference mode.

A routing key (also called a rollout key) is a fresh identifier attached to every
model request of one rollout. Gateways such as SGLang Model Gateway and
llm-proxy use it to pin a rollout to the same backend worker, so its prefix cache
stays warm. The two default headers are:

- ``X-SMG-Routing-Key``: router affinity;
- ``X-Session-ID``: gateway/runtime session correlation.

Routing keys are **on by default** for OpenHands SDK agents, mini-swe-agent
rollouts and blackbox harness runs. Configuration is via environment variables:

- ``OH_ROUTING_KEY_ENABLED``: set to ``0``/``false``/``no``/``off`` to disable.
  Unset (or an empty value) keeps it enabled.
- ``OH_ROUTING_KEY_PREFIX``: prefix of generated keys, default ``rollout-``.
  Set it to an empty string to omit the prefix.
- ``OH_ROUTING_KEY_HEADERS``: comma-separated extra header names set to the key
  in addition to the two defaults. Duplicates are ignored case-insensitively.

Keys are generated per rollout as ``<prefix><32 hex chars>``.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Mapping
from typing import Any


DEFAULT_ROUTING_KEY_HEADERS: tuple[str, ...] = (
    "X-SMG-Routing-Key",
    "X-Session-ID",
)
DEFAULT_ROUTING_KEY_PREFIX = "rollout-"

ROUTING_KEY_ENABLED_ENV = "OH_ROUTING_KEY_ENABLED"
ROUTING_KEY_PREFIX_ENV = "OH_ROUTING_KEY_PREFIX"
ROUTING_KEY_HEADERS_ENV = "OH_ROUTING_KEY_HEADERS"

_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def routing_key_enabled() -> bool:
    """Whether routing keys should be injected/refreshed (default: enabled)."""
    raw = os.environ.get(ROUTING_KEY_ENABLED_ENV)
    if raw is None:
        return True
    value = raw.strip().lower()
    if not value:
        return True
    return value not in _FALSE_VALUES


def routing_key_prefix() -> str:
    """Prefix for newly generated routing keys (default: ``rollout-``)."""
    raw = os.environ.get(ROUTING_KEY_PREFIX_ENV)
    if raw is None:
        return DEFAULT_ROUTING_KEY_PREFIX
    return raw


def routing_key_headers() -> tuple[str, ...]:
    """Header names that receive the routing key.

    Always includes both defaults; ``OH_ROUTING_KEY_HEADERS`` may append extra
    header names.
    """
    headers = list(DEFAULT_ROUTING_KEY_HEADERS)
    seen = {header.lower() for header in headers}
    raw = os.environ.get(ROUTING_KEY_HEADERS_ENV) or ""
    for piece in raw.split(","):
        name = piece.strip()
        if not name or name.lower() in seen:
            continue
        headers.append(name)
        seen.add(name.lower())
    return tuple(headers)


def generate_routing_key() -> str:
    """Generate a fresh routing key with the configured prefix."""
    return f"{routing_key_prefix()}{uuid.uuid4().hex}"


def maybe_generate_routing_key() -> str | None:
    """Generate a fresh routing key unless routing keys are disabled."""
    if not routing_key_enabled():
        return None
    return generate_routing_key()


def apply_routing_key_headers(
    headers: Mapping[str, str] | None,
    key: str,
    *,
    names: tuple[str, ...] | None = None,
) -> dict[str, str]:
    """Set every routing header to ``key``, preserving unrelated headers.

    Existing entries matching a routing header name case-insensitively are
    replaced with the canonical header name from ``names``.
    """
    active = tuple(names) if names is not None else routing_key_headers()
    replaced = {name.lower() for name in active}
    merged = {
        name: value
        for name, value in (headers or {}).items()
        if name.lower() not in replaced
    }
    for name in active:
        merged[name] = key
    return merged


def apply_routing_key_to_llm(llm: Any, key: str | None = None) -> str | None:
    """Ensure an OpenHands ``LLM`` sends the routing headers for one rollout.

    The headers are merged into the effective extra-headers location: into
    ``litellm_params["extra_headers"]`` when that mapping exists (it takes
    precedence in the SDK request options), otherwise into ``extra_headers``.

    Returns the applied key, or ``None`` when routing keys are disabled (the LLM
    config is then left untouched).
    """
    if not routing_key_enabled():
        return None
    active_key = key or generate_routing_key()
    litellm_params = getattr(llm, "litellm_params", None)
    if isinstance(litellm_params, dict) and "extra_headers" in litellm_params:
        existing = litellm_params.get("extra_headers")
        updated_params = dict(litellm_params)
        updated_params["extra_headers"] = apply_routing_key_headers(
            existing if isinstance(existing, dict) else None, active_key
        )
        llm.litellm_params = updated_params
        return active_key
    existing_top = getattr(llm, "extra_headers", None)
    llm.extra_headers = apply_routing_key_headers(
        existing_top if isinstance(existing_top, dict) else None,
        active_key,
    )
    return active_key


def apply_routing_key_to_extra_headers(
    kwargs: dict[str, Any], key: str | None = None
) -> str | None:
    """Ensure ``kwargs["extra_headers"]`` carries the routing headers.

    Used by the mini-swe-agent LiteLLM adapter, whose request kwargs are built
    before the model instance. Returns the applied key, or ``None`` when routing
    keys are disabled (``kwargs`` is then left untouched).
    """
    if not routing_key_enabled():
        return None
    active_key = key or generate_routing_key()
    existing = kwargs.get("extra_headers")
    kwargs["extra_headers"] = apply_routing_key_headers(
        existing if isinstance(existing, dict) else None,
        active_key,
    )
    return active_key
