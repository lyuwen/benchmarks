#!/usr/bin/env python3
"""Diagnose reasoning replay in a rollout export (Responses vs Chat-Completions).

Blackbox harness runs capture each turn twice in different forms:

* ``turns[].request`` is the **effective Chat-Completions payload sent to the
  model backend** (after protocol conversion and ``--request-params`` overlay),
  so a missing ``reasoning_content`` there means the model never saw it.
* A trajectory's ``messages`` are rendered as strict Chat-Completions messages;
  provider reasoning lives separately in the message-aligned
  ``reasoning_content`` array (so its absence from ``messages`` is normal).

For Responses-API harnesses (Codex) the proxy must convert the ``reasoning``
items the client replays back into ``reasoning_content`` on the corresponding
assistant messages. This script reports, per trajectory, whether the model's
reasoning is present in token usage / responses and whether it is forwarded in
the requests, and prints the per-turn detail that pinpoints a conversion drop.

Usage::

    uv run python scripts/diagnose_rollout_reasoning.py \\
        <rollout-export.json | rollout-export.json.gz> [more exports ...]

    # per-turn table and reasoning preview
    uv run python scripts/diagnose_rollout_reasoning.py <export.json> \\
        --turns --preview-chars 120
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any


def load_export(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _reasoning_text(message: dict[str, Any]) -> str:
    value = message.get("reasoning_content")
    return value if isinstance(value, str) else ""


def _preview(text: str, limit: int) -> str:
    if not text:
        return ""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else f"{flat[:limit]}..."


def _assistant_message_counts(
    request: dict[str, Any],
) -> tuple[int, int]:
    assistant = 0
    with_reasoning = 0
    for message in request.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        assistant += 1
        if _reasoning_text(message):
            with_reasoning += 1
    return assistant, with_reasoning


def _reasoning_tokens(usage: dict[str, Any]) -> int:
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        value = details.get("reasoning_tokens")
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def diagnose(path: Path, *, show_turns: bool, preview_chars: int) -> bool:
    """Print one report; return True when reasoning replay looks healthy."""
    export = load_export(path)
    metadata = _as_dict(export.get("metadata"))
    stats = _as_dict(export.get("stats"))
    print(f"=== {path}")
    harness = metadata.get("harness")
    model = metadata.get("upstream_model") or export.get("model")
    print(
        f"harness={harness} version={metadata.get('harness_version')} "
        f"model={model} requests={stats.get('requests')} "
        f"trajectories={stats.get('trajectories')}"
    )

    trajectories = export.get("trajectories") or []
    if not trajectories:
        print("  no trajectories in export")
        return False

    healthy = True
    for index, trajectory in enumerate(trajectories):
        traj = _as_dict(trajectory)
        turns = [t for t in (traj.get("turns") or []) if isinstance(t, dict)]
        protocols = sorted({str(turn.get("protocol")) for turn in turns})
        print(
            f"\n-- trajectory {index}: kind={traj.get('kind')} "
            f"protocol={','.join(protocols) or '?'} turns={len(turns)}"
        )
        if not turns:
            continue

        response_reasoning_turns = 0
        response_reasoning_chars = 0
        reasoning_tokens = 0
        request_assistant = 0
        request_assistant_with_reasoning = 0
        reasoning_samples: list[str] = []
        missing_samples: list[str] = []
        previous_reasoning = ""
        turn_rows: list[str] = []

        for turn in turns:
            request = _as_dict(turn.get("request"))
            response = _as_dict(turn.get("response"))
            usage = _as_dict(turn.get("usage"))
            response_reasoning = _reasoning_text(response)
            assistant, assistant_with = _assistant_message_counts(request)
            request_assistant += assistant
            request_assistant_with_reasoning += assistant_with
            reasoning_tokens += _reasoning_tokens(usage)
            if response_reasoning:
                response_reasoning_turns += 1
                response_reasoning_chars += len(response_reasoning)
                if len(reasoning_samples) < 2:
                    reasoning_samples.append(
                        _preview(response_reasoning, preview_chars)
                    )
            if (
                previous_reasoning
                and assistant > 0
                and assistant_with == 0
                and len(missing_samples) < 2
            ):
                missing_samples.append(
                    f"turn {turn.get('turn_index')}: {assistant} assistant "
                    f"message(s), none with reasoning_content "
                    f"(previous response reasoning: "
                    f"{_preview(previous_reasoning, preview_chars)!r})"
                )
            previous_reasoning = response_reasoning

            if show_turns:
                turn_rows.append(
                    f"  turn {str(turn.get('turn_index')):>3} "
                    f"msgs={len(request.get('messages') or []):>3} "
                    f"assistant={assistant:>2} with_reasoning={assistant_with:>2} "
                    f"resp_reasoning_chars={len(response_reasoning):>5} "
                    f"reasoning_tokens={_reasoning_tokens(usage):>4} "
                    f"finish={turn.get('finish_reason')}"
                )

        aligned = traj.get("reasoning_content") or []
        aligned_non_null = sum(1 for value in aligned if value)
        assistant_in_trajectory = sum(
            1
            for message in traj.get("messages") or []
            if isinstance(message, dict) and message.get("role") == "assistant"
        )
        print(
            f"  responses: {response_reasoning_turns}/{len(turns)} turns carry "
            f"reasoning_content ({response_reasoning_chars} chars, "
            f"{reasoning_tokens} reasoning tokens)"
        )
        print(
            f"  requests: {request_assistant} assistant message(s), "
            f"{request_assistant_with_reasoning} with reasoning_content"
        )
        print(
            f"  trajectory dump: aligned reasoning_content array has "
            f"{aligned_non_null}/{assistant_in_trajectory} assistant entries"
        )

        if response_reasoning_turns == 0:
            print(
                "  verdict: no model reasoning captured in responses "
                "(nothing to replay)"
            )
        elif request_assistant == 0:
            print(
                "  verdict: responses carry reasoning, but the requests contain "
                "no assistant history yet (single-turn or first turn only)"
            )
        elif request_assistant_with_reasoning == 0:
            healthy = False
            print(
                "  verdict: MISSING — responses carry reasoning, but no request "
                "assistant message has reasoning_content: the proxy dropped it "
                "during protocol conversion (Responses `reasoning` items are "
                "not replayed as `reasoning_content`)"
            )
        elif request_assistant_with_reasoning < request_assistant:
            print(
                "  verdict: PARTIAL — "
                f"{request_assistant_with_reasoning}/{request_assistant} request "
                "assistant messages carry reasoning_content (some turns had no "
                "prior reasoning or it was dropped)"
            )
        else:
            print(
                "  verdict: OK — every request assistant message carries "
                "reasoning_content"
            )

        if reasoning_samples:
            print("  sample response reasoning:", reasoning_samples[0])
        for sample in missing_samples:
            print("  missing replay:", sample)
        if show_turns:
            print("\n".join(turn_rows))

    return healthy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "exports",
        nargs="+",
        type=Path,
        help="Rollout export JSON (or .json.gz) to inspect",
    )
    parser.add_argument(
        "--turns",
        action="store_true",
        help="Print a per-turn table (messages, reasoning presence, tokens)",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=120,
        help="Characters of reasoning text shown in samples (default 120)",
    )
    args = parser.parse_args(argv)
    healthy = True
    for path in args.exports:
        try:
            healthy = (
                diagnose(
                    path,
                    show_turns=args.turns,
                    preview_chars=args.preview_chars,
                )
                and healthy
            )
        except (OSError, json.JSONDecodeError) as exc:
            print(f"=== {path}\nerror: {exc}", file=sys.stderr)
            healthy = False
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
