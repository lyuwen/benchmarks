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
assistant messages. Chat-Completions harnesses (Pi, DeepSeek Harness) send
``reasoning_content`` themselves; the proxy passes their payload through
unchanged. This script reports, per trajectory, whether the model's reasoning is
present in responses/token usage and whether it is forwarded in the requests,
and attributes any missing ``reasoning_content``:

* ``conversion or replay gap`` — the response had reasoning text, but the
  assistant message sent back to the backend did not carry it;
* ``no reasoning text`` — the response itself had no reasoning text (e.g. the
  backend reported ``reasoning_tokens`` without returning reasoning text), so
  there is nothing to replay;
* ``unmatched`` — the assistant message does not correspond to any response in
  the session (e.g. a resumed/context message), so replay cannot be verified.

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


def _assistant_key(message: dict[str, Any]) -> tuple[Any, ...] | None:
    """Identity of an assistant message across response and replayed history.

    Tool-call ids are the stable link: harnesses preserve them when replaying
    history but may re-serialize tool-call arguments. Messages without tool
    calls are matched by flattened text content.
    """
    if message.get("role") != "assistant":
        return None
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        ids = tuple(
            str(call.get("id") or "") for call in calls if isinstance(call, dict)
        )
        if any(ids):
            return ("calls", ids)
    content = message.get("content")
    if isinstance(content, str):
        return ("text", content)
    return ("text", json.dumps(content, ensure_ascii=False, sort_keys=True))


def _assistant_message_counts(request: dict[str, Any]) -> tuple[int, int]:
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

        # Response-side lookup: assistant message key -> response turns.
        response_turns: dict[tuple[Any, ...], list[tuple[int, bool, str]]] = {}
        for turn in turns:
            response = _as_dict(turn.get("response"))
            key = _assistant_key(response)
            if key is None:
                continue
            response_turns.setdefault(key, []).append(
                (
                    int(turn.get("turn_index") or 0),
                    bool(_reasoning_text(response)),
                    _reasoning_text(response),
                )
            )

        response_reasoning_turns = 0
        response_reasoning_chars = 0
        reasoning_tokens = 0
        tokens_without_text: list[tuple[int, int]] = []
        reasoning_samples: list[str] = []
        request_assistant = 0
        request_assistant_with_reasoning = 0
        missing_occurrences: dict[tuple[Any, ...], int] = {}
        turn_rows: list[str] = []

        for turn in turns:
            request = _as_dict(turn.get("request"))
            response = _as_dict(turn.get("response"))
            usage = _as_dict(turn.get("usage"))
            turn_index = int(turn.get("turn_index") or 0)
            response_reasoning = _reasoning_text(response)
            tokens = _reasoning_tokens(usage)
            reasoning_tokens += tokens
            if response_reasoning:
                response_reasoning_turns += 1
                response_reasoning_chars += len(response_reasoning)
                if len(reasoning_samples) < 2:
                    reasoning_samples.append(
                        _preview(response_reasoning, preview_chars)
                    )
            elif tokens > 0:
                tokens_without_text.append((turn_index, tokens))

            assistant = 0
            assistant_with = 0
            for message in request.get("messages") or []:
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    continue
                assistant += 1
                if _reasoning_text(message):
                    assistant_with += 1
                else:
                    key = _assistant_key(message)
                    if key is not None:
                        missing_occurrences[key] = missing_occurrences.get(key, 0) + 1
            request_assistant += assistant
            request_assistant_with_reasoning += assistant_with

            if show_turns:
                turn_rows.append(
                    f"  turn {turn_index:>3} "
                    f"msgs={len(request.get('messages') or []):>3} "
                    f"assistant={assistant:>2} with_reasoning={assistant_with:>2} "
                    f"resp_reasoning_chars={len(response_reasoning):>5} "
                    f"reasoning_tokens={tokens:>4} "
                    f"finish={turn.get('finish_reason')}"
                )

        # Attribute each distinct missing assistant message to its response.
        gap_occurrences = 0
        gap_messages: list[str] = []
        no_text_occurrences = 0
        no_text_turns: set[int] = set()
        unmatched_occurrences = 0
        for key, occurrences in missing_occurrences.items():
            sources = response_turns.get(key, [])
            replayable = [source for source in sources if source[1]]
            if replayable:
                gap_occurrences += occurrences
                turn_numbers = ",".join(str(src[0]) for src in replayable)
                if len(gap_messages) < 3:
                    gap_messages.append(
                        f"{occurrences}x assistant message from response "
                        f"turn(s) {turn_numbers} "
                        f"({_preview(replayable[0][2], preview_chars)!r})"
                    )
            elif sources:
                no_text_occurrences += occurrences
                no_text_turns.update(src[0] for src in sources)
            else:
                unmatched_occurrences += occurrences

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
        if tokens_without_text:
            listed = ", ".join(
                f"turn {turn_index} ({tokens} tokens)"
                for turn_index, tokens in tokens_without_text[:6]
            )
            print(
                f"  note: {len(tokens_without_text)} response(s) reported "
                f"reasoning tokens without reasoning text: {listed}"
            )
        print(
            f"  requests: {request_assistant} assistant message occurrence(s), "
            f"{request_assistant_with_reasoning} with reasoning_content"
        )
        if missing_occurrences:
            print(
                f"  missing reasoning_content: {sum(missing_occurrences.values())} "
                f"occurrence(s) across {len(missing_occurrences)} distinct "
                f"assistant message(s): "
                f"{gap_occurrences} replayable, {no_text_occurrences} with no "
                f"reasoning text in their response, "
                f"{unmatched_occurrences} unmatched"
            )
            if no_text_turns:
                print(
                    "    no reasoning text to replay (response turn(s) "
                    f"{', '.join(str(t) for t in sorted(no_text_turns))})"
                )
            for sample in gap_messages:
                print(f"    replay gap: {sample}")
        print(
            f"  trajectory dump: aligned reasoning_content array has "
            f"{aligned_non_null}/{assistant_in_trajectory} assistant entries"
        )

        is_responses = "responses" in protocols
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
        elif gap_occurrences == 0 and unmatched_occurrences == 0:
            if missing_occurrences:
                print(
                    "  verdict: OK — all reasoning returned by the model is "
                    "replayed; the only assistant message(s) without "
                    "reasoning_content come from responses that had no "
                    "reasoning text (nothing to replay)"
                )
            else:
                print(
                    "  verdict: OK — every request assistant message carries "
                    "reasoning_content"
                )
        else:
            healthy = False
            if is_responses:
                cause = (
                    "the proxy dropped it during Responses → Chat-Completions "
                    "conversion (replayed `reasoning` items become no "
                    "`reasoning_content`)"
                )
            else:
                cause = (
                    "the harness did not replay it (chat protocol is a "
                    "passthrough; the proxy sends the harness payload unchanged)"
                )
            print(
                f"  verdict: MISSING/PARTIAL — {gap_occurrences} assistant "
                f"message occurrence(s) from responses that had reasoning text "
                f"lack reasoning_content: {cause}"
            )
            if unmatched_occurrences:
                print(
                    f"  also {unmatched_occurrences} assistant message "
                    "occurrence(s) without reasoning_content could not be "
                    "matched to a response in this session"
                )

        if reasoning_samples:
            print("  sample response reasoning:", reasoning_samples[0])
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
