#!/usr/bin/env python3
"""Extract training rows from combined multi-stage review histories.

The derived DeNovoSWE review workflow writes every completed stage's
trajectories into one canonical history (``implement``, ``review1``, ``fix1``,
...), tagging each trajectory with ``workflow_stage_label`` /
``workflow_stage_kind`` / ``workflow_stage_round`` and carrying the final
judge result in the root ``evaluation`` field.

This script expands such a JSONL of history objects into one normalized row per
trajectory entry, for training. It is the multi-stage counterpart of
``scripts/extract_trajectories_jsonl.py``:

- rows from every stage are emitted;
- each trajectory's own loss mask is preserved when present (streamlined-lite
  messages already carry ``loss_mask``), otherwise the trajectory-level aligned
  mask array is used, then the root-transcript lookup / assistant-only default;
- replay masking is tracked per workflow stage, so an assistant message from one
  stage is not masked just because another stage happened to emit an identical
  message;
- the root ``evaluation`` (the final round's evaluation) is copied to every row
  as the terminal reward for that instance;
- the actual stage ``trajectory_id`` and stage metadata are retained.

Input and output are JSONL, matching ``extract_trajectories_jsonl.py``:

    python scripts/extract_review_trajectories_jsonl.py histories.jsonl flat.jsonl
"""

from __future__ import annotations

import argparse
import os
import sys

import orjson
import tqdm
from extract_trajectories_jsonl import (
    COMPACTION_TYPE,
    TRAJECTORY_TYPE,
    _apply_compaction_loss_masks,
    _build_loss_mask_lookup,
    _message_key,
    normalize_messages,
    normalize_metadata,
    normalize_tools,
)


_STAGE_FIELDS = (
    "workflow_stage_label",
    "workflow_stage_kind",
    "workflow_stage_round",
)


def _stage_key(entry):
    """Group trajectories/sessions belonging to the same workflow stage."""
    label = entry.get("workflow_stage_label")
    return str(label) if label is not None else "__single__"


def _apply_stage_loss_masks(messages, entry, lookup, seen_keys):
    """Set each message's loss mask, preferring the trajectory's own masks.

    Streamlined-lite messages already carry ``loss_mask``; raw captures may
    instead carry the aligned trajectory-level ``loss_mask`` array. Only when
    neither is available do we fall back to the root transcript lookup and the
    assistant-only default, using ``seen_keys`` to avoid training replayed
    compaction context twice within the same stage.
    """
    entry_mask = entry.get("loss_mask")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        default = 1 if message.get("role") == "assistant" else 0
        if "loss_mask" in message:
            mask = int(message["loss_mask"])
        elif isinstance(entry_mask, list) and index < len(entry_mask):
            mask = int(entry_mask[index])
        else:
            key = _message_key(message)
            mask = 0 if key in seen_keys else lookup.get(key, default)
        message["loss_mask"] = mask
    for message in messages:
        if isinstance(message, dict):
            seen_keys.add(_message_key(message))


def _normalize_row(row):
    messages = row.get("messages")
    if isinstance(messages, list):
        normalize_messages(messages)
    tools = row.get("tools")
    if isinstance(tools, list):
        row["tools"] = normalize_tools(tools)
    return normalize_metadata(row)


def extract_stage_trajectory_rows(history):
    """Expand one combined history into one row per stage trajectory."""
    instance_id = history.get("instance_id", "unknown")
    lookup = _build_loss_mask_lookup(history.get("messages"))
    base = {key: value for key, value in history.items() if key != "trajectories"}
    entries = history.get("trajectories") or []
    seen_by_stage = {}

    if not isinstance(entries, list) or not entries:
        messages = base.get("messages")
        if isinstance(messages, list):
            _apply_stage_loss_masks(
                messages,
                {},
                lookup,
                seen_by_stage.setdefault("__single__", set()),
            )
        row = dict(
            base,
            trajectory_type=TRAJECTORY_TYPE,
            trajectory_index=0,
            trajectory_id=f"{instance_id}-{TRAJECTORY_TYPE}-0",
        )
        return [_normalize_row(row)]

    rows = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        entry_type = entry.get("type", TRAJECTORY_TYPE)
        stage_key = _stage_key(entry)
        seen_keys = seen_by_stage.setdefault(stage_key, set())
        row = dict(base)
        if entry_type == COMPACTION_TYPE:
            messages = list(entry.get("request") or [])
            response = entry.get("response")
            if response:
                messages.append(response)
            if not messages:
                continue
            _apply_compaction_loss_masks(messages)
            row["messages"] = messages
            if isinstance(response, dict):
                seen_keys.add(_message_key(response))
            row.pop("tools", None)
        else:
            messages = entry.get("messages")
            if not isinstance(messages, list) or not messages:
                continue
            _apply_stage_loss_masks(messages, entry, lookup, seen_keys)
            row["messages"] = messages
            entry_type = TRAJECTORY_TYPE
        row["trajectory_type"] = entry_type
        row["trajectory_index"] = index
        row["trajectory_id"] = str(
            entry.get("trajectory_id") or f"{instance_id}-{entry_type}-{index}"
        )
        for field in _STAGE_FIELDS:
            if field in entry:
                row[field] = entry[field]
        rows.append(_normalize_row(row))
    return rows


def process_file(input_path, output_path):
    """Read a histories JSONL file and write the flattened trajectory JSONL."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    histories = 0
    rows = 0
    empty_histories = 0
    total_size = os.path.getsize(input_path)

    with (
        open(input_path, "rb") as infile,
        open(output_path, "wb") as outfile,
        tqdm.tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            desc=os.path.basename(input_path),
        ) as pbar,
    ):
        for line in infile:
            pbar.update(len(line))
            if not line.strip():
                continue
            try:
                history = orjson.loads(line)
            except Exception as e:  # noqa: BLE001 - report and keep going
                print(f"Skipping malformed line: {e}", file=sys.stderr)
                continue
            if not isinstance(history, dict):
                print("Skipping line: history must be a JSON object", file=sys.stderr)
                continue

            histories += 1
            extracted = extract_stage_trajectory_rows(history)
            if not extracted:
                empty_histories += 1
            for row in extracted:
                outfile.write(orjson.dumps(row) + b"\n")
                rows += 1

    print(
        f"Read {histories} histories -> wrote {rows} trajectory rows "
        f"({empty_histories} histories produced no rows)"
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Flatten the trajectories of multi-stage review history objects "
            "(implement/review/fix) into a JSONL dataset with one row per "
            "trajectory entry."
        )
    )
    parser.add_argument("input", help="Input JSONL file of history objects")
    parser.add_argument("output", help="Output JSONL file")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Error: Input {args.input} not found.", file=sys.stderr)
        sys.exit(1)

    process_file(args.input, args.output)


if __name__ == "__main__":
    main()
