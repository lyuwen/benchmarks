#!/usr/bin/env python3
"""Select passing Harbor trials and emit their ``history.json`` objects as JSONL.

A ``harbor-infer`` run stores one history per executed trial at
``<run>/trials/<instance-id>/attempt-<n>/<execution-id>/history.json``. This
script filters those histories by the verifier outcome stored in each history's
``test_result.verifier`` and writes the selected full history objects as a JSONL
file (one history object per line).

The output keeps the per-trial history schema, so it can be fed directly to
``scripts/extract_trajectories_jsonl.py`` to produce the model-view trajectory
rows used for training::

    python scripts/extract_harbor_histories.py <run-dir> [...] -o histories.jsonl
    python scripts/extract_trajectories_jsonl.py histories.jsonl trajectories.jsonl

Selection rules (defaults):

* ``test_result.verifier.status == "scored"`` -- verifier errors, verifier
  timeouts, and explicit inference-only (``unscored``) trials are skipped;
* primary reward ``>= --min-reward`` (default ``1.0``, i.e. "solved" for the
  0/1 reward convention used by CalibForge, Terminal-Bench, and MiMo);
* one history per instance id across all run dirs, keeping the highest reward
  (ties broken by the latest execution path). Use ``--all-attempts`` to keep
  every passing history, including repeated attempts of the same task.

Pass ``--reward-key <key>`` to select on a named metric from
``test_result.verifier.rewards`` instead of the run's primary reward (e.g.
``f2p`` for SWE-style reward dicts).

Harbor histories do not carry SFT loss masks by default. Pass
``--assistant-loss-mask`` to fill in the conventional mask on the original
transcript (assistant turns = 1, system/user/tool messages = 0) while preserving
any masks a custom rollout pipeline already wrote. The downstream
``extract_trajectories_jsonl.py`` copies those masks onto each model-view
trajectory segment.

Standalone: stdlib only (``json``/``argparse``/``pathlib``), so it can be
copied and run without the benchmarks package installed.

Usage:
    python scripts/extract_harbor_histories.py [run-dir ...] -o OUTPUT
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


DEFAULT_MIN_REWARD = 1.0
TRIALS_DIRNAME = "trials"
HISTORY_FILENAME = "history.json"


@dataclass
class RunStats:
    """Selection counters for one run directory."""

    run_dir: Path
    scanned: int = 0
    passed: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


@dataclass(frozen=True)
class Candidate:
    """A history that passed the selection rules."""

    path: Path
    history: dict[str, Any]
    reward: float


def _numeric(value: Any) -> float | None:
    """Return ``value`` as a float when it is a real number (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _verifier_payload(history: dict[str, Any]) -> dict[str, Any] | None:
    test_result = history.get("test_result")
    if not isinstance(test_result, dict):
        return None
    verifier = test_result.get("verifier")
    return verifier if isinstance(verifier, dict) else None


def evaluate_history(
    history: dict[str, Any],
    *,
    min_reward: float,
    reward_key: str | None,
) -> tuple[float | None, str | None]:
    """Return ``(reward, None)`` when the trial passes, else ``(None, reason)``."""
    verifier = _verifier_payload(history)
    if verifier is None:
        return None, "no_test_result"
    status = verifier.get("status")
    if status != "scored":
        return None, f"status={status or 'missing'}"

    rewards = verifier.get("rewards")
    if reward_key is not None:
        if not isinstance(rewards, dict) or reward_key not in rewards:
            return None, f"missing_reward_key={reward_key}"
        raw = rewards[reward_key]
    else:
        raw = verifier.get("reward")
        if raw is None and isinstance(rewards, dict) and len(rewards) == 1:
            # Older/failed-selection histories may omit the primary field.
            raw = next(iter(rewards.values()))

    reward = _numeric(raw)
    if reward is None:
        return None, "non_numeric_reward"
    if reward < min_reward:
        return None, "below_min_reward"
    return reward, None


def apply_assistant_loss_masks(history: dict[str, Any]) -> int:
    """Fill missing SFT loss masks on the transcript (assistant turns only).

    Existing ``loss_mask`` values are preserved; only messages without a mask
    are annotated (assistant -> 1, everything else -> 0). Returns the number of
    messages annotated.
    """
    messages = history.get("messages")
    if not isinstance(messages, list):
        return 0
    annotated = 0
    for message in messages:
        if not isinstance(message, dict) or "loss_mask" in message:
            continue
        message["loss_mask"] = 1 if message.get("role") == "assistant" else 0
        annotated += 1
    return annotated


def iter_history_paths(run_dir: Path) -> Iterable[Path]:
    """Yield ``history.json`` files under ``<run>/trials/`` in sorted order."""
    trials_dir = run_dir / TRIALS_DIRNAME
    if not trials_dir.is_dir():
        return
    yield from sorted(trials_dir.rglob(HISTORY_FILENAME))


def _load_history(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def select_passed_histories(
    run_dirs: Iterable[str | Path],
    *,
    min_reward: float = DEFAULT_MIN_REWARD,
    reward_key: str | None = None,
    all_attempts: bool = False,
    assistant_loss_mask: bool = False,
) -> tuple[list[Candidate], list[RunStats]]:
    """Select passing histories from one or more run directories.

    Returns the selected candidates (deterministically ordered) and per-run
    statistics. With ``all_attempts=False`` (the default) only the best passing
    history per instance id is kept across all run dirs.
    """
    stats: list[RunStats] = []
    all_candidates: list[Candidate] = []
    best_by_instance: dict[str, Candidate] = {}

    for raw_run_dir in run_dirs:
        run_dir = Path(raw_run_dir)
        run_stats = RunStats(run_dir=run_dir)
        stats.append(run_stats)
        if not (run_dir / TRIALS_DIRNAME).is_dir():
            run_stats.skip("not_a_harbor_run_dir")
            continue
        for path in iter_history_paths(run_dir):
            run_stats.scanned += 1
            history = _load_history(path)
            if history is None:
                run_stats.skip("malformed_json")
                continue
            instance_id = history.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                run_stats.skip("missing_instance_id")
                continue
            reward, reason = evaluate_history(
                history, min_reward=min_reward, reward_key=reward_key
            )
            if reason is not None:
                run_stats.skip(reason)
                continue
            assert reward is not None
            run_stats.passed += 1
            if assistant_loss_mask:
                apply_assistant_loss_masks(history)
            candidate = Candidate(path=path, history=history, reward=reward)
            all_candidates.append(candidate)
            if all_attempts:
                continue
            current = best_by_instance.get(instance_id)
            if current is None or (reward, str(path)) > (
                current.reward,
                str(current.path),
            ):
                best_by_instance[instance_id] = candidate

    if all_attempts:
        selected = sorted(
            all_candidates,
            key=lambda item: (str(item.history.get("instance_id")), str(item.path)),
        )
    else:
        selected = sorted(
            best_by_instance.values(),
            key=lambda item: (str(item.history.get("instance_id")), str(item.path)),
        )
    return selected, stats


def write_histories_jsonl(candidates: Iterable[Candidate], output_path: Path) -> int:
    """Write one full history object per line; return the number of rows."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            handle.write(
                json.dumps(candidate.history, ensure_ascii=False, separators=(",", ":"))
            )
            handle.write("\n")
            rows += 1
    return rows


def _print_summary(stats: list[RunStats], rows: int, output_path: Path) -> None:
    for run_stats in stats:
        skipped = (
            ", ".join(
                f"{reason}={count}"
                for reason, count in sorted(run_stats.skipped.items())
            )
            or "none"
        )
        print(
            f"{run_stats.run_dir}: scanned={run_stats.scanned} "
            f"passed={run_stats.passed} skipped=({skipped})"
        )
    print(f"Wrote {rows} history object(s) to {output_path}")
    if rows:
        print(
            "Next: python scripts/extract_trajectories_jsonl.py "
            f"{output_path} trajectories.jsonl"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Select trials whose Harbor verifier passed and emit their "
            "history.json objects as a JSONL training input."
        )
    )
    parser.add_argument(
        "run_dirs",
        nargs="+",
        help="harbor-infer output directory (or several, e.g. multiple models).",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output JSONL file (one full history object per line).",
    )
    parser.add_argument(
        "--min-reward",
        type=float,
        default=DEFAULT_MIN_REWARD,
        help=(
            "Minimum primary reward for a trial to be selected "
            f"(default: {DEFAULT_MIN_REWARD:g}; use 0.0 to keep every scored "
            "trial including 0-valued ones)."
        ),
    )
    parser.add_argument(
        "--reward-key",
        default=None,
        help=(
            "Select on a named metric from test_result.verifier.rewards "
            "instead of the run's primary reward (e.g. f2p)."
        ),
    )
    parser.add_argument(
        "--all-attempts",
        action="store_true",
        help=(
            "Keep every passing history, including repeated attempts of the "
            "same instance (default: one best history per instance id)."
        ),
    )
    parser.add_argument(
        "--assistant-loss-mask",
        action="store_true",
        help=(
            "Fill missing SFT loss masks on the transcript (assistant turns=1, "
            "system/user/tool=0) before writing. Existing masks are preserved."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the selection without writing the output file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_dirs = [Path(path) for path in args.run_dirs]
    missing = [path for path in run_dirs if not path.is_dir()]
    if missing:
        print(
            "error: run directory not found: "
            + ", ".join(str(path) for path in missing),
            file=sys.stderr,
        )
        return 2

    candidates, stats = select_passed_histories(
        run_dirs,
        min_reward=args.min_reward,
        reward_key=args.reward_key,
        all_attempts=args.all_attempts,
        assistant_loss_mask=args.assistant_loss_mask,
    )
    output_path = Path(args.output)
    if args.dry_run:
        _print_summary(stats, len(candidates), output_path)
        return 0
    rows = write_histories_jsonl(candidates, output_path)
    _print_summary(stats, rows, output_path)
    if rows == 0:
        print(
            "warning: no trial passed the selection rules; wrote an empty file",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
