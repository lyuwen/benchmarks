#!/usr/bin/env python3
"""Collect Harbor ``history.json`` files matched by a glob pattern.

The pattern may contain numeric index ranges such as ``[00000-04932]``. Those
ranges are expanded (preserving zero padding) and every expanded pattern is
globbed concurrently. Matching paths are deduplicated and sorted before use, so
the output is deterministic regardless of thread scheduling.

Two JSONL files are written, each line containing one full ``history.json``
object:

* ``--output`` (default ``histories.jsonl``): every matched history;
* ``--passed-output`` (default ``passed.jsonl``): histories whose
  ``test_result.verifier.reward`` is exactly ``1.0``.

Example::

    python scripts/collect_harbor_histories.py \\
      --pattern '[00000-04932]/*/openai/021-code-ztb_sdk_f011127_maxiter_500_N_initial/trials/*/attempt-*/*/history.json'

Quote the pattern so the shell does not expand the brackets itself. Pass
``--pattern`` more than once to collect several patterns. Unlike
``extract_harbor_histories.py``, this script does not deduplicate attempts per
instance or require the verifier status to be ``scored``: it keeps every parseable
matched history and filters passed histories solely on the reward value.

Uses ``orjson`` for fast history parsing/serialization. Progress is reported with
``tqdm`` on interactive terminals and automatically disabled when stderr is not a
TTY.

Usage:
    python scripts/collect_harbor_histories.py --pattern PATTERN [--pattern ...]
"""

import argparse
import glob
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import orjson
from tqdm import tqdm


DEFAULT_HISTORIES_OUTPUT = "histories.jsonl"
DEFAULT_PASSED_OUTPUT = "passed.jsonl"
PASSED_REWARD = 1.0

_INDEX_RANGE = re.compile(r"\[(\d+)-(\d+)\]")


@dataclass(frozen=True)
class CollectStats:
    """Counters reported by :func:`collect_histories`."""

    expanded_patterns: int
    matched_paths: int
    histories_written: int
    passed_written: int
    skipped: int


def expand_index_ranges(pattern: str) -> list[str]:
    """Expand numeric ``[START-END]`` ranges in ``pattern``.

    Ranges are inclusive and keep their zero padding (``[00000-00002]`` yields
    ``00000``, ``00001``, ``00002``). A pattern may contain several ranges; the
    result is their Cartesian product. Patterns without ranges are returned
    unchanged.
    """
    expanded: list[str] = []
    _expand_into(pattern, expanded)
    return expanded


def _expand_into(pattern: str, expanded: list[str]) -> None:
    match = _INDEX_RANGE.search(pattern)
    if match is None:
        expanded.append(pattern)
        return

    start_text, end_text = match.group(1), match.group(2)
    start, end = int(start_text), int(end_text)
    if end < start:
        raise ValueError(
            f"invalid descending index range {match.group(0)!r} in {pattern!r}"
        )

    width = max(len(start_text), len(end_text))
    prefix = pattern[: match.start()]
    suffix = pattern[match.end() :]
    for index in range(start, end + 1):
        _expand_into(f"{prefix}{index:0{width}d}{suffix}", expanded)


def expand_patterns(patterns: Iterable[str]) -> list[str]:
    """Expand user paths and index ranges for all patterns, preserving order."""
    expanded: list[str] = []
    for pattern in patterns:
        expanded.extend(expand_index_ranges(os.path.expanduser(pattern)))
    return expanded


def glob_history_paths(
    expanded_patterns: Sequence[str], *, jobs: int | None = None
) -> list[Path]:
    """Glob all expanded patterns in parallel and return sorted unique files."""

    def _glob_one(pattern: str) -> list[str]:
        return glob.glob(pattern, recursive=True)

    paths: set[Path] = set()
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(_glob_one, pattern) for pattern in expanded_patterns]
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Globbing",
            unit="pattern",
            disable=None,
        ):
            for match in future.result():
                path = Path(match)
                if path.is_file():
                    paths.add(path)
    return sorted(paths)


def is_passed_history(history: dict[str, Any]) -> bool:
    """Return whether ``test_result.verifier.reward`` is exactly ``1.0``."""
    test_result = history.get("test_result")
    if not isinstance(test_result, dict):
        return False
    verifier = test_result.get("verifier")
    if not isinstance(verifier, dict):
        return False
    reward = verifier.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        return False
    return float(reward) == PASSED_REWARD


def collect_histories(
    patterns: Iterable[str],
    *,
    histories_output: str | Path = DEFAULT_HISTORIES_OUTPUT,
    passed_output: str | Path = DEFAULT_PASSED_OUTPUT,
    jobs: int | None = None,
) -> CollectStats:
    """Write every matched history to ``histories_output`` and passed ones to
    ``passed_output``, returning counters for the run.
    """
    expanded_patterns = expand_patterns(patterns)
    paths = glob_history_paths(expanded_patterns, jobs=jobs)

    histories_path = Path(histories_output)
    passed_path = Path(passed_output)
    for output in (histories_path, passed_path):
        output.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    passed = 0
    skipped = 0

    with (
        histories_path.open("wb") as histories_handle,
        passed_path.open("wb") as passed_handle,
    ):
        for path in tqdm(
            paths,
            total=len(paths),
            desc="Collecting histories",
            unit="file",
            disable=None,
        ):
            try:
                history = orjson.loads(path.read_bytes())
            except (OSError, orjson.JSONDecodeError) as exc:
                skipped += 1
                print(
                    f"warning: skipping unreadable history {path}: {exc}",
                    file=sys.stderr,
                )
                continue

            if not isinstance(history, dict):
                skipped += 1
                print(
                    f"warning: skipping non-object history {path}",
                    file=sys.stderr,
                )
                continue

            line = orjson.dumps(history)
            histories_handle.write(line)
            histories_handle.write(b"\n")
            written += 1

            if is_passed_history(history):
                passed_handle.write(line)
                passed_handle.write(b"\n")
                passed += 1

    return CollectStats(
        expanded_patterns=len(expanded_patterns),
        matched_paths=len(paths),
        histories_written=written,
        passed_written=passed,
        skipped=skipped,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collect Harbor history.json files matched by glob pattern(s), "
            "writing all histories to one JSONL and reward==1.0 histories to "
            "another."
        )
    )
    parser.add_argument(
        "--pattern",
        action="append",
        required=True,
        metavar="GLOB",
        help=(
            "History glob pattern. Numeric ranges like [00000-04932] are "
            "expanded before globbing. Quote the pattern for the shell and "
            "repeat the option to collect multiple patterns."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_HISTORIES_OUTPUT,
        help=f"JSONL output for all matched histories (default: {DEFAULT_HISTORIES_OUTPUT}).",
    )
    parser.add_argument(
        "--passed-output",
        default=DEFAULT_PASSED_OUTPUT,
        help=(
            "JSONL output for histories whose test_result.verifier.reward is "
            f"1.0 (default: {DEFAULT_PASSED_OUTPUT})."
        ),
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        help=(
            "Number of parallel glob worker threads (default: Python's "
            "ThreadPoolExecutor default)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be >= 1")
    if Path(args.output).resolve() == Path(args.passed_output).resolve():
        parser.error("--output and --passed-output must be different files")

    try:
        stats = collect_histories(
            args.pattern,
            histories_output=args.output,
            passed_output=args.passed_output,
            jobs=args.jobs,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"matched {stats.matched_paths} history file(s) from "
        f"{stats.expanded_patterns} expanded pattern(s)"
    )
    print(
        f"wrote {stats.histories_written} history object(s) to {args.output} "
        f"and {stats.passed_written} passed object(s) to {args.passed_output}"
    )
    if stats.skipped:
        print(
            f"skipped {stats.skipped} unreadable history file(s)",
            file=sys.stderr,
        )
    if stats.matched_paths == 0:
        print("warning: pattern matched no history files", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
