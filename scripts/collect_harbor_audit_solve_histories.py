#!/usr/bin/env python3
"""Collect paired Harbor audit and solve ``history.json`` files.

The two-round Harbor workflow writes one ``history.json`` for the privileged
audit pass and one for the fresh-image solve pass.  This script globs both
sets, keeps the latest history per instance for each pass (retries create
multiple execution directories), and writes one JSONL line per selected
history:

* ``--output`` (default ``audit_solve_histories.jsonl``): every selected audit
  and solve history, with ``stage``, ``solve_reward``, ``solve_passed`` and
  source-path provenance attached;
* ``--failed-output`` (default ``audit_solve_failed.jsonl``): the same records
  only for instances whose solve ``test_result.verifier.reward`` is not exactly
  ``1.0``.
* ``--passed-output`` (default ``audit_solve_passed.jsonl``): the same records
  only for instances whose solve reward is exactly ``1.0``.

Audit and solve trajectories are deliberately **not** concatenated into one
history object.  The standalone flattener (``extract_trajectories_jsonl.py``)
uses one history-level ``messages`` transcript for loss-mask lookup and one
history-level ``tools`` schema for every trajectory row.  The two passes are
independent conversations with different tool sets; concatenating their
``trajectories`` lists would attach the wrong tools and can treat messages from
the second pass as replayed duplicates, zeroing their loss masks.  Keeping one
history per pass lets the existing flattener process each pass unchanged; the
flattener includes ``stage`` in ``trajectory_id`` so the rows cannot collide.

Numeric index ranges such as ``[00000-04932]`` in either pattern are expanded
before globbing (preserving zero padding).  Quote patterns so the shell does not
expand the brackets, and pass ``--audit-pattern`` / ``--solve-pattern`` more
than once to collect several roots.

Memory: paths are indexed first and histories are loaded one instance pair at a
time, so peak memory is bounded by the largest single audit/solve history (plus
the small path index), not by the whole run.

Example::

    python scripts/collect_harbor_audit_solve_histories.py \\
      --audit-pattern 'logs/RUN/[00000-04932]/audit/**/trials/*/attempt-*/*/history.json' \\
      --solve-pattern 'logs/RUN/[00000-04932]/solve/**/trials/*/attempt-*/*/history.json' \\
      --output audit_solve_histories.jsonl \\
      --failed-output audit_solve_failed.jsonl \\
      --passed-output audit_solve_passed.jsonl

Then flatten with::

    python scripts/extract_trajectories_jsonl.py audit_solve_histories.jsonl trajectories.jsonl

``scripts/normalize_agentic_jsonl.py`` is **not** the trajectory flattener: it
normalizes messages/tools for already-flat rows and moves unknown keys into a
serialized ``metadata`` column.  Do not run it before the flattener; the
flattener already applies the same message/tool normalization.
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


DEFAULT_OUTPUT = "audit_solve_histories.jsonl"
DEFAULT_FAILED_OUTPUT = "audit_solve_failed.jsonl"
DEFAULT_PASSED_OUTPUT = "audit_solve_passed.jsonl"
PASSED_REWARD = 1.0
STAGE_AUDIT = "audit"
STAGE_SOLVE = "solve"

_INDEX_RANGE = re.compile(r"\[(\d+)-(\d+)\]")


@dataclass(frozen=True)
class CollectStats:
    """Counters reported by :func:`collect_histories`."""

    expanded_audit_patterns: int
    expanded_solve_patterns: int
    matched_audit_paths: int
    matched_solve_paths: int
    audit_histories: int
    solve_histories: int
    audit_duplicates_dropped: int
    solve_duplicates_dropped: int
    instances: int
    paired_instances: int
    audit_only_instances: int
    solve_only_instances: int
    audit_written: int
    solve_written: int
    failed_written: int
    passed_written: int
    passed_instances: int
    skipped: int


@dataclass(frozen=True)
class _LoadedHistory:
    path: Path
    history: dict[str, Any]
    mtime_ns: int


def expand_index_ranges(pattern: str) -> list[str]:
    """Expand numeric ``[START-END]`` ranges in ``pattern``.

    Ranges are inclusive and keep their zero padding (``[00000-00002]`` yields
    ``00000``, ``00001``, ``00002``).  A pattern may contain several ranges;
    the result is their Cartesian product.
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


def _instance_id(history: dict[str, Any], path: Path) -> str:
    """Return the history's instance id, falling back to the trial path."""
    value = history.get("instance_id")
    if isinstance(value, str) and value.strip():
        return value.strip()

    parts = path.parts
    if "trials" in parts:
        index = parts.index("trials")
        if index + 1 < len(parts):
            return parts[index + 1]
    return path.parent.name or "unknown"


def _solve_reward(history: dict[str, Any] | None) -> float | None:
    """Extract the solve verifier reward, or ``None`` when absent/non-numeric."""
    if not isinstance(history, dict):
        return None
    test_result = history.get("test_result")
    if not isinstance(test_result, dict):
        return None
    verifier = test_result.get("verifier")
    if not isinstance(verifier, dict):
        return None
    reward = verifier.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        return None
    return float(reward)


def is_passed_history(history: dict[str, Any] | None) -> bool:
    """Return whether the solve verifier reward is exactly ``1.0``."""
    return _solve_reward(history) == PASSED_REWARD


def _instance_id_from_path(path: Path) -> str | None:
    """Return the Harbor instance directory from ``.../trials/<id>/...``."""
    parts = path.parts
    if "trials" in parts:
        index = parts.index("trials")
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def _read_history(path: Path, *, stage: str) -> dict[str, Any] | None:
    """Read one history object, reporting and skipping malformed files."""
    try:
        history = orjson.loads(path.read_bytes())
    except (OSError, orjson.JSONDecodeError) as exc:
        print(
            f"warning: skipping unreadable {stage} history {path}: {exc}",
            file=sys.stderr,
        )
        return None
    if not isinstance(history, dict):
        print(
            f"warning: skipping non-object {stage} history {path}",
            file=sys.stderr,
        )
        return None
    return history


def _index_paths(
    paths: Sequence[Path], *, stage: str
) -> tuple[dict[str, list[tuple[int, Path]]], int]:
    """Index history paths by instance without retaining history contents.

    Returns ``(candidates_by_instance, skipped)`` where each candidate list is
    sorted newest-first by modification time and path.  This keeps peak memory
    bounded to one history per pass during output writing instead of retaining
    every history in the run.
    """
    index: dict[str, list[tuple[int, Path]]] = {}
    skipped = 0
    for path in paths:
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        instance_id = _instance_id_from_path(path)
        if instance_id is None:
            history = _read_history(path, stage=stage)
            if history is None:
                skipped += 1
                continue
            instance_id = _instance_id(history, path)
        index.setdefault(instance_id, []).append((mtime_ns, path))

    for candidates in index.values():
        candidates.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    return index, skipped


def _select_history(
    candidates: Sequence[tuple[int, Path]], *, stage: str
) -> tuple[_LoadedHistory | None, int]:
    """Load the newest readable candidate for one instance and pass."""
    skipped = 0
    for mtime_ns, path in candidates:
        history = _read_history(path, stage=stage)
        if history is None:
            skipped += 1
            continue
        return (
            _LoadedHistory(path=path, history=history, mtime_ns=mtime_ns),
            skipped,
        )
    return None, skipped


def _record(
    history: dict[str, Any],
    *,
    stage: str,
    solve_reward: float | None,
    passed: bool,
    audit_path: Path | None,
    solve_path: Path | None,
) -> dict[str, Any]:
    """Add pair provenance to one selected history object."""
    record = dict(history)
    record.update(
        {
            "stage": stage,
            "solve_reward": solve_reward,
            "solve_passed": passed,
            "audit_history_path": str(audit_path) if audit_path is not None else None,
            "solve_history_path": str(solve_path) if solve_path is not None else None,
        }
    )
    return record


def collect_histories(
    audit_patterns: Iterable[str],
    solve_patterns: Iterable[str],
    *,
    output: str | Path = DEFAULT_OUTPUT,
    failed_output: str | Path = DEFAULT_FAILED_OUTPUT,
    passed_output: str | Path = DEFAULT_PASSED_OUTPUT,
    jobs: int | None = None,
) -> CollectStats:
    """Write all selected pass histories plus the solve-passed/failed subsets.

    Audit and solve are paired by ``instance_id``.  If an instance has several
    histories in one pass (retries), the newest by modification time is selected.
    Instances missing one pass are still written with the pass that exists and
    are treated as not passed unless the solve verifier reward is exactly 1.0.
    """
    expanded_audit = expand_patterns(audit_patterns)
    expanded_solve = expand_patterns(solve_patterns)
    audit_paths = glob_history_paths(expanded_audit, jobs=jobs)
    solve_paths = glob_history_paths(expanded_solve, jobs=jobs)

    audit_index, audit_index_skipped = _index_paths(audit_paths, stage=STAGE_AUDIT)
    solve_index, solve_index_skipped = _index_paths(solve_paths, stage=STAGE_SOLVE)

    output_path = Path(output)
    failed_path = Path(failed_output)
    passed_path = Path(passed_output)
    for path in (output_path, failed_path, passed_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    candidate_ids = sorted(set(audit_index) | set(solve_index))
    instances = 0
    audit_histories = 0
    solve_histories = 0
    audit_duplicates = 0
    solve_duplicates = 0
    skipped = audit_index_skipped + solve_index_skipped
    paired = 0
    audit_only = 0
    solve_only = 0
    audit_written = 0
    solve_written = 0
    failed_written = 0
    passed_written = 0
    passed_instances = 0

    with (
        output_path.open("wb") as output_handle,
        failed_path.open("wb") as failed_handle,
        passed_path.open("wb") as passed_handle,
    ):
        for instance_id in tqdm(
            candidate_ids,
            total=len(candidate_ids),
            desc="Writing paired histories",
            unit="instance",
            disable=None,
        ):
            audit_candidates = audit_index.get(instance_id, [])
            solve_candidates = solve_index.get(instance_id, [])
            audit, audit_skipped = _select_history(audit_candidates, stage=STAGE_AUDIT)
            solve, solve_skipped = _select_history(solve_candidates, stage=STAGE_SOLVE)
            skipped += audit_skipped + solve_skipped
            audit_duplicates += (
                len(audit_candidates) - (1 if audit is not None else 0) - audit_skipped
            )
            solve_duplicates += (
                len(solve_candidates) - (1 if solve is not None else 0) - solve_skipped
            )

            if audit is None and solve is None:
                continue
            instances += 1
            if audit is not None:
                audit_histories += 1
            if solve is not None:
                solve_histories += 1

            if audit is not None and solve is not None:
                paired += 1
            elif audit is not None:
                audit_only += 1
            else:
                solve_only += 1

            solve_reward = _solve_reward(solve.history if solve is not None else None)
            passed = solve_reward == PASSED_REWARD
            if passed:
                passed_instances += 1

            records: list[dict[str, Any]] = []
            if audit is not None:
                records.append(
                    _record(
                        audit.history,
                        stage=STAGE_AUDIT,
                        solve_reward=solve_reward,
                        passed=passed,
                        audit_path=audit.path,
                        solve_path=solve.path if solve is not None else None,
                    )
                )
            if solve is not None:
                records.append(
                    _record(
                        solve.history,
                        stage=STAGE_SOLVE,
                        solve_reward=solve_reward,
                        passed=passed,
                        audit_path=audit.path if audit is not None else None,
                        solve_path=solve.path,
                    )
                )

            for record in records:
                line = orjson.dumps(record)
                output_handle.write(line)
                output_handle.write(b"\n")
                if record["stage"] == STAGE_AUDIT:
                    audit_written += 1
                else:
                    solve_written += 1

                if not passed:
                    failed_handle.write(line)
                    failed_handle.write(b"\n")
                    failed_written += 1
                else:
                    passed_handle.write(line)
                    passed_handle.write(b"\n")
                    passed_written += 1

    return CollectStats(
        expanded_audit_patterns=len(expanded_audit),
        expanded_solve_patterns=len(expanded_solve),
        matched_audit_paths=len(audit_paths),
        matched_solve_paths=len(solve_paths),
        audit_histories=audit_histories,
        solve_histories=solve_histories,
        audit_duplicates_dropped=audit_duplicates,
        solve_duplicates_dropped=solve_duplicates,
        instances=instances,
        paired_instances=paired,
        audit_only_instances=audit_only,
        solve_only_instances=solve_only,
        audit_written=audit_written,
        solve_written=solve_written,
        failed_written=failed_written,
        passed_written=passed_written,
        passed_instances=passed_instances,
        skipped=skipped,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collect paired Harbor audit and solve history.json files, writing "
            "one record per pass for every instance and a solve-failed subset."
        )
    )
    parser.add_argument(
        "--audit-pattern",
        action="append",
        required=True,
        metavar="GLOB",
        help=(
            "Audit history glob pattern. Numeric ranges like [00000-04932] are "
            "expanded before globbing. Quote the pattern for the shell and "
            "repeat the option to collect multiple roots."
        ),
    )
    parser.add_argument(
        "--solve-pattern",
        action="append",
        required=True,
        metavar="GLOB",
        help=(
            "Solve history glob pattern. Numeric ranges like [00000-04932] are "
            "expanded before globbing. Quote the pattern for the shell and "
            "repeat the option to collect multiple roots."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"JSONL output for all paired pass histories (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--failed-output",
        default=DEFAULT_FAILED_OUTPUT,
        help=(
            "JSONL output for records whose solve verifier reward is not 1.0 "
            f"(default: {DEFAULT_FAILED_OUTPUT})."
        ),
    )
    parser.add_argument(
        "--passed-output",
        default=DEFAULT_PASSED_OUTPUT,
        help=(
            "JSONL output for records whose solve verifier reward is exactly 1.0 "
            f"(default: {DEFAULT_PASSED_OUTPUT})."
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
    outputs = {
        "--output": Path(args.output).resolve(),
        "--failed-output": Path(args.failed_output).resolve(),
        "--passed-output": Path(args.passed_output).resolve(),
    }
    if len(set(outputs.values())) != len(outputs):
        parser.error(
            "--output, --failed-output and --passed-output must be different files"
        )

    try:
        stats = collect_histories(
            args.audit_pattern,
            args.solve_pattern,
            output=args.output,
            failed_output=args.failed_output,
            passed_output=args.passed_output,
            jobs=args.jobs,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"matched {stats.matched_audit_paths} audit and "
        f"{stats.matched_solve_paths} solve history file(s) from "
        f"{stats.expanded_audit_patterns}+{stats.expanded_solve_patterns} "
        "expanded pattern(s)"
    )
    print(
        f"selected {stats.audit_histories} audit and {stats.solve_histories} "
        f"solve history(ies) for {stats.instances} instance(s); "
        f"paired={stats.paired_instances}, audit-only={stats.audit_only_instances}, "
        f"solve-only={stats.solve_only_instances}"
    )
    print(
        f"wrote {stats.audit_written} audit + {stats.solve_written} solve record(s) "
        f"to {args.output}; failed={stats.failed_written} to {args.failed_output}; "
        f"passed={stats.passed_written} to {args.passed_output}"
    )
    print(
        f"passed solve instances: {stats.passed_instances}; "
        f"dropped older histories: audit={stats.audit_duplicates_dropped}, "
        f"solve={stats.solve_duplicates_dropped}"
    )
    if stats.skipped:
        print(
            f"skipped {stats.skipped} unreadable history file(s)",
            file=sys.stderr,
        )
    if stats.matched_audit_paths == 0:
        print("warning: audit pattern matched no history files", file=sys.stderr)
    if stats.matched_solve_paths == 0:
        print("warning: solve pattern matched no history files", file=sys.stderr)
    if stats.audit_only_instances or stats.solve_only_instances:
        print(
            "warning: some instances are missing one pass; "
            "they are kept in the outputs with solve_reward=null when solve is missing",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
