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

Numeric index ranges such as ``[00000-04932]`` are expanded before globbing
(preserving zero padding).  The usual two-round layout differs only in the
``audit``/``solve`` directory, so pass one ``--pattern`` containing the literal
``{stage}`` placeholder; it is expanded to both passes::

    'logs/RUN/[00000-04932]/{stage}/**/trials/*/attempt-*/*/history.json'

Explicit ``--audit-pattern`` / ``--solve-pattern`` flags remain available when
the roots really differ.  Quote patterns so the shell does not expand brackets.

Memory: histories are never loaded into memory.  Paths are indexed by
``trials/<instance>`` (the naming pattern of Harbor trial directories), the
solve reward is read from the small sibling
``verifier/meta.json`` / ``reward.json`` / ``reward.txt`` files, and each
history is streamed line-by-line from its harness-written ``indent=2`` JSON into
a compact JSONL line with provenance fields injected at the top level.  Peak
memory is therefore bounded by a line buffer and the path index, not by the
~5k trajectories.  The streaming compactor expects the pretty-printed history
layout written by ``_write_history`` (``json.dumps(..., indent=2)``).

Example::

    python scripts/collect_harbor_audit_solve_histories.py \\
      --pattern 'logs/RUN/[00000-04932]/{stage}/**/trials/*/attempt-*/*/history.json' \\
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
from typing import Any, BinaryIO, Iterable, Sequence

import orjson
from tqdm import tqdm


DEFAULT_OUTPUT = "audit_solve_histories.jsonl"
DEFAULT_FAILED_OUTPUT = "audit_solve_failed.jsonl"
DEFAULT_PASSED_OUTPUT = "audit_solve_passed.jsonl"
PASSED_REWARD = 1.0
STAGE_AUDIT = "audit"
STAGE_SOLVE = "solve"
STAGE_PLACEHOLDER = "{stage}"

_INDEX_RANGE = re.compile(r"\[(\d+)-(\d+)\]")
_JSON_WS = b" \t\r\n"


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


def expand_stage_patterns(
    patterns: Iterable[str],
) -> tuple[list[str], list[str]]:
    """Expand one glob containing ``{stage}`` into audit and solve patterns."""
    audit: list[str] = []
    solve: list[str] = []
    for pattern in patterns:
        if STAGE_PLACEHOLDER not in pattern:
            raise ValueError(f"pattern must contain {STAGE_PLACEHOLDER!r}: {pattern!r}")
        audit.append(pattern.replace(STAGE_PLACEHOLDER, STAGE_AUDIT))
        solve.append(pattern.replace(STAGE_PLACEHOLDER, STAGE_SOLVE))
    return audit, solve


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


def _coerce_reward(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _solve_reward_from_path(history_path: Path | None) -> float | None:
    """Read the solve reward from the sibling verifier artifacts.

    The history path is ``.../trials/<id>/attempt-<n>/<exec>/history.json``;
    Harbor writes the small reward files under the sibling ``verifier/``
    directory.  Using them avoids reading the much larger solve history merely
    to decide whether the instance passed.
    """
    if history_path is None:
        return None
    verifier_dir = history_path.parent / "verifier"

    meta_path = verifier_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = orjson.loads(meta_path.read_bytes())
        except (OSError, orjson.JSONDecodeError):
            meta = None
        if isinstance(meta, dict):
            reward = _coerce_reward(meta.get("reward"))
            if reward is not None:
                return reward
            rewards = meta.get("rewards")
            if isinstance(rewards, dict):
                reward = _coerce_reward(rewards.get("reward"))
                if reward is not None:
                    return reward

    reward_json = verifier_dir / "reward.json"
    if reward_json.is_file():
        try:
            rewards = orjson.loads(reward_json.read_bytes())
        except (OSError, orjson.JSONDecodeError):
            rewards = None
        if isinstance(rewards, dict):
            reward = _coerce_reward(rewards.get("reward"))
            if reward is not None:
                return reward

    reward_txt = verifier_dir / "reward.txt"
    if reward_txt.is_file():
        try:
            return float(reward_txt.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None
    return None


def _instance_id_from_path(path: Path) -> str | None:
    """Return the Harbor instance directory from ``.../trials/<id>/...``."""
    parts = path.parts
    if "trials" in parts:
        index = parts.index("trials")
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def _history_is_streamable(path: Path) -> bool:
    """Check the cheap invariants of the harness's pretty-printed history JSON.

    ``_write_history`` writes ``json.dumps(..., indent=2)``, so the first
    non-whitespace byte is ``{`` followed by a newline and the last
    non-whitespace byte is the closing ``}``.  This validation reads only the
    first/last few kilobytes; it does not parse the large trajectory payload.
    """
    try:
        with path.open("rb") as handle:
            prefix = handle.read(8192)
            if not prefix:
                return False
            stripped = prefix.lstrip(_JSON_WS)
            if not stripped.startswith(b"{"):
                return False
            rest = stripped[1:].lstrip(b" \t")
            if not (rest.startswith(b"\n") or rest.startswith(b"\r\n")):
                return False
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            if size < 2:
                return False
            handle.seek(max(0, size - 8192))
            tail = handle.read().rstrip(_JSON_WS)
            return bool(tail) and tail.endswith(b"}")
    except OSError:
        return False


def _index_paths(
    paths: Sequence[Path],
) -> tuple[dict[str, list[tuple[int, Path]]], int]:
    """Index history paths by instance without retaining history contents.

    Returns ``(candidates_by_instance, skipped)`` where each candidate list is
    sorted newest-first by modification time and path.  Only paths and mtimes
    are kept; history payloads are streamed later, one file at a time.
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
            skipped += 1
            print(
                f"warning: skipping history path without trials/<instance> "
                f"layout: {path}",
                file=sys.stderr,
            )
            continue
        index.setdefault(instance_id, []).append((mtime_ns, path))

    for candidates in index.values():
        candidates.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    return index, skipped


def _select_history_path(
    candidates: Sequence[tuple[int, Path]], *, stage: str
) -> tuple[Path | None, int]:
    """Pick the newest streamable history for one instance and pass."""
    skipped = 0
    for _mtime_ns, path in candidates:
        if _history_is_streamable(path):
            return path, skipped
        skipped += 1
        print(
            f"warning: skipping unreadable {stage} history {path}",
            file=sys.stderr,
        )
    return None, skipped


def _write_all(handles: Sequence[BinaryIO], text: str) -> None:
    data = text.encode("utf-8")
    for handle in handles:
        handle.write(data)


def _stream_history_to_handles(
    source: Path,
    handles: Sequence[BinaryIO],
    metadata: dict[str, Any],
) -> bool:
    """Stream one pretty-printed history JSON object as a compact JSONL line.

    The write is streamed line-by-line, so the trajectory/message payload never
    has to be loaded into memory.  Added provenance fields are inserted at the
    top level.  On failure, all destination handles are rewound to their
    pre-record positions.
    """
    fragment = orjson.dumps(metadata).decode("utf-8")[1:-1]
    positions = [handle.tell() for handle in handles]
    try:
        with source.open("r", encoding="utf-8", newline="") as handle:
            saw_open = False
            wrote_member = False
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if not saw_open:
                    if stripped != "{":
                        raise ValueError("history is not a JSON object")
                    saw_open = True
                    _write_all(handles, "{" + fragment)
                    continue
                if raw_line.rstrip() == "}" and not raw_line.startswith((" ", "\t")):
                    _write_all(handles, "}")
                    _write_all(handles, "\n")
                    return True
                if not wrote_member:
                    _write_all(handles, "," + stripped)
                    wrote_member = True
                else:
                    _write_all(handles, stripped)
            raise ValueError("history is missing its closing brace")
    except (OSError, UnicodeDecodeError, ValueError):
        for handle, position in zip(handles, positions):
            handle.seek(position)
            handle.truncate()
        return False


def _record_metadata(
    *,
    stage: str,
    solve_reward: float | None,
    passed: bool,
    audit_path: Path | None,
    solve_path: Path | None,
) -> dict[str, Any]:
    """Build the top-level provenance fields injected into one history."""
    return {
        "stage": stage,
        "solve_reward": solve_reward,
        "solve_passed": passed,
        "audit_history_path": str(audit_path) if audit_path is not None else None,
        "solve_history_path": str(solve_path) if solve_path is not None else None,
    }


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

    audit_index, audit_index_skipped = _index_paths(audit_paths)
    solve_index, solve_index_skipped = _index_paths(solve_paths)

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
            audit_path, audit_skipped = _select_history_path(
                audit_candidates, stage=STAGE_AUDIT
            )
            solve_path, solve_skipped = _select_history_path(
                solve_candidates, stage=STAGE_SOLVE
            )
            skipped += audit_skipped + solve_skipped
            audit_duplicates += (
                len(audit_candidates)
                - (1 if audit_path is not None else 0)
                - audit_skipped
            )
            solve_duplicates += (
                len(solve_candidates)
                - (1 if solve_path is not None else 0)
                - solve_skipped
            )

            if audit_path is None and solve_path is None:
                continue
            solve_reward = _solve_reward_from_path(solve_path)
            passed = solve_reward == PASSED_REWARD
            targets = [
                output_handle,
                passed_handle if passed else failed_handle,
            ]

            audit_ok = False
            solve_ok = False
            if audit_path is not None:
                if _stream_history_to_handles(
                    audit_path,
                    targets,
                    _record_metadata(
                        stage=STAGE_AUDIT,
                        solve_reward=solve_reward,
                        passed=passed,
                        audit_path=audit_path,
                        solve_path=solve_path,
                    ),
                ):
                    audit_ok = True
                    audit_written += 1
                    if passed:
                        passed_written += 1
                    else:
                        failed_written += 1
                else:
                    skipped += 1
                    print(
                        f"warning: skipping unreadable {STAGE_AUDIT} history "
                        f"{audit_path}",
                        file=sys.stderr,
                    )

            if solve_path is not None:
                if _stream_history_to_handles(
                    solve_path,
                    targets,
                    _record_metadata(
                        stage=STAGE_SOLVE,
                        solve_reward=solve_reward,
                        passed=passed,
                        audit_path=audit_path,
                        solve_path=solve_path,
                    ),
                ):
                    solve_ok = True
                    solve_written += 1
                    if passed:
                        passed_written += 1
                    else:
                        failed_written += 1
                else:
                    skipped += 1
                    print(
                        f"warning: skipping unreadable {STAGE_SOLVE} history "
                        f"{solve_path}",
                        file=sys.stderr,
                    )

            if audit_ok or solve_ok:
                instances += 1
                if audit_ok:
                    audit_histories += 1
                if solve_ok:
                    solve_histories += 1
                if audit_ok and solve_ok:
                    paired += 1
                elif audit_ok:
                    audit_only += 1
                else:
                    solve_only += 1
            if passed and solve_ok:
                passed_instances += 1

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
            "one record per pass for every instance plus solve-passed/failed "
            "subsets."
        )
    )
    parser.add_argument(
        "--pattern",
        action="append",
        metavar="GLOB",
        help=(
            "Single history glob containing the literal placeholder {stage}, "
            "for example "
            "'logs/RUN/[00000-04932]/{stage}/**/trials/*/attempt-*/*/history.json'. "
            "It is expanded to the audit and solve patterns. Numeric ranges "
            "like [00000-04932] are expanded before globbing. Repeat to "
            "collect multiple roots."
        ),
    )
    parser.add_argument(
        "--audit-pattern",
        action="append",
        default=None,
        metavar="GLOB",
        help=(
            "Explicit audit history glob pattern (alternative to --pattern). "
            "Use with --solve-pattern."
        ),
    )
    parser.add_argument(
        "--solve-pattern",
        action="append",
        default=None,
        metavar="GLOB",
        help=(
            "Explicit solve history glob pattern (alternative to --pattern). "
            "Use with --audit-pattern."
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

    audit_patterns = list(args.audit_pattern or [])
    solve_patterns = list(args.solve_pattern or [])
    if args.pattern:
        try:
            stage_audit, stage_solve = expand_stage_patterns(args.pattern)
        except ValueError as exc:
            parser.error(str(exc))
        audit_patterns.extend(stage_audit)
        solve_patterns.extend(stage_solve)
    if not audit_patterns or not solve_patterns:
        parser.error(
            "provide --pattern with {stage}, or both --audit-pattern and --solve-pattern"
        )

    try:
        stats = collect_histories(
            audit_patterns,
            solve_patterns,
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
