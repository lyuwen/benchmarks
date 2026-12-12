"""Replay only the verifier for a finished ``harbor-infer`` trial.

Given a completed run (or the ``--output-dir`` parent), this locates the
persisted trial, copies its collected artifacts into a fresh replay directory,
and runs the same separate verifier sandbox that ``harbor-infer`` would have
run. The agent rollout is never repeated and the original ``output*.jsonl``
records are left untouched.

The outcome is written to ``<run-dir>/regrades/<instance>-<stamp>/regrade.json``
and can be overlaid for reporting with::

    harbor-eval <run-dir> --include-regrades

Requires a separate-verifier task (DeepSWE is one); shared-verifier replays
would need the original agent container and are rejected.

Usage::

    uv run --frozen python scripts/regrade_harbor_trial.py <run-dir-or-parent>
    uv run --frozen python scripts/regrade_harbor_trial.py <run> --instance <id>

Notes:
    * Set a writable ``DOCKER_CONFIG`` when the Docker CLI cannot write
      ``~/.docker`` (buildx activity files), e.g.
      ``DOCKER_CONFIG=$PWD/workspace/.docker``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.harbor.eval_infer import (
    load_attempt_records,
    select_representative,
)
from benchmarks.harbor.judge import run_separate_verifier
from benchmarks.harbor.task import load_tasks


def find_run_dir(path: str | Path) -> Path:
    """Return the leaf run directory containing attempt records.

    Accepts either a leaf ``harbor-infer`` run dir or its parent
    ``--output-dir``; the latter is searched recursively. Raises ``SystemExit``
    with the candidate list when the choice is ambiguous.
    """
    candidate = Path(path).expanduser().resolve()
    if not candidate.is_dir():
        raise SystemExit(f"run directory does not exist: {candidate}")
    if list(candidate.glob("output.critic_attempt_*.jsonl")):
        return candidate
    record_dirs = sorted(
        {record.parent for record in candidate.glob("**/output.critic_attempt_*.jsonl")}
    )
    if len(record_dirs) == 1:
        return record_dirs[0]
    if not record_dirs:
        raise SystemExit(f"no harbor-infer attempt records found under {candidate}")
    rendered = "\n  ".join(str(directory) for directory in record_dirs)
    raise SystemExit(
        f"{candidate} contains {len(record_dirs)} run dirs; pass one of:\n  {rendered}"
    )


def select_record(
    run_dir: Path,
    instance_id: str | None,
    primary_key: str,
) -> dict[str, Any]:
    """Pick the attempt harbor-eval will report, so the replay grades the same trial.

    ``harbor-eval`` considers every ``output.critic_attempt_*.jsonl`` and picks
    the best-scored, latest attempt. Reading only the first attempt file here
    could regrade attempt 1 while the summary reports attempt 2.
    """
    all_records = load_attempt_records(run_dir)
    candidates = {
        instance: records
        for instance, records in all_records.items()
        if records and isinstance(instance, str)
    }
    if not candidates:
        raise SystemExit(f"no attempt records in {run_dir}")
    if instance_id is not None:
        attempts = candidates.get(instance_id)
        if not attempts:
            raise SystemExit(
                f"instance {instance_id!r} not found; have: "
                + ", ".join(sorted(candidates))
            )
    elif len(candidates) == 1:
        instance_id, attempts = next(iter(candidates.items()))
    else:
        raise SystemExit(
            "run has multiple instances; pass --instance <id>. Available: "
            + ", ".join(sorted(candidates))
        )
    representative = select_representative(list(attempts), primary_key)
    if representative is None:
        raise SystemExit(f"no usable attempt record for {instance_id!r}")
    return representative


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Re-run only the separate verifier for a finished harbor-infer "
            "trial, without repeating the agent rollout."
        )
    )
    parser.add_argument(
        "run_dir",
        help="Leaf harbor-infer run directory, or the --output-dir parent.",
    )
    parser.add_argument(
        "--instance",
        default=None,
        help="Instance id to replay when the run contains more than one record.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_dir = find_run_dir(args.run_dir)
    print(f"run dir: {run_dir}")

    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    harbor = metadata.get("details", {}).get("harbor", {})
    settings = harbor.get("run_settings", {})
    tasks_path = harbor.get("tasks_path")
    if not tasks_path:
        raise SystemExit(f"{run_dir / 'metadata.json'} has no harbor.tasks_path")

    primary_key = str(settings.get("primary_reward_key") or "reward")
    record = select_record(run_dir, args.instance, primary_key)
    instance_id = record["instance_id"]
    test_result = record.get("test_result") or {}
    trial = test_result.get("trial") or {}
    trial_dir = run_dir / str(trial.get("trial_dir") or "")
    if not trial_dir.is_dir():
        raise SystemExit(f"trial dir not found: {trial_dir}")
    settings_payload = trial.get("effective_settings") or {}
    if (
        settings_payload.get("verifier_mode") == "shared"
        or trial.get("verifier_mode") == "shared"
    ):
        raise SystemExit(
            "this trial used a shared verifier; replay grading needs a separate "
            "verifier sandbox (agent container is gone)"
        )

    tasks = load_tasks(Path(tasks_path))
    task = next(
        (candidate for candidate in tasks.tasks if candidate.id == instance_id), None
    )
    if task is None:
        raise SystemExit(f"task {instance_id!r} not found in {tasks_path}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    replay_dir = run_dir / "regrades" / f"{instance_id}-{stamp}"
    replay_dir.mkdir(parents=True)
    source_artifacts = trial_dir / "artifacts"
    if source_artifacts.is_dir():
        shutil.copytree(source_artifacts, replay_dir / "artifacts")
        print(
            "replayed artifacts:",
            sorted(path.name for path in (replay_dir / "artifacts").iterdir()),
        )

    outcome = run_separate_verifier(
        task,
        trial_dir=replay_dir,
        run_dir=run_dir,
        agent_image=str(trial.get("image") or settings_payload.get("image") or ""),
        docker_image_prefix=settings.get("docker_image_prefix"),
        primary_reward_key=settings.get("primary_reward_key") or "reward",
        timeout_override=settings.get("verifier_timeout_override"),
        enabled=True,
        artifacts=None,
    )
    outcome["instance_id"] = instance_id
    outcome["attempt"] = int(record.get("_attempt") or 1)
    outcome["source_trial_dir"] = str(trial.get("trial_dir") or trial_dir)
    outcome["grading_id"] = replay_dir.name
    (replay_dir / "regrade.json").write_text(
        json.dumps(outcome, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(outcome, indent=2))
    print(
        f"\nregrade dir: {replay_dir}"
        f"\nreward: {outcome.get('reward')!r} (status={outcome.get('status')})"
        f"\noverlay with: harbor-eval {run_dir} --include-regrades"
    )
    return 0 if outcome.get("status") == "scored" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
