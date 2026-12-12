"""Tests for selecting passing Harbor trial histories."""

import json

import extract_harbor_histories as export


def _history(
    instance_id,
    *,
    reward=1.0,
    status="scored",
    verifier=None,
    include_test_result=True,
):
    history = {
        "instance_id": instance_id,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "done"},
        ],
        "model": "test/model",
        "tools": [],
        "temperature": 0.0,
        "top_p": 1.0,
        "trajectories": [
            {
                "type": "trajectory",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "done"},
                ],
            }
        ],
    }
    if include_test_result:
        history["test_result"] = {
            "verifier": verifier
            if verifier is not None
            else {"status": status, "reward": reward, "rewards": {"reward": reward}}
        }
    return history


def _write(
    run_dir,
    instance_id,
    *,
    attempt=1,
    execution="20260101T000000-aaaaaaaa",
    include_test_result=True,
    **kwargs,
):
    history = _history(instance_id, include_test_result=include_test_result, **kwargs)
    trial_dir = run_dir / "trials" / instance_id / f"attempt-{attempt}" / execution
    trial_dir.mkdir(parents=True, exist_ok=True)
    path = trial_dir / "history.json"
    path.write_text(json.dumps(history))
    return path


def _ids(candidates):
    return [candidate.history["instance_id"] for candidate in candidates]


def test_selects_only_passing_scored_histories(tmp_path):
    run = tmp_path / "run"
    _write(run, "passed", reward=1.0)
    _write(run, "failed", reward=0.0)
    _write(run, "errored", status="verifier_error", reward=None)
    _write(run, "timed_out", status="verifier_timeout", reward=None)
    _write(run, "unscored", status="unscored", reward=None)
    _write(run, "no-result", include_test_result=False)

    candidates, stats = export.select_passed_histories([run])

    assert _ids(candidates) == ["passed"]
    assert stats[0].scanned == 6
    assert stats[0].passed == 1
    assert stats[0].skipped["below_min_reward"] == 1
    assert stats[0].skipped["status=verifier_error"] == 1
    assert stats[0].skipped["status=verifier_timeout"] == 1
    assert stats[0].skipped["status=unscored"] == 1
    assert stats[0].skipped["no_test_result"] == 1


def test_min_reward_zero_keeps_scored_zero(tmp_path):
    run = tmp_path / "run"
    _write(run, "solved", reward=1.0)
    _write(run, "no-op", reward=0.0)

    candidates, _ = export.select_passed_histories([run], min_reward=0.0)

    assert _ids(candidates) == ["no-op", "solved"]
    assert {
        candidate.history["instance_id"]: candidate.reward for candidate in candidates
    } == {
        "no-op": 0.0,
        "solved": 1.0,
    }


def test_reward_key_selects_named_metric(tmp_path):
    run = tmp_path / "run"
    verifier = {
        "status": "scored",
        "reward": 0.0,
        "rewards": {"reward": 0.0, "f2p": 1.0, "p2p": 0.5},
    }
    _write(run, "named", verifier=verifier)

    default_candidates, _ = export.select_passed_histories([run])
    assert default_candidates == []

    candidates, _ = export.select_passed_histories([run], reward_key="f2p")
    assert _ids(candidates) == ["named"]
    assert candidates[0].reward == 1.0


def test_missing_reward_key_is_skipped(tmp_path):
    run = tmp_path / "run"
    _write(run, "task", verifier={"status": "scored", "rewards": {"reward": 1.0}})

    candidates, stats = export.select_passed_histories([run], reward_key="f2p")

    assert candidates == []
    assert stats[0].skipped["missing_reward_key=f2p"] == 1


def test_one_best_attempt_per_instance(tmp_path):
    run = tmp_path / "run"
    _write(
        run,
        "task",
        attempt=1,
        execution="20260101T000000-aaaaaaaa",
        reward=0.5,
    )
    _write(
        run,
        "task",
        attempt=2,
        execution="20260102T000000-bbbbbbbb",
        reward=1.0,
    )

    candidates, _ = export.select_passed_histories([run], min_reward=0.0)

    assert len(candidates) == 1
    assert candidates[0].reward == 1.0
    assert "attempt-2" in str(candidates[0].path)


def test_all_attempts_keeps_every_passing_history(tmp_path):
    run = tmp_path / "run"
    _write(run, "task", attempt=1, execution="20260101T000000-aaaaaaaa", reward=1.0)
    _write(run, "task", attempt=2, execution="20260102T000000-bbbbbbbb", reward=1.0)

    candidates, _ = export.select_passed_histories([run], all_attempts=True)

    assert len(candidates) == 2
    assert _ids(candidates) == ["task", "task"]


def test_multiple_runs_dedupe_across_runs(tmp_path):
    run_a = tmp_path / "run-a"
    run_b = tmp_path / "run-b"
    _write(run_a, "task-a", reward=1.0)
    _write(run_b, "task-a", execution="20260102T000000-bbbbbbbb", reward=0.5)
    _write(run_b, "task-b", reward=1.0)

    candidates, stats = export.select_passed_histories([run_a, run_b], min_reward=0.0)

    assert _ids(candidates) == ["task-a", "task-b"]
    assert [stat.passed for stat in stats] == [1, 2]
    # Highest reward wins across runs.
    assert (
        next(c for c in candidates if c.history["instance_id"] == "task-a").reward
        == 1.0
    )


def test_output_preserves_history_schema(tmp_path):
    run = tmp_path / "run"
    path = _write(run, "task", reward=1.0)
    original = json.loads(path.read_text())
    candidates, _ = export.select_passed_histories([run])
    output = tmp_path / "histories.jsonl"

    rows = export.write_histories_jsonl(candidates, output)

    assert rows == 1
    lines = output.read_text().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed == original
    assert parsed["trajectories"][0]["type"] == "trajectory"


def test_non_run_directory_is_reported(tmp_path):
    not_a_run = tmp_path / "not-a-run"
    not_a_run.mkdir()

    candidates, stats = export.select_passed_histories([not_a_run])

    assert candidates == []
    assert stats[0].skipped["not_a_harbor_run_dir"] == 1


def test_malformed_history_is_skipped(tmp_path):
    run = tmp_path / "run"
    trial_dir = run / "trials" / "broken" / "attempt-1" / "20260101T000000-aaaaaaaa"
    trial_dir.mkdir(parents=True)
    (trial_dir / "history.json").write_text("{not json")

    candidates, stats = export.select_passed_histories([run])

    assert candidates == []
    assert stats[0].skipped["malformed_json"] == 1


def test_main_cli(tmp_path):
    run = tmp_path / "run"
    _write(run, "passed", reward=1.0)
    _write(run, "failed", reward=0.0)
    output = tmp_path / "out" / "histories.jsonl"

    exit_code = export.main([str(run), "-o", str(output)])

    assert exit_code == 0
    assert len(output.read_text().splitlines()) == 1
    assert json.loads(output.read_text())["instance_id"] == "passed"


def test_main_cli_missing_run_dir(tmp_path, capsys):
    exit_code = export.main(
        [str(tmp_path / "missing"), "-o", str(tmp_path / "o.jsonl")]
    )

    assert exit_code == 2
    assert "run directory not found" in capsys.readouterr().err
    assert not (tmp_path / "o.jsonl").exists()


def test_main_cli_dry_run_writes_nothing(tmp_path):
    run = tmp_path / "run"
    _write(run, "passed", reward=1.0)
    output = tmp_path / "histories.jsonl"

    exit_code = export.main([str(run), "-o", str(output), "--dry-run"])

    assert exit_code == 0
    assert not output.exists()


def test_assistant_loss_mask_is_opt_in(tmp_path):
    run = tmp_path / "run"
    _write(run, "task", reward=1.0)

    candidates, _ = export.select_passed_histories([run])
    messages = candidates[0].history["messages"]
    assert all("loss_mask" not in message for message in messages)


def test_assistant_loss_mask_annotation(tmp_path):
    run = tmp_path / "run"
    _write(run, "task", reward=1.0)

    candidates, _ = export.select_passed_histories([run], assistant_loss_mask=True)
    messages = candidates[0].history["messages"]

    assert all("loss_mask" in message for message in messages)
    assert [message["loss_mask"] for message in messages] == [0, 0, 1]
    # Tool-call assistant turns are trained as well; non-assistant are not.
    assert messages[2]["role"] == "assistant"


def test_assistant_loss_mask_preserves_existing_masks(tmp_path):
    run = tmp_path / "run"
    history = _history("task", reward=1.0)
    history["messages"][1]["loss_mask"] = 7  # custom pipeline value
    trial_dir = run / "trials" / "task" / "attempt-1" / "20260101T000000-aaaaaaaa"
    trial_dir.mkdir(parents=True)
    (trial_dir / "history.json").write_text(json.dumps(history))

    candidates, _ = export.select_passed_histories([run], assistant_loss_mask=True)
    messages = candidates[0].history["messages"]

    assert messages[1]["loss_mask"] == 7
    assert messages[0]["loss_mask"] == 0
    assert messages[2]["loss_mask"] == 1


def test_cli_assistant_loss_mask_writes_masks(tmp_path):
    run = tmp_path / "run"
    _write(run, "task", reward=1.0)
    output = tmp_path / "histories.jsonl"

    exit_code = export.main([str(run), "-o", str(output), "--assistant-loss-mask"])

    assert exit_code == 0
    row = json.loads(output.read_text())
    assert [message["loss_mask"] for message in row["messages"]] == [0, 0, 1]
