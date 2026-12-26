"""Tests for flattening multi-stage review histories into training rows."""

import json

import extract_review_trajectories_jsonl as extract


def _message(role, content, **extra):
    return {"role": role, "content": content, **extra}


def _stage_trajectory(trajectory_id, stage_label, messages, **extra):
    return {
        "trajectory_id": trajectory_id,
        "workflow_stage_label": stage_label,
        "workflow_stage_kind": extra.pop("kind", "implementation"),
        "workflow_stage_round": extra.pop("round", None),
        "messages": [dict(message) for message in messages],
        **extra,
    }


def _documented(stage_label):
    return {
        "system": _message("system", "sys"),
        "user": _message("user", "task"),
        "assistant": _message("assistant", f"answer from {stage_label}"),
    }


def _history(trajectories):
    return {
        "instance_id": "instance",
        "messages": [_message("system", "sys"), _message("user", "task")],
        "tools": [],
        "evaluation": True,
        "trajectories": trajectories,
    }


def test_emits_all_stage_trajectories_with_embedded_masks_and_final_reward():
    implemented = _documented("implement")
    reviewed = _documented("review")
    fixed = _documented("fix")
    for message in (
        implemented["assistant"],
        reviewed["assistant"],
        fixed["assistant"],
    ):
        message["loss_mask"] = 1
    implemented["assistant"]["loss_mask"] = 0

    history = _history(
        [
            _stage_trajectory(
                "stage:implement",
                "implement",
                list(implemented.values()),
                kind="implementation",
            ),
            _stage_trajectory(
                "stage:review1",
                "review1",
                list(reviewed.values()),
                kind="review",
                round=1,
            ),
            _stage_trajectory(
                "stage:fix1",
                "fix1",
                list(fixed.values()),
                kind="fix",
                round=1,
            ),
        ]
    )

    rows = extract.extract_stage_trajectory_rows(history)

    assert [row["trajectory_id"] for row in rows] == [
        "stage:implement",
        "stage:review1",
        "stage:fix1",
    ]
    assert all(row["evaluation"] is True for row in rows)
    metadata = [json.loads(row["metadata"]) for row in rows]
    assert [item["workflow_stage_label"] for item in metadata] == [
        "implement",
        "review1",
        "fix1",
    ]
    assert [item["workflow_stage_kind"] for item in metadata] == [
        "implementation",
        "review",
        "fix",
    ]

    assistant_masks = [
        next(
            message["loss_mask"]
            for message in row["messages"]
            if message.get("role") == "assistant"
        )
        for row in rows
    ]
    assert assistant_masks == [0, 1, 1]


def test_stage_boundaries_do_not_mask_identical_assistant_messages():
    shared_assistant = _message("assistant", "same answer")
    history = {
        "instance_id": "instance",
        "messages": [
            _message("system", "sys"),
            _message("user", "task"),
            _message("assistant", "same answer", loss_mask=1),
        ],
        "evaluation": True,
        "trajectories": [
            _stage_trajectory(
                "stage:implement",
                "implement",
                [
                    _message("system", "sys"),
                    _message("user", "task"),
                    dict(shared_assistant),
                ],
            ),
            _stage_trajectory(
                "stage:fix1",
                "fix1",
                [
                    _message("system", "sys"),
                    _message("user", "task"),
                    dict(shared_assistant),
                ],
            ),
        ],
    }

    rows = extract.extract_stage_trajectory_rows(history)

    masks = [
        next(
            message["loss_mask"]
            for message in row["messages"]
            if message.get("role") == "assistant"
        )
        for row in rows
    ]
    assert masks == [1, 1]


def test_falls_back_to_trajectory_level_loss_mask_array():
    history = _history(
        [
            _stage_trajectory(
                "stage:implement",
                "implement",
                [
                    _message("system", "sys"),
                    _message("user", "task"),
                    _message("assistant", "answer"),
                ],
                loss_mask=[0, 0, 1],
            )
        ]
    )

    row = extract.extract_stage_trajectory_rows(history)[0]

    assert [message["loss_mask"] for message in row["messages"]] == [0, 0, 1]
