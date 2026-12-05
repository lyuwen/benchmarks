"""Fallback compaction-marker detection for harnesses without hint headers."""

from __future__ import annotations

from rollout_manager.capture import detect_compaction_markers


def test_detects_compaction_summarizer_request() -> None:
    messages = [
        {
            "role": "system",
            "content": "You are now acting as a compaction engine for this AI coding assistant. Condense the conversation.",
        },
        {"role": "user", "content": "old conversation"},
    ]
    assert detect_compaction_markers(messages) == (True, False)


def test_detects_post_compaction_checkpoint_prompt() -> None:
    messages = [
        {"role": "user", "content": "<compacted-summary>work so far</compacted-summary>"},
        {"role": "user", "content": "continue"},
    ]
    assert detect_compaction_markers(messages) == (False, True)
    messages = [
        {
            "role": "user",
            "content": "This is an automatically generated checkpoint condensing an earlier span of the conversation to free up context.",
        }
    ]
    assert detect_compaction_markers(messages) == (False, True)


def test_normal_prompt_is_not_marked() -> None:
    messages = [{"role": "user", "content": "Fix the failing test in repo.py"}]
    assert detect_compaction_markers(messages) == (False, False)
