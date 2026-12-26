"""Tests for the DeNovoSWE review-pass helper module."""

from __future__ import annotations

from benchmarks.denovoswe.review import (
    DEFAULT_REVIEW_FEEDBACK_PROMPT_PATH,
    REVIEW_STATUS_CLEAN,
    REVIEW_STATUS_INVALID,
    REVIEW_STATUS_NEEDS_FIX,
    extract_final_text,
    parse_review_verdict,
    render_review_feedback,
)


def test_parse_review_verdict_clean_from_verdict_file() -> None:
    verdict = parse_review_verdict(
        '{"passed": true, "summary": "complete", "issues": []}',
        None,
    )
    assert verdict.status == REVIEW_STATUS_CLEAN
    assert verdict.passed is True
    assert verdict.issues == []
    assert verdict.summary == "complete"
    assert verdict.source == "verdict_file"


def test_parse_review_verdict_falls_back_to_final_answer() -> None:
    answer = """Review finished.

```json
{"verdict": "fail", "summary": "missing API", "issues": ["pkg.mod.func is missing"]}
```
"""
    verdict = parse_review_verdict(None, answer)
    assert verdict.status == REVIEW_STATUS_NEEDS_FIX
    assert verdict.passed is False
    assert verdict.issues == ["pkg.mod.func is missing"]
    assert verdict.source == "final_answer"


def test_parse_review_verdict_infers_failure_from_issues() -> None:
    verdict = parse_review_verdict('{"issues": ["wrong return value"]}', None)
    assert verdict.status == REVIEW_STATUS_NEEDS_FIX
    assert verdict.passed is False
    assert verdict.issues == ["wrong return value"]


def test_parse_review_verdict_treats_contradictory_issues_as_flaws() -> None:
    verdict = parse_review_verdict(
        '{"passed": true, "summary": "mostly ok", "issues": ["broken import"]}',
        None,
    )
    assert verdict.status == REVIEW_STATUS_NEEDS_FIX
    assert verdict.passed is False


def test_parse_review_verdict_requires_a_verdict_field() -> None:
    verdict = parse_review_verdict('{"summary": "looks fine"}', None)
    assert verdict.status == REVIEW_STATUS_INVALID
    assert verdict.error is not None


def test_parse_review_verdict_unparseable_text_is_invalid() -> None:
    verdict = parse_review_verdict("no JSON here", "still no JSON")
    assert verdict.status == REVIEW_STATUS_INVALID
    assert verdict.needs_fix is False


def test_extract_final_text_prefers_run_result_and_falls_back_to_messages() -> None:
    assert (
        extract_final_text({"run": {"result": {"result": "final text"}}})
        == "final text"
    )
    assert (
        extract_final_text(
            {"messages": [{"role": "assistant", "content": "last answer"}]}
        )
        == "last answer"
    )


def test_render_review_feedback_includes_issues_and_repo_path() -> None:
    text = render_review_feedback(
        DEFAULT_REVIEW_FEEDBACK_PROMPT_PATH,
        issues=["fix the return type", "add the missing module"],
        summary="two issues",
        repo_path="/workspace/repo/",
    )
    assert "/workspace/repo/" in text
    assert "two issues" in text
    assert "fix the return type" in text
    assert "add the missing module" in text
    assert "{{" not in text
    assert "{%" not in text


def test_render_review_feedback_handles_empty_issue_list() -> None:
    text = render_review_feedback(
        DEFAULT_REVIEW_FEEDBACK_PROMPT_PATH,
        issues=[],
        summary=None,
        repo_path="/workspace/repo/",
    )
    assert "did not list individual issues" in text
    assert "(no summary provided)" in text
