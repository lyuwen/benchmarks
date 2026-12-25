"""Review-pass verdict parsing and prompt helpers for DeNovoSWE.

The derived DeNovoSWE harness workflow runs an implementation pass, then a
review pass in the *same* container, and, when the reviewer reports flaws, a
second implementation pass that receives the reviewer's findings.  This module
holds the parts that are independent of Docker: parsing the reviewer's JSON
verdict, extracting the reviewer's final answer from a harness history, and
rendering the review-feedback block appended to the fixer's implementation
prompt.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader


DEFAULT_REVIEW_VERDICT_FILE = "/tmp/denovoswe-review/verdict.json"
DEFAULT_REVIEW_PROMPT_PATH = Path(__file__).with_name("prompts") / "review.j2"
DEFAULT_REVIEW_FEEDBACK_PROMPT_PATH = (
    Path(__file__).with_name("prompts") / "review-feedback.j2"
)

REVIEW_STATUS_CLEAN = "clean"
REVIEW_STATUS_NEEDS_FIX = "needs_fix"
REVIEW_STATUS_INVALID = "invalid"
REVIEW_STATUS_ERROR = "error"

PASSED_FIELDS = ("passed", "pass", "success")
VERDICT_FIELDS = ("verdict", "status", "decision")
SUMMARY_FIELDS = ("summary", "reason", "rationale", "explanation", "comment")
ISSUES_FIELD = "issues"

MAX_TEXT_CHARS = 1_000_000
MAX_SUMMARY_CHARS = 4_000
MAX_ISSUE_CHARS = 4_000


@dataclass
class ReviewVerdict:
    """One review pass's verdict, normalized for the workflow."""

    status: str
    passed: bool | None = None
    summary: str | None = None
    issues: list[str] = field(default_factory=list)
    source: str | None = None
    error: str | None = None

    @property
    def needs_fix(self) -> bool:
        return self.status == REVIEW_STATUS_NEEDS_FIX

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "passed": self.passed,
            "summary": self.summary,
            "issues": self.issues,
            "source": self.source,
            "error": self.error,
        }


def truncate_text(text: str | None, limit: int) -> str:
    """Hard-cap a string for prompt output, marking the truncation."""
    if not text:
        return ""
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n[... {omitted} characters truncated ...]"


def message_text(content: Any) -> str | None:
    """Extract text from an OpenAI-style message content field."""
    if isinstance(content, str):
        return content.strip() or None
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text)
        if parts:
            return "\n".join(parts).strip()
    return None


def extract_final_text(history: dict[str, Any] | None) -> str | None:
    """Best-effort final answer from a harness history payload.

    Harness result events carry the answer under ``result`` (Claude Code) or
    ``text`` (DeepSeek Harness); when the event is missing, the last assistant
    message of the captured main trajectory is used instead.
    """
    if not history:
        return None
    run = history.get("run")
    if isinstance(run, dict):
        result = run.get("result")
        if isinstance(result, dict):
            for key in ("result", "text", "message", "answer", "response"):
                value = result.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        elif isinstance(result, str) and result.strip():
            return result.strip()
    messages = history.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            text = message_text(message.get("content"))
            if text:
                return text
    return None


def _extract_json_dict(text: str | None) -> dict[str, Any] | None:
    """Find the first JSON object in a free-form text blob.

    Tolerates fenced code blocks and surrounding prose by scanning balanced
    braces, so a reviewer reply like ``Verdict:\\n```json\\n{...}\\n``` `` parses.
    """
    if not text:
        return None
    candidate = text.strip()
    if not candidate:
        return None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed

    for fenced in re.findall(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL):
        try:
            parsed = json.loads(fenced.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    for start, char in enumerate(candidate):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(candidate)):
            current = candidate[end]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(candidate[start : end + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
    return None


def _first_field(data: dict[str, Any], fields: tuple[str, ...]) -> Any:
    for field_name in fields:
        if field_name in data and data[field_name] is not None:
            return data[field_name]
    return None


def _normalize_passed(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
        return None
    if isinstance(value, str):
        lowered = value.strip().lower().replace("-", "_")
        if lowered in {"true", "yes", "pass", "passed", "clean", "ok", "no_issues"}:
            return True
        if lowered in {
            "false",
            "no",
            "fail",
            "failed",
            "needs_fix",
            "issues",
            "broken",
        }:
            return False
    return None


def _normalize_issues(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [truncate_text(text, MAX_ISSUE_CHARS)] if text else []
    if isinstance(value, list):
        issues: list[str] = []
        for item in value:
            text = str(item).strip()
            if text:
                issues.append(truncate_text(text, MAX_ISSUE_CHARS))
        return issues
    text = str(value).strip()
    return [truncate_text(text, MAX_ISSUE_CHARS)] if text else []


def parse_review_verdict(
    verdict_text: str | None,
    answer_text: str | None = None,
) -> ReviewVerdict:
    """Parse the reviewer's verdict from its verdict file or final answer."""
    payload: dict[str, Any] | None = None
    source: str | None = None
    if verdict_text and verdict_text.strip():
        payload = _extract_json_dict(verdict_text[:MAX_TEXT_CHARS])
        if payload is not None:
            source = "verdict_file"
    if payload is None and answer_text and answer_text.strip():
        payload = _extract_json_dict(answer_text[:MAX_TEXT_CHARS])
        if payload is not None:
            source = "final_answer"
    if payload is None:
        return ReviewVerdict(
            status=REVIEW_STATUS_INVALID,
            error="reviewer produced no parseable verdict JSON",
        )

    raw_passed = _first_field(payload, PASSED_FIELDS)
    raw_verdict = _first_field(payload, VERDICT_FIELDS)
    if raw_passed is None and raw_verdict is None and ISSUES_FIELD not in payload:
        return ReviewVerdict(
            status=REVIEW_STATUS_INVALID,
            source=source,
            error=(
                "reviewer verdict has none of the required fields "
                "(passed / verdict / issues)"
            ),
        )

    passed = _normalize_passed(raw_passed)
    if passed is None and raw_verdict is not None:
        passed = _normalize_passed(raw_verdict)
    issues = _normalize_issues(payload.get(ISSUES_FIELD))
    summary_raw = _first_field(payload, SUMMARY_FIELDS)
    summary = (
        truncate_text(str(summary_raw).strip(), MAX_SUMMARY_CHARS)
        if summary_raw is not None
        else None
    )
    if passed is None:
        passed = not issues
    if issues:
        # The reviewer listed concrete flaws; never treat a contradictory
        # ``passed: true`` as clean.
        passed = False
    status = REVIEW_STATUS_CLEAN if passed else REVIEW_STATUS_NEEDS_FIX
    return ReviewVerdict(
        status=status,
        passed=passed,
        summary=summary,
        issues=issues,
        source=source,
    )


def render_review_feedback(
    prompt_path: str | Path,
    *,
    issues: list[str],
    summary: str | None,
    repo_path: str,
) -> str:
    """Render the reviewer-feedback block prepended to the fixer prompt."""
    path = Path(prompt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Review feedback template not found: {path}")
    environment = Environment(
        loader=FileSystemLoader(str(path.parent)),
        autoescape=False,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = environment.get_template(path.name)
    return template.render(
        issues=issues,
        summary=summary,
        repo_path=repo_path,
    )


def safe_read_text(workspace: Any, remote_path: str) -> str | None:
    """Read a text file from the container, treating a missing file as None."""
    try:
        return workspace.read_text(remote_path)
    except Exception:  # noqa: BLE001 - the verdict may legitimately be absent
        return None
