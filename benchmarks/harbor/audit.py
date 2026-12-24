"""Self-containment audit support for Harbor tasks.

A privileged audit pass may inspect the task's ``solution/`` and ``tests/`` to
decide whether an independent solver can solve the task from the instruction
and the image alone.  The audit's only agent-authored text that may reach the
solver is a list of *instruction additions*: each addition must be justified by
a concrete verifier test and is screened by a deterministic leak guard before
it is appended to the original instruction.

The rest of this module materializes a "fixed" task directory for the solver
pass.  The fixed task never contains ``solution/``; tests are only uploaded by
the Harbor verifier *after* the solver finishes.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Literal

import toml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AuditValidationError(ValueError):
    """The audit report cannot be applied safely to the task."""


# ---------------------------------------------------------------------------
# Audit report schema (the agent's structured deliverable)
# ---------------------------------------------------------------------------

InstructionCategory = Literal[
    "api_contract", "behavior", "edge_case", "error", "value", "other"
]
FindingCategory = Literal[
    "instruction_completeness",
    "api_clarity",
    "network_dependency",
    "verifier_correctness",
    "environment",
    "solvability",
    "other",
]
Severity = Literal["blocker", "major", "minor"]
AuditVerdict = Literal["self_contained", "needs_fix", "unsolvable"]


class InstructionAddition(BaseModel):
    """One test-evidenced fact missing from the solver instruction."""

    model_config = ConfigDict(extra="ignore")

    requirement: str = Field(min_length=1)
    category: InstructionCategory = "other"
    evidence_path: str = Field(
        min_length=1,
        description="Verifier file under tests/ that requires this requirement.",
    )
    evidence_detail: str = Field(
        min_length=1,
        description="Test name, assertion, or command that requires the requirement.",
    )

    @field_validator("requirement", "evidence_path", "evidence_detail")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped


class VerifierFix(BaseModel):
    """A replacement for a verifier/test artifact under ``tests/``."""

    model_config = ConfigDict(extra="ignore")

    path: str = Field(min_length=1)
    operation: Literal["replace", "add", "delete"]
    content: str | None = None
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check_content(self) -> "VerifierFix":
        if self.operation in ("replace", "add") and self.content is None:
            raise ValueError(f"operation={self.operation!r} requires non-null content")
        if self.operation == "delete" and self.content not in (None, ""):
            raise ValueError("operation='delete' must not carry content")
        return self


class AuditFinding(BaseModel):
    """One concrete self-containment problem found by the audit."""

    model_config = ConfigDict(extra="ignore")

    category: FindingCategory
    severity: Severity
    evidence: str = Field(min_length=1)
    proposed_fix: str = Field(min_length=1)


class AuditReport(BaseModel):
    """Structured audit deliverable written to ``/audit/audit.json``."""

    model_config = ConfigDict(extra="ignore")

    task_id: str | None = None
    verdict: AuditVerdict
    summary: str = Field(min_length=1)
    findings: list[AuditFinding] = Field(default_factory=list)
    instruction_additions: list[InstructionAddition] = Field(default_factory=list)
    test_fixes: list[VerifierFix] = Field(default_factory=list)
    task_overrides: dict[str, Any] = Field(default_factory=dict)
    confidence: Literal["low", "medium", "high"] = "medium"
    notes: str | None = None

    @field_validator("findings", "instruction_additions", "test_fixes", mode="before")
    @classmethod
    def _none_to_empty_list(cls, value: Any) -> Any:
        return [] if value is None else value

    @field_validator("task_overrides", mode="before")
    @classmethod
    def _none_to_empty_dict(cls, value: Any) -> Any:
        return {} if value is None else value


# ---------------------------------------------------------------------------
# Task override allowlist
# ---------------------------------------------------------------------------

ALLOWED_TASK_OVERRIDES: dict[str, tuple[str, ...]] = {
    "verifier.timeout_sec": ("timeout",),
    "agent.timeout_sec": ("timeout",),
    "environment.allow_internet": ("bool",),
    "environment.network_mode": ("network_mode",),
    "agent.network_mode": ("network_mode",),
    "verifier.network_mode": ("network_mode",),
}

_NETWORK_MODES = ("public", "no-network")


def _validate_overrides(overrides: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key, value in overrides.items():
        spec = ALLOWED_TASK_OVERRIDES.get(key)
        if spec is None:
            errors.append(
                f"task_overrides.{key}: unsupported key; allowed keys are "
                + ", ".join(sorted(ALLOWED_TASK_OVERRIDES))
            )
            continue
        kind = spec[0]
        if kind == "timeout":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"task_overrides.{key}: expected a number")
            elif float(value) <= 0:
                errors.append(f"task_overrides.{key}: must be positive")
        elif kind == "bool":
            if not isinstance(value, bool):
                errors.append(f"task_overrides.{key}: expected a boolean")
        elif kind == "network_mode":
            normalized = str(value).strip().lower().replace("_", "-")
            if normalized not in _NETWORK_MODES:
                errors.append(f"task_overrides.{key}: expected one of {_NETWORK_MODES}")
    return errors


# ---------------------------------------------------------------------------
# Report validation and path safety
# ---------------------------------------------------------------------------


def _relative_parts_under_tests(raw: str) -> tuple[str, ...] | None:
    """Normalize a path to parts relative to the task's ``tests/`` directory.

    Accepts ``tests/foo`` and bare ``foo`` (relative to ``tests/``); rejects
    absolute paths, ``..`` segments, and empty paths.
    """
    raw = raw.strip().replace("\\", "/")
    raw = re.sub(r":\d+$", "", raw)  # tolerate a trailing :line reference
    path = Path(raw)
    if path.is_absolute():
        return None
    parts = tuple(path.parts)
    if not parts or any(part in ("", ".", "..") for part in parts):
        return None
    if parts[0] == "tests":
        parts = parts[1:]
    if not parts:
        return None
    return parts


def _resolve_tests_path(tests_dir: Path, parts: tuple[str, ...]) -> Path:
    target = (tests_dir / Path(*parts)).resolve()
    if not target.is_relative_to(tests_dir.resolve()):
        raise AuditValidationError(
            f"path {Path(*parts)!r} escapes the task tests directory"
        )
    return target


def validate_audit_report(task: Any, report: AuditReport) -> list[str]:
    """Return every reason the report cannot be applied to ``task``.

    The task is a :class:`benchmarks.harbor.task.HarborTask`; it is typed as
    ``Any`` to avoid a circular import at module import time.
    """
    errors: list[str] = []

    if report.verdict == "self_contained":
        if report.instruction_additions:
            errors.append(
                "verdict='self_contained' must not include instruction_additions"
            )
        if report.test_fixes:
            errors.append("verdict='self_contained' must not include test_fixes")
        if report.task_overrides:
            errors.append("verdict='self_contained' must not include task_overrides")
    elif report.verdict == "needs_fix":
        if not (
            report.instruction_additions or report.test_fixes or report.task_overrides
        ):
            errors.append(
                "verdict='needs_fix' requires at least one instruction addition, "
                "test fix, or task override"
            )
        if not report.findings:
            errors.append("verdict='needs_fix' requires at least one finding")
    elif report.verdict == "unsolvable":
        if not report.findings:
            errors.append("verdict='unsolvable' requires at least one finding")
        if not any(finding.severity == "blocker" for finding in report.findings):
            errors.append("verdict='unsolvable' requires at least one blocker finding")

    tests_dir = task.tests_dir
    for index, addition in enumerate(report.instruction_additions):
        parts = _relative_parts_under_tests(addition.evidence_path)
        if parts is None:
            errors.append(
                f"instruction_additions[{index}].evidence_path "
                f"{addition.evidence_path!r} is not a tests/-relative path"
            )
            continue
        try:
            evidence = _resolve_tests_path(tests_dir, parts)
        except AuditValidationError as exc:
            errors.append(f"instruction_additions[{index}].evidence_path: {exc}")
            continue
        if not evidence.is_file() and not evidence.is_dir():
            errors.append(
                f"instruction_additions[{index}].evidence_path "
                f"{addition.evidence_path!r} does not exist under tests/"
            )

    for index, fix in enumerate(report.test_fixes):
        parts = _relative_parts_under_tests(fix.path)
        if parts is None:
            errors.append(
                f"test_fixes[{index}].path {fix.path!r} is not a tests/-relative path"
            )
            continue
        content_lower = (fix.content or "").lower()
        for marker in ("/audit/", "fix.patch", "solve.sh", "bug.patch"):
            if marker in content_lower:
                errors.append(
                    f"test_fixes[{index}] references privileged material ({marker!r})"
                )
        try:
            target = _resolve_tests_path(tests_dir, parts)
        except AuditValidationError as exc:
            errors.append(f"test_fixes[{index}].path: {exc}")
            continue
        if fix.operation == "delete" and target.name == "test.sh" and len(parts) == 1:
            errors.append("test_fixes must not delete the verifier entrypoint test.sh")
        if fix.operation != "add" and not target.exists():
            errors.append(
                f"test_fixes[{index}].path {fix.path!r} does not exist for "
                f"operation={fix.operation!r}"
            )
        if fix.operation == "add" and target.exists():
            errors.append(
                f"test_fixes[{index}].path {fix.path!r} already exists; use "
                "operation='replace'"
            )

    errors.extend(_validate_overrides(report.task_overrides))
    return errors


# ---------------------------------------------------------------------------
# Instruction leak guard
# ---------------------------------------------------------------------------

_FORBIDDEN_INSTRUCTION_MARKERS = (
    "diff --git",
    "@@",
    "+++ b/",
    "--- a/",
    "fix.patch",
    "solve.sh",
    "bug.patch",
    "git apply",
    "patch -p",
    "/audit/",
    "reference solution",
    "reference patch",
    "gold solution",
    "gold patch",
    "hidden test",
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_added_patch_lines(patch: str) -> list[str]:
    added: list[str] = []
    for raw in patch.splitlines():
        if raw.startswith("+++"):
            continue
        if raw.startswith("+"):
            line = raw[1:].strip()
            if line:
                added.append(line)
    return added


_DECLARATION_RE = re.compile(
    r"^(?:"
    r"(?:pub\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|def|class|struct|enum|trait|"
    r"impl|interface|type|func|function|using|typedef|namespace|package|"
    r"import|use|mod|from|export|record|const|static|public|private|protected|"
    r"abstract|final|internal)\b"
    r")"
)


def _looks_like_declaration(line: str) -> bool:
    """Heuristic: a public declaration (allowed in an instruction) vs a body.

    Declarations are the contract the solver may need to know.  Statements,
    expressions, and code bodies are implementation and must not be copied
    from ``solution/`` into the solver instruction.
    """
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith(("#include", "#import")):
        return True
    if "{" in stripped or "}" in stripped:
        return False
    if re.search(
        r"\b(return|if|for|while|match|switch|break|continue|throw|raise|yield)\b",
        stripped,
    ):
        return False
    if _DECLARATION_RE.match(stripped):
        return True
    if stripped.endswith(";"):
        # C/C++-style declaration: `type name(args);`, not a statement call.
        if "=" in stripped:
            return False
        if "(" in stripped:
            return bool(
                re.match(r"^[A-Za-z_][\w\s\*&:<>,]*\s+[A-Za-z_]\w*\s*\(", stripped)
            )
        if re.match(
            r"^(?:pub\s+)?(?:const|static|let|var|type|using|typedef)\b", stripped
        ):
            return True
        return False
    if (
        "(" in stripped
        and stripped.endswith(")")
        and re.match(r"^[A-Za-z_][\w\s\*&:<>,]*\s+[A-Za-z_]\w*\s*\(", stripped)
    ):
        return True
    return False


def _hidden_test_names(tests_dir: Path) -> set[str]:
    names: set[str] = set()
    if not tests_dir.is_dir():
        return names
    for path in tests_dir.rglob("*"):
        if path.is_file():
            names.add(path.name)
    return names


class LeakViolation(BaseModel):
    rule: str
    detail: str


class LeakCheckResult(BaseModel):
    ok: bool
    violations: list[LeakViolation] = Field(default_factory=list)


def check_instruction_additions(
    additions: list[InstructionAddition],
    *,
    tests_dir: Path,
    solution_patch: str,
) -> LeakCheckResult:
    """Reject instruction text that copies implementation from the solution.

    Only *added* solution lines are considered: removed lines are visible in
    the base repository.  Declaration-shaped lines (signatures, type
    declarations) are allowed because the solver often needs the public API
    spelled out; code bodies and expressions are not.  Two consecutive copied
    solution lines are rejected even when each is declaration-shaped.
    """
    solution_lines = _extract_added_patch_lines(solution_patch)
    normalized = [_normalize(line) for line in solution_lines]
    implementation_lines = [
        norm
        for norm, line in zip(normalized, solution_lines)
        if len(norm) >= 12 and not _looks_like_declaration(line)
    ]
    consecutive_pairs = [
        (left, right)
        for left, right in zip(normalized, normalized[1:])
        if len(left) >= 8 and len(right) >= 8 and len(left) + len(right) >= 24
    ]
    hidden_names = _hidden_test_names(tests_dir)

    violations: list[LeakViolation] = []
    for index, addition in enumerate(additions):
        text = addition.requirement
        normalized_text = _normalize(text)
        lowered = text.lower()

        for marker in _FORBIDDEN_INSTRUCTION_MARKERS:
            if marker.lower() in lowered:
                violations.append(
                    LeakViolation(
                        rule="forbidden_reference",
                        detail=f"addition[{index}] references {marker!r}",
                    )
                )

        if "```" in text:
            violations.append(
                LeakViolation(
                    rule="code_fence",
                    detail=f"addition[{index}] contains a fenced code block",
                )
            )

        for name in sorted(hidden_names):
            if len(name) >= 6 and name in text:
                violations.append(
                    LeakViolation(
                        rule="hidden_test_reference",
                        detail=f"addition[{index}] names verifier file {name!r}",
                    )
                )

        for line in implementation_lines:
            if line in normalized_text:
                violations.append(
                    LeakViolation(
                        rule="solution_code",
                        detail=(
                            f"addition[{index}] copies a solution implementation "
                            f"line: {line[:120]!r}"
                        ),
                    )
                )

        for left, right in consecutive_pairs:
            if left in normalized_text and right in normalized_text:
                violations.append(
                    LeakViolation(
                        rule="solution_code_block",
                        detail=(
                            f"addition[{index}] copies consecutive solution lines: "
                            f"{left[:60]!r} / {right[:60]!r}"
                        ),
                    )
                )

    return LeakCheckResult(ok=not violations, violations=violations)


# ---------------------------------------------------------------------------
# Instruction composition and fixed-task materialization
# ---------------------------------------------------------------------------

_ADDENDUM_HEADER = "## Additional requirements"


def build_refined_instruction(
    original: str, additions: list[InstructionAddition]
) -> str:
    """Compose the refined instruction without rewriting the original text.

    The original instruction is preserved verbatim; only the test-evidenced
    requirement statements are appended.  Evidence paths/details stay in the
    audit record and are never shown to the solver.
    """
    if not additions:
        return original
    requirements = "\n".join(
        f"- {addition.requirement.strip()}" for addition in additions
    )
    return (
        f"{original.rstrip()}\n\n"
        f"{_ADDENDUM_HEADER}\n\n"
        "The following requirements are part of the task specification:\n\n"
        f"{requirements}\n"
    )


def solution_patch_text(task: Any) -> str:
    """Read the reference patch(es) for leak checking (empty when absent)."""
    solution_dir = Path(task.path) / "solution"
    if not solution_dir.is_dir():
        return ""
    patches = sorted(solution_dir.glob("*.patch")) + sorted(solution_dir.glob("*.diff"))
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace") for path in patches
    )


def _copy_task_without_solution(task: Any, target: Path) -> None:
    source = Path(task.path)

    def _ignore(directory: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        if Path(directory).resolve() == source.resolve():
            if "solution" in names:
                ignored.add("solution")
        for name in names:
            if name in ("__pycache__", ".git"):
                ignored.add(name)
        return ignored

    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, ignore=_ignore)


def _apply_test_fixes(target: Path, fixes: list[VerifierFix]) -> list[dict[str, str]]:
    applied: list[dict[str, str]] = []
    tests_dir = target / "tests"
    for fix in fixes:
        parts = _relative_parts_under_tests(fix.path)
        if parts is None:
            raise AuditValidationError(f"unsafe test fix path: {fix.path!r}")
        destination = _resolve_tests_path(tests_dir, parts)
        if fix.operation == "delete":
            if destination.is_dir():
                shutil.rmtree(destination)
            elif destination.exists():
                destination.unlink()
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(fix.content or "", encoding="utf-8")
        applied.append(
            {
                "path": f"tests/{Path(*parts).as_posix()}",
                "operation": fix.operation,
                "reason": fix.reason,
            }
        )
    return applied


def _apply_task_overrides(target: Path, overrides: dict[str, Any]) -> list[str]:
    if not overrides:
        return []
    toml_path = target / "task.toml"
    config = toml.loads(toml_path.read_text(encoding="utf-8"))
    for dotted, value in overrides.items():
        section, key = dotted.split(".", 1)
        if not isinstance(config.get(section), dict):
            config[section] = {}
        if spec := ALLOWED_TASK_OVERRIDES.get(dotted):
            if spec[0] == "network_mode":
                value = str(value).strip().lower().replace("_", "-")
            elif spec[0] == "timeout":
                value = float(value)
        config[section][key] = value
    toml_path.write_text(toml.dumps(config), encoding="utf-8")
    return sorted(overrides)


def materialize_fixed_task(
    task: Any,
    report: AuditReport,
    *,
    fixed_tasks_root: Path,
    enforce_leak_check: bool = True,
) -> dict[str, Any]:
    """Write the round-2 task directory and return what was applied.

    ``solution/`` is intentionally excluded from the fixed task.  When the
    leak guard rejects an instruction addition it is dropped (the original
    instruction and any non-instruction fixes are still applied) and the
    rejection is reported to the caller.
    """
    errors = validate_audit_report(task, report)
    if errors:
        raise AuditValidationError("; ".join(errors))

    fixed_tasks_root = fixed_tasks_root.resolve()
    target = (fixed_tasks_root / task.relative_path).resolve()
    if not target.is_relative_to(fixed_tasks_root):
        raise AuditValidationError(
            f"fixed task path {target} escapes {fixed_tasks_root}"
        )

    additions = (
        list(report.instruction_additions) if report.verdict != "unsolvable" else []
    )
    test_fixes = list(report.test_fixes) if report.verdict != "unsolvable" else []
    overrides = dict(report.task_overrides) if report.verdict != "unsolvable" else {}

    leak = check_instruction_additions(
        additions,
        tests_dir=Path(task.path) / "tests",
        solution_patch=solution_patch_text(task),
    )
    dropped: list[InstructionAddition] = []
    if enforce_leak_check and not leak.ok:
        dropped = additions
        additions = []

    _copy_task_without_solution(task, target)
    instruction = build_refined_instruction(task.instruction, additions)
    if instruction != task.instruction:
        (target / "instruction.md").write_text(instruction, encoding="utf-8")
    applied_test_fixes = _apply_test_fixes(target, test_fixes)
    applied_overrides = _apply_task_overrides(target, overrides)

    return {
        "fixed_task_path": str(target),
        "solution_excluded": not (target / "solution").exists(),
        "instruction_changed": instruction != task.instruction,
        "instruction_additions_applied": len(additions),
        "instruction_additions_dropped": [addition.requirement for addition in dropped],
        "test_fixes_applied": applied_test_fixes,
        "task_overrides_applied": applied_overrides,
        "leak_check": leak.model_dump(mode="json"),
    }


def materialize_passthrough_task(
    task: Any,
    *,
    fixed_tasks_root: Path,
) -> dict[str, Any]:
    """Copy the original task without ``solution/`` or any modifications."""
    fixed_tasks_root = fixed_tasks_root.resolve()
    target = (fixed_tasks_root / task.relative_path).resolve()
    if not target.is_relative_to(fixed_tasks_root):
        raise AuditValidationError(
            f"fixed task path {target} escapes {fixed_tasks_root}"
        )
    _copy_task_without_solution(task, target)
    return {
        "fixed_task_path": str(target),
        "solution_excluded": not (target / "solution").exists(),
        "instruction_changed": False,
        "instruction_additions_applied": 0,
        "instruction_additions_dropped": [],
        "test_fixes_applied": [],
        "task_overrides_applied": [],
    }


# ---------------------------------------------------------------------------
# Parsing the agent deliverable
# ---------------------------------------------------------------------------

_FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_audit_json(text: str) -> AuditReport:
    """Parse the audit JSON from raw text or a fenced block."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty audit report")

    candidates: list[str] = [stripped]
    fenced = _FENCED_BLOCK.search(stripped)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            return AuditReport.model_validate(json.loads(candidate))
        except Exception as exc:  # noqa: BLE001 - try the next candidate
            last_error = exc
    raise ValueError(f"could not parse audit JSON: {last_error}") from last_error
