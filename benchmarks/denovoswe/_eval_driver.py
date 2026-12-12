#!/usr/bin/env python3
"""In-container evaluation driver for DeNovoSWE.

This script runs *inside a fresh container started from the instance's official
DeNovoSWE image*.  It reproduces the reference evaluation procedure from
``thirdparty/AweAgent-2/aweagent/tasks/denovo_swe/evaluator.py``:

1. checkout ``parent_commit``;
2. run the vendored ``clean.sh`` so the container matches the state the agent
   saw (or skip it in ``validate_run`` mode);
3. re-inject the specification as ``README.md``;
4. apply the agent's code patch;
5. remove every test file / agent-authored verification script;
6. create the directories and pre-clean the add-only paths of ``test_patch``;
7. apply the golden ``test_patch`` (must fully apply -- no rejected hunks);
8. extract the optional binary fixture archive;
9. AST-remove ``failed_ptp`` tests so one broken collection cannot poison a file;
10. uninstall any cached copy of the package, then ``pip install -e .``;
11. run ``passed_ptp`` per test file (with a ``--collect-only`` pre-flight) and
    compute ``pass_rate = passed / |passed_ptp|``.

The host-side :mod:`benchmarks.denovoswe.judge` mounts a payload directory
(agent patch, test patch, README, clean.sh, optional binary tarball, config
JSON) read-only at ``/awe_eval`` and a writable output directory at
``/awe_out``, then executes::

    python /awe_eval/_eval_driver.py /awe_eval/config.json

The driver only uses the standard library so it works with whichever Python the
image ships.  It writes a JSON result (``accepted``, ``score``, ``details``) to
``config["result_file"]``.

The embedded helper scripts are vendored verbatim from
``thirdparty/AweAgent-2/aweagent/`` (``tasks/denovo_swe/_scripts.py`` and
``core/eval/utils.py``); see each constant for its origin.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any


# ── Vendored helper scripts ────────────────────────────────────────────────
# Origin: thirdparty/AweAgent-2/aweagent/tasks/denovo_swe/_scripts.py
REMOVE_TESTS_SCRIPT = r"""
import ast
import json
import sys
import os

def _names_to_remove(parts_list):
    targets = set()
    for parts in parts_list:
        if len(parts) == 1:
            targets.add((None, parts[0]))
        elif len(parts) >= 2:
            targets.add((parts[0], parts[1]))
    return targets

def remove_tests_from_file(filepath, targets):
    if not os.path.exists(filepath):
        return 0
    with open(filepath, "r") as f:
        source = f.read()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    lines = source.splitlines(keepends=True)
    ranges_to_remove = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (None, node.name) in targets:
                start = node.lineno - 1
                end = node.end_lineno
                ranges_to_remove.append((start, end))
        elif isinstance(node, ast.ClassDef):
            if (None, node.name) in targets:
                start = node.lineno - 1
                end = node.end_lineno
                ranges_to_remove.append((start, end))
                continue
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if (node.name, child.name) in targets:
                        start = child.lineno - 1
                        end = child.end_lineno
                        ranges_to_remove.append((start, end))
    if not ranges_to_remove:
        return 0
    ranges_to_remove.sort(reverse=True)
    for start, end in ranges_to_remove:
        while start > 0 and lines[start - 1].strip().startswith("@"):
            start -= 1
        del lines[start:end]
    with open(filepath, "w") as f:
        f.writelines(lines)
    return len(ranges_to_remove)

def main():
    with open(sys.argv[1]) as f:
        config = json.load(f)
    failed_tests = config["failed_tests"]
    total_removed = 0
    for filepath, parts_list in failed_tests.items():
        targets = _names_to_remove(parts_list)
        if targets:
            n = remove_tests_from_file(filepath, targets)
            total_removed += n
            if n:
                print(f"Removed {n} test(s) from {filepath}")
    print(f"Total removed: {total_removed}")

if __name__ == "__main__":
    main()
"""

# Origin: thirdparty/AweAgent-2/aweagent/tasks/denovo_swe/_scripts.py
UNINSTALL_PKG_SCRIPT = r"""
import ast, configparser, os, re, subprocess, sys

def get_pkg_name():
    if os.path.exists("setup.py"):
        try:
            with open("setup.py") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and hasattr(node, "keywords"):
                    for kw in node.keywords:
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                            return kw.value.value
        except Exception:
            pass
    if os.path.exists("pyproject.toml"):
        try:
            with open("pyproject.toml") as f:
                m = re.search(r'^\s*name\s*=\s*["\']([^"\']+)["\']', f.read(), re.MULTILINE)
                if m:
                    return m.group(1)
        except Exception:
            pass
    if os.path.exists("setup.cfg"):
        try:
            c = configparser.ConfigParser()
            c.read("setup.cfg")
            name = c.get("metadata", "name", fallback="")
            if name:
                return name
        except Exception:
            pass
    return os.path.basename(os.getcwd())

name = get_pkg_name()
if name:
    variants = {name, name.replace("-", "_"), name.replace("_", "-")}
    for v in variants:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", v],
                       capture_output=True)
    print(f"Uninstalled: {name}")
else:
    print("Could not determine package name, skipping uninstall")
"""

# Origin: thirdparty/AweAgent-2/aweagent/core/eval/utils.py
PYTEST_RUNNER_SCRIPT = r"""
import json, sys, os
import pytest

if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        config = json.load(f)
    test_ids = config["test_ids"]
    xml_path = config.get("xml_path", "/tmp/_awe_test_results.xml")
    sys.path.insert(0, os.getcwd())
    sys.argv = ["pytest"]
    args = ["-vv", f"--junitxml={xml_path}", "-o", "addopts=", "--rootdir=."] + test_ids
    ret = pytest.main(args)
    print("<pytest>true</pytest>" if ret == 0 else "<pytest>false</pytest>")
"""

EVAL_TIMEOUT_SEC = 1800  # per test-file budget, mirrors the reference evaluator

_SUMMARY_LINE_RE = re.compile(
    r"\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed)\b"
)
_COUNT_RE = re.compile(r"(\d+)\s+(\w+)")
_LABEL_MAP: dict[str, str] = {
    "passed": "passed",
    "pass": "passed",
    "failed": "failed",
    "fail": "failed",
    "failure": "failed",
    "failures": "failed",
    "error": "errors",
    "errors": "errors",
    "skipped": "skipped",
    "skip": "skipped",
    "warning": "warnings",
    "warnings": "warnings",
    "xfailed": "xfailed",
    "xfail": "xfailed",
    "xpassed": "xpassed",
    "xpass": "xpassed",
    "deselected": "deselected",
}

# Pytest node IDs whose class name leaked into the file path:
# ``tests/foo/TestBar.py::test_baz`` instead of ``tests/foo.py::TestBar::test_baz``.
_CLASS_AS_DIR_RE = re.compile(r"^(?P<prefix>.+)/(?P<cls>Test[A-Z][A-Za-z0-9_]*)\.py$")


# ── Process helpers ────────────────────────────────────────────────────────


def _run(
    command: str,
    *,
    cwd: str | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a shell command, returning a uniform result object."""
    exec_cwd = cwd if cwd and os.path.isdir(cwd) else None
    try:
        return subprocess.run(  # noqa: S602 - shell is required for the reference commands
            command,
            shell=True,
            cwd=exec_cwd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        timeout_stdout: object = exc.stdout
        timeout_stderr: object = exc.stderr
        stdout = timeout_stdout if isinstance(timeout_stdout, str) else ""
        stderr = timeout_stderr if isinstance(timeout_stderr, str) else ""
        timeout_note = f"\n[timed out after {timeout}s]"
        return subprocess.CompletedProcess(
            args=command,
            returncode=124,
            stdout=str(stdout),
            stderr=str(stderr) + timeout_note,
        )


def _ok(result: subprocess.CompletedProcess[str]) -> bool:
    return result.returncode == 0


def _output(result: subprocess.CompletedProcess[str]) -> str:
    return (result.stdout or "") + (result.stderr or "")


# ── Output truncation ──────────────────────────────────────────────────────


def head_tail_slice(text: str, head_bytes: int = 6000, tail_bytes: int = 4000) -> str:
    """Return a head+tail slice of ``text`` with a truncation marker.

    Pytest fatal/collection errors appear at the beginning of the output while
    the meaningful traceback frames are at the end, so keep both.
    """
    if len(text) <= head_bytes + tail_bytes:
        return text
    return (
        text[:head_bytes]
        + f"\n\n... [truncated {len(text) - head_bytes - tail_bytes} chars] ...\n\n"
        + text[-tail_bytes:]
    )


# ── Patch parsing ──────────────────────────────────────────────────────────


def parse_patch_files(patch: str) -> list[str]:
    """Extract target file paths from a unified diff patch."""
    files: set[str] = set()
    for match in re.finditer(r"^\+\+\+ b/(.+)$", patch, re.MULTILINE):
        path = match.group(1).strip()
        if path and path != "/dev/null":
            files.add(path)
    return sorted(files)


def files_added_by_test_patch(patch: str) -> list[str]:
    """Extract paths a patch creates as NEW files (add-only hunks)."""
    added: list[str] = []
    seen: set[str] = set()
    lines = patch.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != "--- /dev/null":
            continue
        if index + 1 >= len(lines):
            continue
        match = re.match(r"^\+\+\+ b/(.+)$", lines[index + 1])
        if not match:
            continue
        path = match.group(1).strip()
        if path and path != "/dev/null" and path not in seen:
            seen.add(path)
            added.append(path)
    return added


def apply_patch(workdir: str, patch_path: str) -> tuple[bool, str]:
    """Apply a patch with the reference fallback strategies.

    Returns ``(success, raw_output)``.  A ``git apply --reject`` run that exits
    1 counts as success because it applies the hunks it can and writes
    ``.rej`` files; the caller decides whether rejected hunks are fatal.
    """
    quoted = shlex.quote(patch_path)
    strategies = [
        (f"git apply --verbose {quoted}", False),
        (
            f"git apply --verbose --ignore-space-change --ignore-whitespace {quoted}",
            False,
        ),
        (f"patch --batch --fuzz=5 -p1 -i {quoted}", False),
        (f"git apply --verbose --reject {quoted}", True),
        (
            "git apply --verbose --reject --ignore-space-change "
            f"--ignore-whitespace {quoted}",
            True,
        ),
        (
            "git apply --verbose --reject --ignore-space-change "
            f"--ignore-whitespace --allow-empty {quoted}",
            True,
        ),
    ]
    outputs: list[str] = []
    for command, is_reject in strategies:
        result = _run(command, cwd=workdir, timeout=120)
        outputs.append(f"$ {command}\n{_output(result)}")
        if _ok(result):
            return True, "\n".join(outputs)
        if is_reject and result.returncode == 1:
            # Partial success: applied hunks + .rej files.
            return True, "\n".join(outputs)
    return False, "\n".join(outputs)


def _clear_reject_files(workdir: str) -> None:
    _run(
        "find . -name '*.rej' -type f -delete 2>/dev/null || true",
        cwd=workdir,
        timeout=60,
    )


# ── Binary fixtures ────────────────────────────────────────────────────────


def apply_binary_archive(
    workdir: str, archive_path: str, expected_files: list[str]
) -> str | None:
    """Extract the binary fixture tarball into the working tree."""
    if not archive_path or not os.path.exists(archive_path):
        return None
    extract = _run(
        f"tar --no-same-owner --overwrite -xzf {shlex.quote(archive_path)} "
        f"-C {shlex.quote(workdir)}",
        cwd=workdir,
        timeout=300,
    )
    if not _ok(extract):
        return f"tar_extract_failed:{extract.returncode}"
    if expected_files:
        sample = expected_files[:3]
        checks = " && ".join(f"test -e {shlex.quote(f)}" for f in sample)
        if not _ok(_run(checks, cwd=workdir, timeout=20)):
            print(f"[eval] binary archive extracted but sample missing: {sample}")
    return None


# ── Test-file cleanup ──────────────────────────────────────────────────────


def clean_all_test_files(workdir: str) -> None:
    """Remove test directories and agent-authored verification scripts.

    Mirrors ``aweagent/tasks/denovo_swe/_helpers.py::clean_all_test_files``:
    directories named test/tests/... are removed recursively, while
    test-pattern files are only removed at the workspace root so legitimate
    package modules such as ``pkg/test_client.py`` survive.
    """
    _run(
        "find . -type d | while read -r d; do "
        '  dn=$(basename "$d" | tr "[:upper:]" "[:lower:]"); '
        '  case "$dn" in '
        '    test|tests|testsuite|testsuites|testing|test_suite) rm -rf "$d" ;; '
        "  esac; "
        "done 2>/dev/null || true",
        cwd=workdir,
        timeout=120,
    )
    _run(
        "find . -maxdepth 1 -type f \\( "
        "-iname 'test_*.py' -o -iname '*_test.py' -o -iname '*_tests.py' "
        "-o -iname 'conftest.py' "
        "-o -iname 'verify_*.py' -o -iname 'verify_implementation.py' "
        "-o -iname 'check_*.py' "
        "\\) -delete 2>/dev/null || true",
        cwd=workdir,
        timeout=60,
    )
    _run(
        "find . -type d -name '.pytest_cache' -exec rm -rf {} + 2>/dev/null || true "
        "&& find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true",
        cwd=workdir,
        timeout=60,
    )


def remove_failed_tests(workdir: str, failed_ptp: list[str]) -> None:
    """AST-remove ``failed_ptp`` test functions/methods from test files."""
    file_parts: dict[str, list[list[str]]] = {}
    for test_id in failed_ptp:
        parts = str(test_id).split("::")
        if len(parts) < 2:
            continue
        file_parts.setdefault(parts[0], []).append(parts[1:])
    if not file_parts:
        return

    config_path = "/tmp/_awe_remove_tests_config.json"
    script_path = "/tmp/_awe_remove_tests.py"
    Path(script_path).write_text(REMOVE_TESTS_SCRIPT, encoding="utf-8")
    Path(config_path).write_text(
        json.dumps({"failed_tests": file_parts}), encoding="utf-8"
    )
    result = _run(
        f"python {shlex.quote(script_path)} {shlex.quote(config_path)}",
        cwd=workdir,
        timeout=60,
    )
    if _ok(result):
        print(f"[eval] removed failed_ptp tests: {result.stdout.strip()}")
    else:
        print(f"[eval] failed to remove failed_ptp tests: {result.stderr[:500]}")


# ── Pytest helpers ─────────────────────────────────────────────────────────


class PytestSummary:
    """Structured counts from a pytest summary line."""

    __slots__ = (
        "passed",
        "failed",
        "errors",
        "skipped",
        "warnings",
        "xfailed",
        "xpassed",
        "deselected",
    )

    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.errors = 0
        self.skipped = 0
        self.warnings = 0
        self.xfailed = 0
        self.xpassed = 0
        self.deselected = 0


def parse_pytest_summary(output: str) -> PytestSummary:
    """Parse the final pytest summary line into structured counts."""
    summary = PytestSummary()
    summary_line = ""
    for line in output.splitlines():
        if _SUMMARY_LINE_RE.search(line):
            summary_line = line
    if not summary_line:
        return summary
    for match in _COUNT_RE.finditer(summary_line):
        field_name = _LABEL_MAP.get(match.group(2).lower())
        if field_name:
            setattr(summary, field_name, int(match.group(1)))
    return summary


def group_tests_by_file(test_ids: list[str]) -> dict[str, list[str]]:
    """Group pytest node IDs by their source file."""
    groups: dict[str, list[str]] = {}
    for test_id in test_ids:
        groups.setdefault(test_id.split("::")[0], []).append(test_id)
    return groups


def sanitize_test_ids(workdir: str, test_ids: list[str]) -> list[str]:
    """Rewrite ``<dir>/Test<X>.py::<rest>`` -> ``<dir>.py::Test<X>::<rest>``.

    Only rewrites when ``<dir>.py`` is tracked by git, so a genuinely missing
    file keeps its malformed id visible instead of being silently masked.
    """
    if not test_ids:
        return []
    per_id: dict[str, tuple[str, str]] = {}
    candidate_files: set[str] = set()
    for test_id in test_ids:
        if not test_id or "::" not in test_id:
            continue
        head, _, rest = test_id.partition("::")
        match = _CLASS_AS_DIR_RE.match(head.strip())
        if not match:
            continue
        real_file = f"{match.group('prefix')}.py"
        fixed = f"{real_file}::{match.group('cls')}" + (f"::{rest}" if rest else "")
        candidate_files.add(real_file)
        per_id[test_id] = (real_file, fixed)

    if not candidate_files:
        return list(test_ids)

    quoted = " ".join(shlex.quote(p) for p in sorted(candidate_files))
    result = _run(
        f"git ls-files -- {quoted} 2>/dev/null || true", cwd=workdir, timeout=30
    )
    present = {
        line.strip() for line in (result.stdout or "").splitlines() if line.strip()
    }

    sanitized: list[str] = []
    seen: set[str] = set()
    for test_id in test_ids:
        info = per_id.get(test_id)
        if info is not None and info[0] in present:
            chosen = info[1]
        else:
            chosen = test_id
        if chosen in seen:
            continue
        seen.add(chosen)
        sanitized.append(chosen)
    return sanitized


def collect_test_ids(
    workdir: str, filepath: str, timeout: int = 120
) -> set[str] | None:
    """Return pytest node IDs collectible from ``filepath``.

    ``None`` means the collection command itself failed; the caller then falls
    back to running the recorded ids verbatim.
    """
    command = (
        "python -m pytest --collect-only -q --no-header "
        f"-o addopts= --rootdir=. {shlex.quote(filepath)}"
    )
    result = _run(command, cwd=workdir, timeout=timeout)
    output = _output(result)
    ids: set[str] = set()
    for line in output.splitlines():
        line = line.strip()
        if not line or "::" not in line:
            continue
        if line.startswith(("==", "ERROR", "WARNING", "INTERNALERROR", "<frozen")):
            continue
        ids.add(line)
    if not ids and not _ok(result):
        return None
    return ids


def run_pytest(workdir: str, test_ids: list[str], timeout: float) -> str:
    """Run specific pytest ids through the vendored runner script."""
    Path("/tmp/_awe_pytest_runner.py").write_text(
        PYTEST_RUNNER_SCRIPT, encoding="utf-8"
    )
    Path("/tmp/_awe_test_config.json").write_text(
        json.dumps({"test_ids": test_ids, "xml_path": "/tmp/_awe_test_results.xml"}),
        encoding="utf-8",
    )
    result = _run(
        "python /tmp/_awe_pytest_runner.py /tmp/_awe_test_config.json",
        cwd=workdir,
        timeout=timeout,
    )
    return _output(result)


# ── Evaluation orchestration ───────────────────────────────────────────────


def _result(
    *,
    accepted: bool,
    score: float,
    details: dict[str, Any],
) -> dict[str, Any]:
    return {"accepted": accepted, "score": score, "details": details}


def _error_result(code: str, **extra: Any) -> dict[str, Any]:
    details: dict[str, Any] = {"error": code}
    details.update(extra)
    return _result(accepted=False, score=0.0, details=details)


def _run_eval_tests(
    workdir: str,
    passed_ptp: list[str],
    failed_ptp: list[str],
    timeout: float,
) -> dict[str, Any]:
    """Run ``passed_ptp`` per file and compute the pass rate."""
    tests_to_run = sanitize_test_ids(workdir, list(passed_ptp))
    total_expected = len(tests_to_run)
    if not tests_to_run:
        return _error_result("no_test_ids")

    per_file_timeout = min(timeout, EVAL_TIMEOUT_SEC)
    file_groups = group_tests_by_file(tests_to_run)
    total_passed = 0
    total_failed = 0
    total_errors = 0
    all_outputs: list[str] = []
    per_file_details: dict[str, dict[str, Any]] = {}

    for filepath, file_tests in file_groups.items():
        try:
            collected_ids = collect_test_ids(workdir, filepath)
            if collected_ids is None:
                runnable = list(file_tests)
                missing: list[str] = []
                collection_error = "collection_failed"
            else:
                runnable = [t for t in file_tests if t in collected_ids]
                missing = [t for t in file_tests if t not in collected_ids]
                collection_error = None

            if runnable:
                raw_output = run_pytest(workdir, runnable, per_file_timeout)
                summary = parse_pytest_summary(raw_output)
                file_passed = (
                    summary.failed == 0
                    and summary.errors == 0
                    and summary.passed == len(runnable)
                )
            else:
                raw_output = (
                    f"[no runnable test IDs for {filepath}; expected "
                    f"{len(file_tests)}, collected "
                    f"{0 if collected_ids is None else len(collected_ids)}, "
                    f"missing {len(missing)}]"
                )
                summary = PytestSummary()
                file_passed = False

            total_passed += summary.passed
            total_failed += summary.failed
            # Missing ids are accounted as errors so the pass-rate denominator
            # stays ``total_expected`` (no score inflation).
            total_errors += summary.errors + len(missing)
            output_slice = head_tail_slice(raw_output)
            all_outputs.append(output_slice)
            per_file_details[filepath] = {
                "all_passed": file_passed and not missing,
                "passed": summary.passed,
                "failed": summary.failed,
                "errors": summary.errors + len(missing),
                "expected": len(file_tests),
                "collected": 0 if collected_ids is None else len(collected_ids),
                "missing_ids": len(missing),
                "collection_error": collection_error,
                "output": output_slice,
            }
        except Exception as exc:  # noqa: BLE001 - one file must not kill the run
            total_errors += len(file_tests)
            crash_line = f"[CRASH] {filepath}: {exc}"
            all_outputs.append(crash_line)
            per_file_details[filepath] = {
                "all_passed": False,
                "passed": 0,
                "failed": 0,
                "errors": len(file_tests),
                "expected": len(file_tests),
                "crash": str(exc),
                "output": crash_line,
            }

    total_ran = total_passed + total_failed + total_errors
    if total_ran != total_expected:
        unaccounted = total_expected - total_ran
        if unaccounted > 0:
            total_errors += unaccounted
    pass_rate = total_passed / total_expected if total_expected > 0 else 0.0
    all_passed = (
        total_passed == total_expected and total_failed == 0 and total_errors == 0
    )

    details: dict[str, Any] = {
        "total_expected": total_expected,
        "passed_ptp_count": len(passed_ptp),
        "failed_ptp_count_skipped": len(failed_ptp),
        "passed": total_passed,
        "failed": total_failed,
        "errors": total_errors,
        "pass_rate": pass_rate,
        "num_test_files": len(file_groups),
        "per_file": per_file_details,
        "output": head_tail_slice(
            "\n\n".join(all_outputs), head_bytes=8000, tail_bytes=4000
        ),
    }
    return _result(
        accepted=all_passed,
        score=1.0 if all_passed else pass_rate,
        details=details,
    )


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    """Run the full DeNovoSWE evaluation procedure."""
    workdir = str(config.get("workdir") or "/workspace")
    instance_id = str(config.get("instance_id") or "")
    validate_run = bool(config.get("validate_run"))
    test_patch = ""
    test_patch_path = str(config.get("test_patch") or "")
    if test_patch_path and os.path.exists(test_patch_path):
        test_patch = Path(test_patch_path).read_text(encoding="utf-8", errors="replace")

    # 1. Checkout the pre-fix baseline.
    parent_commit = str(config.get("parent_commit") or "")
    if parent_commit:
        checkout = _run(
            f"git checkout -f {shlex.quote(parent_commit)}",
            cwd=workdir,
            timeout=300,
        )
        if not _ok(checkout):
            return _error_result(
                "checkout_failed",
                stderr=head_tail_slice(_output(checkout)),
            )

    # 1.5/1.6. Clean the workspace and re-inject the spec (skipped in
    # validate_run mode, where the original source must stay in place).
    if not validate_run:
        clean_script = str(config.get("clean_script") or "")
        if not clean_script or not os.path.exists(clean_script):
            return _error_result("missing_clean_script")
        # clean.sh scans every discovered interpreter and purges caches; on
        # slow images this comfortably exceeds the reference runner's 300 s.
        clean = _run(
            f"bash {shlex.quote(clean_script)} {shlex.quote(workdir)}",
            cwd=workdir,
            timeout=900,
        )
        if not _ok(clean):
            return _error_result(
                "eval_clean_failed",
                stderr=head_tail_slice(_output(clean)),
            )
        readme = str(config.get("readme") or "")
        if readme and os.path.exists(readme):
            target = os.path.join(workdir, "README.md")
            with open(readme, "rb") as src, open(target, "wb") as dst:
                dst.write(src.read())

    # 2. Apply the agent's code patch.
    if not validate_run:
        agent_patch = str(config.get("agent_patch") or "")
        if not agent_patch or not os.path.exists(agent_patch):
            return _error_result("empty_patch")
        if os.path.getsize(agent_patch) == 0:
            return _error_result("empty_patch")
        applied, output = apply_patch(workdir, agent_patch)
        print(f"[eval] agent patch apply: {output[:2000]}")
        if not applied:
            return _error_result("patch_apply_failed", stderr=head_tail_slice(output))

    # 2.5. Diagnostics: confirm some Python source exists after the patch.
    after_patch = _run(
        "find . -name '*.py' -not -path './.git/*' | head -10",
        cwd=workdir,
        timeout=60,
    )
    print(f"[eval] files after patch apply: {_output(after_patch)[:300] or 'NONE'}")

    # 3. Remove every test file / agent verification script.
    clean_all_test_files(workdir)

    # 4. Ensure directories the golden test patch creates exist, then remove
    #    agent-created files at add-only paths so the patch applies cleanly.
    for path in parse_patch_files(test_patch):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(os.path.join(workdir, parent), exist_ok=True)
    for path in files_added_by_test_patch(test_patch):
        try:
            os.remove(os.path.join(workdir, path))
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"[eval] could not pre-clean {path}: {exc}")

    # 5. Apply the golden unit-test patch.  A rejected hunk is a hard error.
    _clear_reject_files(workdir)
    if test_patch:
        applied, output = apply_patch(workdir, test_patch_path)
        rej = _run(
            "find . -name '*.rej' -type f 2>/dev/null | head -5",
            cwd=workdir,
            timeout=30,
        )
        rejected = (rej.stdout or "").strip()
        if rejected:
            return _error_result(
                "test_patch_partial_apply",
                rejected_files=rejected,
                stderr=head_tail_slice(output),
            )
        print(f"[eval] test_patch apply: {output[:1000]}")
        if not applied:
            return _error_result(
                "test_patch_apply_failed", stderr=head_tail_slice(output)
            )
    elif not str(config.get("binary_archive") or ""):
        return _error_result("no_test_patch")

    bug_b = config.get("bug_b_overrides_agent_code") or []
    if bug_b:
        print(f"[eval] WARNING: {len(bug_b)} bug_b override paths present")

    # 5.5. Extract binary fixtures (unified diffs cannot carry binaries).
    binary_archive = str(config.get("binary_archive") or "")
    binary_error = apply_binary_archive(
        workdir, binary_archive, list(config.get("test_binary_files") or [])
    )
    if binary_error:
        return _error_result("binary_archive_apply_failed", reason=binary_error)

    # 6. Remove known-broken tests so they cannot crash collection.
    failed_ptp = [str(t) for t in (config.get("failed_ptp") or [])]
    if failed_ptp:
        remove_failed_tests(workdir, failed_ptp)

    # 7. Uninstall any cached copy, then install the agent's package.
    Path("/tmp/_awe_uninstall_pkg.py").write_text(
        UNINSTALL_PKG_SCRIPT, encoding="utf-8"
    )
    uninstall = _run("python /tmp/_awe_uninstall_pkg.py", cwd=workdir, timeout=60)
    print(f"[eval] uninstall: {_output(uninstall)[:500]}")
    install = _run("pip install -e . 2>&1", cwd=workdir, timeout=600)
    print(
        f"[eval] pip install -e . exit={install.returncode} tail={_output(install)[-500:]}"
    )
    if not _ok(install):
        return _error_result(
            "pip_install_failed",
            exit_code=install.returncode,
            stderr=head_tail_slice(_output(install)),
        )

    # 8. Run the expected tests and score.
    passed_ptp = [str(t) for t in (config.get("passed_ptp") or [])]
    eval_timeout = float(config.get("eval_timeout") or 1800)
    print(
        f"[eval] instance={instance_id} running {len(passed_ptp)} passed_ptp tests "
        f"({len(failed_ptp)} failed_ptp skipped)"
    )
    return _run_eval_tests(workdir, passed_ptp, failed_ptp, eval_timeout)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: _eval_driver.py <config.json>")
    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    result_path = str(config.get("result_file") or "/awe_out/result.json")
    Path(result_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        result = evaluate(config)
    except Exception as exc:  # noqa: BLE001 - always leave a machine-readable result
        result = _error_result(
            f"driver_exception:{type(exc).__name__}",
            message=str(exc),
            traceback=traceback.format_exc()[-4000:],
        )
    Path(result_path).write_text(json.dumps(result, indent=2, default=str))
    details = result.get("details") or {}
    print("### DENOVOSWE EVAL RESULT ###")
    print(
        json.dumps(
            {
                "accepted": result.get("accepted"),
                "score": result.get("score"),
                "error": details.get("error"),
                "pass_rate": details.get("pass_rate"),
                "passed": details.get("passed"),
                "total_expected": details.get("total_expected"),
            }
        )
    )


if __name__ == "__main__":
    main()
