"""Tests for the self-contained DeNovoSWE evaluation driver helpers."""

from __future__ import annotations

from benchmarks.denovoswe import _eval_driver as driver


def test_parse_pytest_summary_reads_last_summary_line() -> None:
    output = (
        "tests/test_a.py::test_1 PASSED\n"
        "tests/test_a.py::test_2 FAILED\n"
        "=========================== short test summary info ===================\n"
        "1 passed, 1 failed, 2 errors in 1.20s\n"
    )
    summary = driver.parse_pytest_summary(output)
    assert summary.passed == 1
    assert summary.failed == 1
    assert summary.errors == 2


def test_parse_pytest_summary_empty_output() -> None:
    summary = driver.parse_pytest_summary("no tests here")
    assert (summary.passed, summary.failed, summary.errors) == (0, 0, 0)


def test_files_added_by_test_patch_only_additions() -> None:
    patch = (
        "diff --git a/tests/test_new.py b/tests/test_new.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_new.py\n"
        "@@ -0,0 +1 @@\n"
        "+import pytest\n"
        "diff --git a/setup.py b/setup.py\n"
        "--- a/setup.py\n"
        "+++ b/setup.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
        "diff --git a/tests/data.json b/tests/data.json\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/data.json\n"
        "@@ -0,0 +1 @@\n"
        "+{}\n"
    )

    assert driver.files_added_by_test_patch(patch) == [
        "tests/test_new.py",
        "tests/data.json",
    ]
    # Every target path (added or modified) is materialised by parse_patch_files.
    assert driver.parse_patch_files(patch) == [
        "setup.py",
        "tests/data.json",
        "tests/test_new.py",
    ]


def test_group_tests_by_file() -> None:
    groups = driver.group_tests_by_file(
        [
            "tests/test_a.py::test_1",
            "tests/test_a.py::TestX::test_2",
            "tests/test_b.py::test_3",
        ]
    )
    assert groups == {
        "tests/test_a.py": [
            "tests/test_a.py::test_1",
            "tests/test_a.py::TestX::test_2",
        ],
        "tests/test_b.py": ["tests/test_b.py::test_3"],
    }


def test_head_tail_slice_keeps_both_ends() -> None:
    text = "HEAD" + "x" * 100 + "TAIL"
    sliced = driver.head_tail_slice(text, head_bytes=8, tail_bytes=8)
    assert sliced.startswith("HEADxxxx")
    assert sliced.endswith("xxxxTAIL")
    assert "truncated" in sliced
