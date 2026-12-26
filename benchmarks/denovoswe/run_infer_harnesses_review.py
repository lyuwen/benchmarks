"""Derived DeNovoSWE harness workflow: implement -> review -> conditional fix.

This entry point is the same blackbox-harness evaluation as
``run_infer_harnesses.py`` but enables the review pass by default.  After the
initial implementation pass the reviewer runs in the *same* task container; if
it reports flaws, another implementation pass receives the reviewer's findings
and fixes them.  Pass ``--no-review-pass`` to fall back to the single-pass
behaviour.
"""

from __future__ import annotations

from benchmarks.denovoswe.run_infer_harnesses import main as _main


def main() -> None:
    _main(default_review=True)


if __name__ == "__main__":
    main()
