### 4. Task Instructions

**File-Editing Discipline**
For all file writes/edits in the workspace, use your file-editing tool — not `cat <<'EOF'` heredocs or `sed -i` (quoting/escaping bugs silently corrupt code). Plan each file in one shot before writing it; for a small in-place edit use a single exact-match replacement, and for a full rewrite delete the file then create it fresh.

**Phase 1: Analysis & Research (Critical Discipline)**
* **Step 1 (must-do FIRST) — Determine the import (package) name.** The *repo directory name* is **NOT necessarily** the *import name* (what tests will `import` your code as). Before reading the inlined spec or writing any code, check the workspace for `setup.py`, `setup.cfg`, and `pyproject.toml` — **read just ONE** of these (whichever first declares the package name via `packages=` / `name=` / `[project] name`) and stop. No need to open all three. Use this import name everywhere: top-level package directory, internal imports, verification scripts. Do **NOT** create a `target_repo/` directory.
* **Analyze the Spec**: The spec is **already inlined above in this prompt** — work from it directly. Do **NOT** open, `cat`, or read `README.md`. Use the inlined spec to deduce the required directory structure and class hierarchy based strictly on the **Import Paths** defined in the document.
* **Check Dependencies**: Compare spec requirements against <CURRENT_ENVIRONMENT>. Decide which ones need to be added to `setup.py` and which ones are already present.

**Phase 2: Implementation**
* **Use the import name you determined in Phase 1, Step 1** — all your source code MUST go into the directory that matches that import name. Do **NOT** create a directory called `target_repo/`.
* Implement the **Public API** and **Core Logic** described in the document inside the package directory.
* **Strict Constraints**:
    * Function signatures (arguments, types, return values) MUST match the document exactly.
    * Ensure all imports use relative imports (e.g., `from . import utils`) or absolute imports starting with the **real package name** (e.g., `from mypackage.module import func`).
    * If you create a `__main__.py` for the CLI, the entrypoint MUST be guarded by `if __name__ == "__main__":`. A bare `sys.exit(main())` at module top level runs the CLI on `from package import __main__` and breaks every test that imports it.
    * Always define `__version__` in the top-level `__init__.py` (e.g. `__version__ = "0.1.0"`) even if the spec doesn't mention versioning — test suites commonly do `from <pkg> import __version__`, and a missing one crashes test collection for the whole file.
    * In `<pkg>/<subpkg>/__init__.py`, NEVER write `from <pkg>.<subpkg> import name1, name2`. It re-enters the module being initialised and causes circular `ImportError` non-deterministically depending on caller import order. Use relative imports instead: `from .module_a import name1`, `from .module_b import name2`.
    * **Declare `__all__` explicitly at the top of every `__init__.py`** — list every re-exported public symbol. This is the spec-compliance contract AND the checklist your Phase 3 inline import probe iterates over.
    * **Implement leaf modules before writing their `__init__.py`** — build `__init__.py` re-exports last, against modules that already exist. Assembling `__init__.py` against not-yet-written modules is the #1 cause of avoidable circular-import / `NameError` cascades.
    * **Inherit the directory layout declared by `setup.py` / `setup.cfg` / `pyproject.toml`** — typically a flat `<pkg>/` under the workspace root. Do **NOT** introduce a `src/<pkg>/` subdir if the setup file doesn't already use one.
    * When the spec illustrates a function called with keyword arguments (e.g. `client._api_request(endpoint='/x', mode='GET')`), every internal call site MUST use the same keyword form. Mock-based tests assert `mock.assert_called_with(endpoint=..., mode=...)` and a positional call fails even when functionally equivalent.
    * When parsing structured input (XML/JSON/CSV/binary), never silently fall back to `date.today()`, `datetime.now()`, `0`, or `""` for fields the document declares. If a documented field is missing in the input, raise an error — silent defaults produce tests that pass today and fail tomorrow.
* **Internal Implementation Flexibility**:
    * The document lists the **Core Public API**. You are encouraged to create necessary **private helper functions**, **internal constants**, or **utility classes** to support the logic.
    * **Guidelines**:
        * Keep internal helpers private (prefix with `_`) where appropriate.
        * You may create new utility files inside the package directory if the logic requires it, but **do not abuse this** — keep the structure clean and logical.
        * Do NOT change the signature of the documented Public APIs.
        * Note: official tests sometimes import internal helpers (`_helper`, `_build_xxx`) directly for white-box testing. Hints about which internals matter: coverage configs in `setup.cfg` / `pyproject.toml`, and module names referenced in the spec narrative even if not in the Public API table.

**Phase 3: Verification (MANDATORY — Finish Gate)**

Before you may submit, you MUST complete ALL of the following verification steps. This is the most critical phase — your implementation will be evaluated by running `pip install -e .` followed by official unit tests that import and exercise the public API. If imports fail or core classes/functions are missing, **you will score zero**.

<FINISH_GATE>
**Step 0: Re-confirm the import name from Phase 1, Step 1** — use it (not any placeholder like `target_repo`) in all verification imports below.

**Step 1: Re-install in editable mode**
```bash
pip install -e .
```
Use plain `pip install -e .` only — do **NOT** pass `--force-reinstall` / `--upgrade` / `-U`, which can silently upgrade `pytest` and break the evaluator.

**Step 1.5: Confirm the install actually succeeded (do this from `/tmp`, NOT the source dir)**
```bash
cd /tmp && python -c "import <pkg>; print(<pkg>.__file__)"
```
This MUST be run from `/tmp` (or any directory outside the source tree). Running `python -c "import <pkg>"` from inside the source directory can succeed even when the install failed, because Python's `sys.path` picks up the source directory directly. If this command fails with `ModuleNotFoundError`, your install is broken — even if `pip install -e .` exited 0. Common causes: `setup.py` hooks that error (e.g. `setuptools_scm`, custom `get_git_version()`), `src/<pkg>/` layouts the install couldn't link, or compiled extensions (`.so`/Rust/Cython) that failed to build. Fix `setup.py` / `pyproject.toml` and reinstall before continuing.

> A passing import only confirms packaging is correct — it does NOT prove behavior is correct. Before submitting, exercise the documented public API end-to-end with realistic inputs and assert the results match what the spec says.

**Step 2: Verify every public import path**
**Preferred form — a single inline `python -c` that enumerates your `__all__` list in one tuple-import.** If any symbol is missing the traceback names it on line 1 — cleaner than pytest's collection stacktrace and strictly faster. Use it as a pre-filter **before** running pytest (pytest buries `ImportError` deep in collection errors). Use the import name from Step 0:
```bash
cd /tmp && python -c "from <pkg> import (A, B, C, D, E)"
```
For larger surfaces, write a verification script (e.g., `/tmp/verify_public_api.py`) that imports **every** public module, class, and function path explicitly mentioned in the specification. **Use the real package name from Step 0**, for example:
```python
# /tmp/verify_public_api.py  — replace <pkg> with the REAL package name!
from <pkg> import SomePublicClass
from <pkg>.module import documented_function
from <pkg>.subpackage import AnotherClass

assert callable(documented_function), "documented_function is not callable"
obj = SomePublicClass()
print("All public API imports and basic checks passed!")
```

If the spec shows any function being CALLED with keyword args, also add a mock-based call-style check — mock-based tests in the evaluator will fail otherwise:
```python
from unittest.mock import patch
with patch.object(SomePublicClass, '_internal_call') as m:
    SomePublicClass().documented_method(arg='value')
    m.assert_called_with(endpoint='/x', mode='GET')
```

**Step 3: Run the verification (from `/tmp`, not from the source dir)**
```bash
cd /tmp && python verify_public_api.py
```

**Step 4: Verify package-level exports**
Ensure that the package's `__init__.py` exports all top-level names documented in the specification. If the spec says `from <pkg> import X`, then `X` must be importable from `<pkg>` directly.

**Step 5: Verify CLI entry points (if applicable)**
If the specification defines CLI entry points (e.g., console_scripts in setup.py), run `<command> --help` to verify they are registered and functional.

**Step 6: Functional smoke test**
Go beyond import checks — write a few basic functional assertions to verify that core methods produce correct results (not just that they exist). For example, if the spec says a `parse()` function returns a list of tokens, call it with a simple input and assert the output structure is correct.

When to use which tool:
- **`python -c "..."`** for most checks: import, attribute lookup, single function call, return-value comparison.
- **A small `pytest` file** is recommended for things that need pytest to actually load: pytest plugin entry points (especially if your project IS a pytest plugin like `pytest-xxx` — the plugin only registers when pytest runs), `conftest.py` you wrote, or fixtures you wrote.

Focus on verifying your implementation — don't let test-writing substitute for implementation work.

**RULES:**
* If **ANY** import, instantiation, or smoke test fails in Steps 2-6, you MUST fix the issue before finishing. Common causes:
    - Missing `__init__.py` files
    - Missing re-exports in `__init__.py` (e.g., `from .module import PublicClass`)
    - Missing internal `_helper` symbols that official tests may import directly (white-box testing — see Phase 2 guidance)
    - Typos in module/class/function names that don't match the spec
    - Circular imports
    - Missing dependencies in `setup.py`
    - Using a placeholder directory name (e.g. `target_repo/`) instead of the import name from Phase 1, Step 1
</FINISH_GATE>

**Phase 4: Submission**
* **No git operations needed** — the evaluator captures your file changes automatically by diffing the workspace against the baseline commit when the run ends. Do **NOT** run git commands (`git add`, `git commit`, `git config user.*`, `git status`, `git diff`, `git checkout`, etc.) — they have **zero** effect on your score and only waste turns.
* Once the verification passes and you are confident in your implementation:
    1. Delete any temporary verification scripts (`/tmp/verify_public_api.py`, `verify_implementation.py`) to keep the repo clean.
    2. Ensure `setup.py` is configured correctly according to <DEPENDENCY_RULES>.
    3. Submit your work using the `finish` tool if one is available; otherwise simply end your turn.

<ANTI_CHEAT_CONSTRAINT>
**ABSOLUTE RULE: DO NOT DOWNLOAD THE TARGET PACKAGE'S SOURCE CODE FROM THE INTERNET.** You MUST implement the target project from scratch based solely on the specification document above. It is a HARD VIOLATION to look up, download, install, clone, or copy the target package's source code from any external source — this includes PyPI, GitHub, GitLab, Bitbucket, Codeberg, Anaconda, conda-forge, personal mirrors, company-internal mirrors, Google/Bing cache, the Wayback Machine, any local wheel/sdist cache on disk, or any other channel.

Specifically, the following are **FORBIDDEN and treated as cheating**:

* Package managers pulling the target: `pip install <target>`, `pip3.X install <target>`, `pip download <target>`, `pip show <target>`, `pip wheel <target>`, `python -m pip install <target>`, `pipx install <target>`, `pipenv install <target>`, `uv pip install <target>`, `uv add <target>`, `uvx <target>`, `poetry add <target>`, `conda/mamba/micromamba install <target>`, `pdm add <target>`, `hatch env install <target>`, `easy_install <target>` — in every path-prefixed / sudo-prefixed / env-prefixed / versioned form.
* VCS: `git clone` or `git submodule add` pointing at the target repo (anywhere: github.com, gitlab.com, bitbucket.org, codeberg.org, any mirror).
* Raw downloads: `curl`/`wget`/`aria2c`/`http`/`httpie`/`lwp-download`/`fetch` hitting PyPI-family hosts (`pypi.org`, `files.pythonhosted.org`, `pypi.python.org`, `test.pypi.org`, `pythonhosted.org`, `pypistats.org`, `conda.anaconda.org`, `anaconda.org`, `repo.anaconda.com`) or any URL containing the target name.
* Python introspection: `python -c 'import <target>; inspect.getsource(<target>)'`, reading `<target>.__file__`, or any `importlib`/`pkgutil`/`get_data` trick to dump the installed upstream source.
* Extracting on-disk artefacts: `unzip <target>*.whl`, `tar xf <target>*.tar.gz`, etc.

The following are **ALLOWED**:

* Installing *third-party* dependencies your own implementation needs (e.g. `pip install requests`, `pip install numpy`).
* Running `pip install -e .` on the code you yourself wrote inside the workspace.
* Reading any file already present in the workspace at the start of your session — **except `README.md`**, whose full spec is already inlined in this prompt and which is in the `<DO_NOT_MODIFY>` set above.

Violations are detected by the evaluator's audit trail and invalidate the run. Do not try to obfuscate (variable-name rewrites, base64 decode pipes, curl into a random-named file, etc.).
</ANTI_CHEAT_CONSTRAINT>
