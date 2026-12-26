# DeNovoSWE Benchmark Evaluation

DeNovoSWE is a **whole-repository generation** benchmark: the agent must
re-implement a Python package from scratch, given only a specification
document. Each instance ships a pre-built Docker image
(`aweaiteam/denovoswe:<instance_id>`) that still contains the original source —
the harness must clean it before the agent may look at it.

Reference agent/evaluator: `thirdparty/AweAgent-2/recipes/denovo_swe/run.py`,
`thirdparty/AweAgent-2/aweagent/tasks/denovo_swe/`. This directory implements
the same task on the OpenHands `Evaluation` framework.

## Dataset

Sample: `thirdparty/DeNovoSWE/denovoswe_public-sample100.jsonl`
(full public dataset: `thirdparty/DeNovoSWE/denovoswe_public.jsonl`).

| Field | Meaning |
|---|---|
| `instance_id` | Unique instance name (`user_repo_prN`) |
| `image_url` / `image` | Per-instance pre-built image (`aweaiteam/denovoswe:<id>`) |
| `workdir` | Repo path inside the image (e.g. `/workspace/<repo>`) |
| `parent_commit` | Pre-fix baseline commit checked out before cleaning |
| `document` | Specification document (inlined into the prompt, also written as `README.md`) |
| `test_patch` | Golden unit-test patch applied during evaluation |
| `test_files`, `test_binary_files` | Paths covered by `test_patch`; binary fixtures are packed into `test_binary_archive_b64` because unified diffs cannot carry binaries |
| `passed_ptp` | Pytest node IDs the implementation must make pass (score denominator) |
| `failed_ptp` | Optional known-broken tests, AST-removed before running (absent from the public JSONL; treated as empty) |
| `pypi_name`, `import_names`, `pypi_name_candidates` | Anti-cheat identifiers (used by the prompt constraint) |
| `document`/`difficulty`/`*_coverage` | Informational |

## Workflow

### Pre-agent (in the inference container)

1. `git checkout -f parent_commit`
2. run the vendored [`clean.sh`](clean.sh) — removes source/tests, uninstalls
   the target package from every interpreter, purges pip caches and rebuilds
   `.git` with a fresh baseline commit
3. upload the spec as `README.md` and amend it into the baseline commit (so it
   never appears in the agent patch)
4. capture `pip freeze` for the prompt
5. record the **post-clean** `HEAD` as `base_commit` — this, not
   `parent_commit`, is the patch/diff base because `clean.sh` recreates `.git`

The shared implementation lives in [`prepare.py`](prepare.py) and is used by
both the agent-server path and the blackbox-harness path.

### Inference

- [`run_infer.py`](run_infer.py) — OpenHands agent through an agent server
  (`--workspace flex` by default; `docker`/`remote` also supported)
- [`run_infer-no-think-no-task.py`](run_infer-no-think-no-task.py) — same, with
  only the legacy `str_replace_editor` + `execute_bash` + finish tools
- [`run_infer_harnesses.py`](run_infer_harnesses.py) — blackbox harness
  (Claude Code / DeepSeek Harness) inside the task container, with
  rollout-manager trajectory capture

For harnesses that expose subagent/delegation and goal tools (for example
DeepSeek Harness), add `--harness-workflow-in-memory
--harness-workflow-style subagents`: the installed workflow asks the lead agent
to delegate planning, implementation, and independent review to subagents, and
to create a task goal and keep working across goal continuation rounds until
the implementation is ready to submit.

### Derived review workflow (`denovoswe-infer-harnesses-review`)

[`run_infer_harnesses_review.py`](run_infer_harnesses_review.py) is a derived
entry point that runs three passes in the **same** task container, reusing the
installed harness distribution and per-stage rollout-manager captures:

1. **implement** — the normal from-scratch implementation pass.
2. **review** — an independent reviewer agent inspects the implementation
   against the specification, installs it with `pip install -e .`, runs import
   and behavior checks, and writes a JSON verdict to
   `/tmp/denovoswe-review/verdict.json`. The review pass is read-only with
   respect to the repository: any repository change it leaves behind is reset
   before the next pass.
3. **fix** — only when the verdict reports flaws, another implementation pass
   receives the reviewer's issue list and the normal implementation prompt, and
   fixes those issues in the existing package.

`--review-max-rounds N` repeats review→fix cycles (default `1`, i.e. one review
and at most one fix). The reviewer uses the same `--harness` and LLM as the
implementation passes and does not receive an implementation workflow memory
file. Stage rollout exports are named
`rollout/<instance>.attempt<N>.{implement,review1,fix1,...}.json`; the final
history's `workflow` field records every stage, round verdict, and the final
implementation commit. The judge runs once on the final implementation patch
(the original post-clean baseline to the final implementation commit).
The canonical history files include the trajectories from every completed
stage (tagged with `workflow_stage_label` / `workflow_stage_kind` /
`workflow_stage_round`); root `messages`/`tools` stay on the final implementation
stage, root `evaluation` is the final judge result, and the streamlined-lite
companion carries per-message `loss_mask` values for all stage trajectories.

To flatten those combined histories into one training row per stage trajectory
(preserving each stage's own loss mask and copying the final `evaluation` to
every row as the terminal reward), use the multi-stage extractor:

```bash
# histories.jsonl contains one canonical history object per line, e.g. the
# *.history.streamlined-lite.json files concatenated together
uv run python scripts/extract_review_trajectories_jsonl.py \
    histories.jsonl review-trajectories.jsonl
```

The base `denovoswe-infer-harnesses` entry point accepts `--review-pass` to opt
in; `denovoswe-infer-harnesses-review` enables it by default (`--no-review-pass`
disables it again). Relevant flags: `--review-pass`,
`--review-prompt-path`, `--review-verdict-file`, `--review-max-rounds`,
`--review-max-iterations`, `--review-timeout`.

### Evaluation ([`judge.py`](judge.py))

`--judge denovoswe` runs a **self-contained** judge in a fresh container from
the instance image (no AweAgent install required):

1. checkout `parent_commit`
2. run `clean.sh` + re-inject `README.md`
3. apply the agent patch (6-strategy fallback, same as the reference runtime)
4. remove all test files / agent verification scripts
5. apply `test_patch` (add-only paths pre-cleaned, must fully apply)
6. extract binary fixtures, AST-remove `failed_ptp`
7. uninstall the cached package + `pip install -e .`
8. run `passed_ptp` **per test file** with a `--collect-only` pre-flight

Score = `passed / |passed_ptp|`; `accepted` iff every expected test passed.
The judge returns:

- `True` — resolved;
- `False` — the submission failed evaluation (empty/broken patch, install
  failure, failing tests);
- `None` — unscored infrastructure/instance error (no docker, timeout, clean or
  test-patch harness failure).

The raw `{accepted, score, details}` (including the pass rate) is logged and
copied into the per-instance `*.history.json` as `evaluation_details`.

## Usage

```bash
# OpenHands agent-server inference (flex workspace) with the judge
uv run denovoswe-infer .llm_config/model.json \
    --n-limit 5 --num-workers 2 --max-iterations 500 --judge denovoswe

# Minimal legacy tools
uv run python benchmarks/denovoswe/run_infer-no-think-no-task.py \
    .llm_config/model.json --n-limit 5 --judge denovoswe

# Blackbox harness inside the task container
uv run denovoswe-infer-harnesses .llm_config/model.json \
    --harness claude-code --n-limit 1 --num-workers 1 --judge denovoswe

# Derived implement -> review -> conditional fix workflow (same container)
uv run denovoswe-infer-harnesses-review .llm_config/model.json \
    --harness claude-code --n-limit 1 --num-workers 1 --judge denovoswe

# Point at a registry mirror
uv run denovoswe-infer .llm_config/model.json \
    --docker-image-prefix "$REGISTRY" --judge denovoswe

# Verify an instance's test patch without running an agent: the judge applies
# only the golden test patch to the image's original source and reports the
# pass rate. (The agent still runs under `run_infer*`; this is a sanity check
# for the instance itself.)
uv run python - <<'PY'
from benchmarks.denovoswe.judge import DeNovoSWEJudge
import json
row = json.loads(open("thirdparty/DeNovoSWE/denovoswe_public-sample100.jsonl").readline())
judge = DeNovoSWEJudge(validate_run=True)
print(judge.judge(row["instance_id"], "", row))
print(judge.last_result["details"]["pass_rate"])
PY
```

Relevant flags: `--dataset`, `--split` (ignored for local JSONL), `--n-limit`,
`--select`, `--max-iterations`, `--num-workers`, `--max-attempts`,
`--docker-image-prefix`, `--judge`, `--judge-timeout`, `--judge-rm-image`,
`--judge-validate-run` (instance test-patch smoke check).
`--judge-timeout` defaults to 1800s; use `3600` for the full evaluation
(clean + install + several hundred tests).

## Notes & caveats

- **Anti-cheat is prompt-only.** The prompt forbids fetching the target
  package; the reference implementation additionally injects a bash blocklist
  from `pypi_name`/`import_names` through the AweAgent runtime. That blocklist
  is intentionally not ported here.
- The public JSONL has **no `failed_ptp`** field (the dataset README mentions
  it); the driver treats it as empty.
- `test_patch` can be large (up to ~10 MB in the public sample) and `document`
  is 17–118 KB, which is inlined into the prompt.
- The judge runs the image's own toolchain; it is CPU/IO heavy (a fresh
  container per instance plus `pip install -e .` and several hundred tests).
- Harness runs use `--workspace docker` only (the harness must execute inside
  the task container); the agent-server path defaults to `flex`.

## File layout

```
benchmarks/denovoswe/
    __init__.py
    clean.sh                     # vendored from AweAgent-2 denovo_swe task
    prepare.py                   # pre-agent clean/spec/pip-freeze preparation
    review.py                    # review verdict parsing + feedback prompt helper
    _eval_driver.py              # stdlib-only in-container evaluation driver
    judge.py                     # @register_judge("denovoswe")
    prompts/default.j2           # from-scratch implementation prompt
    prompts/harness-default.j2   # blackbox-harness variant
    prompts/review.j2            # in-container reviewer prompt
    prompts/review-feedback.j2   # reviewer-findings block for the fix pass
    run_infer.py
    run_infer-no-think-no-task.py
    run_infer_harnesses.py
    run_infer_harnesses_review.py # derived implement -> review -> fix entry point
    tests/
```
