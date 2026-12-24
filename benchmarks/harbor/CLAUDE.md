# Harbor two-round self-containment workflow

This directory adds a **two-round workflow** on top of the single-shot
`harbor-infer` runner. It is designed for SWE-style Harbor datasets such as
LegoFlow-SWE, where the hidden verifier is the gold commit's test suite and the
instruction may not fully state the API or behavior those tests require.

```
Round 1  AUDIT (privileged)                     Round 2  SOLVE (fresh image)
harbor-infer-audit                              harbor-infer
  task image + /audit/task                       fixed task image (same image)
  ├─ instruction.md  (solver will see)           ├─ refined instruction.md
  ├─ solution/       (reference)                 ├─ agent works (no tests/solution)
  └─ tests/          (verifier)                  ├─ tests/ uploaded only after agent
        │                                        └─ verifier runs
        ├─→ /audit/audit.json
        └─→ fixed_tasks/<relative-path>/  ──────────┘
               (solution/ excluded)
```

Round 1 asks an auditor agent to decide whether an independent solver could
solve the task from the instruction, repository, and image tooling alone. The
auditor may inspect the reference solution and the verifier tests, but the only
agent-authored text that reaches the solver is a list of **test-evidenced
instruction additions**. Round 2 is the normal `harbor-infer` entry point run
against the materialized `fixed_tasks/` directory; it starts a fresh container
from the same task image, so no work done during the audit leaks into the
solve.

## Round 1 — `harbor-infer-audit`

Entry point: `benchmarks/harbor/run_infer_audit.py`, prompt:
`prompts/audit-self-contained.j2`, schema/guards: `benchmarks/harbor/audit.py`.

- **Privileged material.** After the workspace is healthy, the runner uploads the
  complete task directory (including `solution/` and `tests/`) to
  `/audit/task` and makes `/audit` writable. The verifier files are also staged
  at `/tests` with `/logs/verifier` present so the auditor can run `test.sh`
  and collect empirical evidence. The audit prompt includes the instruction,
  `task.toml`, the verifier entrypoint, and file listings.
- **Audit dimensions.** Instruction completeness; API interface clarity;
  verifier correctness/hermiticity (including vacuous zero-test passes and
  external network dependencies); environment/offline self-containedness; and
  overall solvability. Findings carry evidence and a proposed fix.
- **Structured deliverable.** The agent writes `/audit/audit.json`:
  `verdict` (`self_contained` / `needs_fix` / `unsolvable`), `findings`,
  `instruction_additions`, `test_fixes`, and optional `task_overrides`. If the
  file is missing, the runner tries the finish-tool message, then falls back to
  a passthrough task and records the failure.
- **No scored verifier phase.** Round 1's harness never records a verifier
  reward; it only produces audit records and fixed tasks. The auditor may run
  `test.sh` manually for evidence. In particular round 1 does not need the
  task's verifier network policy to match the agent policy.

### Instruction additions (the leak boundary)

The runner never takes a full rewritten instruction from the agent. It keeps
the original instruction verbatim and appends only the `instruction_additions`
entries:

```markdown
<original instruction>

## Additional requirements

The following requirements are part of the task specification:

- <test-evidenced requirement>
```

Each addition must cite an existing file under `tests/` and the test/assertion
that requires it. The evidence path/detail stays in the audit record and is
never rendered into the instruction.

Before writing the fixed task, the deterministic guard in
`benchmarks/harbor/audit.py` checks each addition for:

- patch/diff markers and references to `solution/`, `fix.patch`, `solve.sh`,
  `/audit/`, reference/gold patches, or hidden tests;
- fenced code blocks;
- names of verifier test files;
- whitespace-normalized lines copied from **added** solution patch lines,
  except declaration-shaped lines (public signatures/type declarations), and
  any two consecutive copied solution lines.

Violating additions are dropped (the rest of the report is still applied) and
the rejection is recorded in `test_result.audit.leak_check` and
`audits/<id>.json`. The prompt additionally forbids implementation steps,
private helper names, file refactors, and copying from the solution.

### Fixed task output

Each task produces:

- `audits/<instance-id>.json` — full report, parse source, leak result, applied
  changes, and fallback/validation errors.
- `fixed_tasks/<relative-path>/` — a copy of the task with `solution/` removed,
  the composed instruction, applied `test_fixes`, and applied allowlisted
  `task_overrides`.

Allowed `task_overrides`: `verifier.timeout_sec`, `agent.timeout_sec`,
`environment.allow_internet`, `environment.network_mode`, `agent.network_mode`,
`verifier.network_mode`. The Docker image is not modified; fixes that require
rebuilding the image are reported in findings but cannot be auto-applied.
Network-mode overrides follow Harbor's normal rules: if a shared verifier asks
for a different mode than the agent, round 2 needs
`--allow-shared-verifier-network-mismatch` (or a separate verifier sandbox).

The fixed task preserves the original `relative_path`, so instance ids in round
2 match the audit ids.

## Round 2 — ordinary `harbor-infer`

Point the standard runner at the fixed tasks with a **new** output directory:

```bash
# Round 1: privileged audit
uv run harbor-infer-audit .llm_config/model.json \
  --tasks-path examples/LegoFlow-SWE/tasks-anti-hack-images-verified \
  --select selection.txt --n-limit 5 \
  --output-dir eval_outputs/legoflow-audit --agent-timeout 1800

# Round 2: solve from a fresh container and run the verifier
uv run harbor-infer .llm_config/model.json \
  --tasks-path <audit-output>/fixed_tasks \
  --output-dir eval_outputs/legoflow-solve --agent-timeout 3600
```

`<audit-output>` is the structured run directory printed by the audit command
(for example `eval_outputs/legoflow-audit/<dataset>/<model>_sdk_<sha>_maxiter_<n>`).
The fixed tasks use the same `[environment].docker_image` as the originals;
round 2 starts a fresh container, so audit-time repository changes and the
uploaded `/audit/task` do not exist. Harbor uploads `tests/` only after the
solver finishes, exactly as for a normal task.

Pass the same `--docker-image-prefix` (and `--agent-plugin-image`, if
overridden) to round 2 as to round 1: the fixed task keeps the original image
reference, and the runtime mirror selector is not baked into it.

The audit also writes `fixed_tasks/` for `self_contained` tasks (unchanged
instruction) so one selection file works for both rounds. `unsolvable` tasks
likewise get a passthrough task and are recorded as such.

## Failure and resume behaviour

- Missing/invalid audit JSON or an agent failure → passthrough fixed task (no
  fixes) plus `audit.status` = `fallback` / `invalid_report`; round 2 can still
  run and the problem is visible in `audits/` and `output.jsonl`.
- A leak-guard rejection drops only the offending addition(s).
- Audit resume uses the normal Harbor resume validation; the audit run-settings
  hash includes the audit prompt digest and guard configuration.
- Each audit trial history is at
  `trials/<id>/attempt-1/<execution>/history.json`; the report file is also
  downloaded to `trials/.../audit.json` when the agent wrote one.

## Known limits

- The leak guard is heuristic: it catches copied implementation lines and
  obvious references, not every semantic paraphrase. The prompt contract is the
  primary defense; the guard is a deterministic backstop.
- Instruction cleanup (for example, removing an untested or misleading filter
  from a list) is reported as a finding but is not auto-applied: the original
  instruction is preserved verbatim and only test-evidenced requirements are
  appended.
- The audit is an LLM judgment, not an oracle run. The prompt tells the auditor
  to check the base/oracle behavior when feasible, but round 2 verifier results
  remain the source of truth.
- Test fixes are trusted to preserve verifier intent (the prompt forbids
  weakening assertions or making the verifier pass unconditionally). Environment
  or image rebuilds are out of scope for automatic application.
