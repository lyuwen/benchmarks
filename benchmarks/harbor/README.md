# Harbor task support for OpenHands Benchmarks

`benchmarks/harbor` runs [Harbor-format](https://docs.harborframework.com/tasks/overview)
task directories with the customized OpenHands `software-agent-sdk` harness.
The benchmark runner owns the trial lifecycle (workspace, agent, verifier,
artifacts, result records); Harbor supplies the task specification and the
verifier contract. No part of the `harbor` Python package is imported, so this
adapter cannot conflict with the SDK dependency tree.

Five entry points are registered in `pyproject.toml`:

| Command | Module | Purpose |
|---|---|---|
| `harbor-infer` | `benchmarks.harbor.run_infer` | OpenHands agent: run inference + verification for selected tasks. |
| `harbor-infer-audit` | `benchmarks.harbor.run_infer_audit` | Round 1 self-containment audit: privileged inspection of the task/solution/tests, producing fixed tasks for round 2. |
| `harbor-infer-harnesses` | `benchmarks.harbor.run_infer_harnesses` | Blackbox harness (Claude Code / DeepSeek Harness) inside the task container. |
| `harbor-infer-miniswe` | `benchmarks.harbor.run_infer_miniswe` | mini-swe-agent loop over the provisioned Harbor workspace. |
| `harbor-eval` | `benchmarks.harbor.eval_infer` | Summarize persisted results (never re-runs inference). |

The inference entry points share Harbor's workspace provisioning (task env,
cpus/memory, healthcheck, network policy), collect hooks, artifact collection,
verifier execution, trial records, and resume behaviour. They differ in the
agent loop (and `harbor-infer-audit` additionally performs the privileged
self-containment audit described below).

## Two-round self-containment workflow

For SWE-style datasets such as LegoFlow-SWE, `harbor-infer-audit` runs a
privileged **audit** pass before the normal inference pass. The auditor sees
the task's instruction, image, reference `solution/`, and verifier `tests/`,
then reports self-containment problems (instruction completeness, API clarity,
network dependence, verifier bugs) and writes a fixed task directory:

```bash
# Round 1: audit (solution/tests visible; no verifier run)
uv run harbor-infer-audit .llm_config/model.json \
  --tasks-path examples/LegoFlow-SWE/tasks-anti-hack-images-verified \
  --select selection.txt --output-dir eval_outputs/legoflow-audit

# Round 2: solve from a fresh container; verifier runs normally
uv run harbor-infer .llm_config/model.json \
  --tasks-path <audit-output>/fixed_tasks \
  --output-dir eval_outputs/legoflow-solve
```

The audit output contains `audits/<id>.json` (findings, verdict, leak-check
results) and `fixed_tasks/<relative-path>/`. A fixed task excludes `solution/`
and carries the original instruction plus only test-evidenced requirements; the
leak guard rejects copied solution code, patch references, and hidden-test
names. Round 2 is unchanged `harbor-infer`: it starts a fresh container from
the original task image, never exposes tests before the solver finishes, and
then runs the (possibly fixed) verifier. See `benchmarks/harbor/CLAUDE.md` for
the schema, guards, output layout, and failure semantics.

## Pinned reference

The implementation targets **Harbor `v0.9.0`** (commit
`1b1dbc43729edff705071a797bb0f98a90cf62f5`). The public documentation describes
newer contracts (for example per-step network policy or some
`[verifier]` dialect variants) that this release does not execute; the plan
explicitly treats live docs as possible contracts, not the supported version.
Harbor 1.3-style `[environment]`/`[agent]`/`[verifier]` network modes and the
Pier `[[verifier.collect]]` dialect are parsed and executed where noted below. `task.py`
records the pinned version/commit, and resume validation covers it.

Format-version support is declared per task: `schema_version` (or the legacy
`version` key, as used by CalibForge) may be `1.0`–`1.4`. Fields added after
v0.9.0 are parsed only so unsupported execution semantics can be rejected
explicitly instead of silently ignored.

## Supported subset (Phase 1)

* Single-step tasks: `task.toml`, `instruction.md`, `environment/`, `tests/`.
* `[environment].docker_image` (prebuilt) **or** a single-container
  `environment/Dockerfile` build (build context = `environment/`).
* Linux containers only; **shared** verifier (in the agent's container) or
  **separate** verifier sandbox (a fresh container driven via `docker exec`,
  with `/logs/verifier` + `/logs/artifacts` bind-mounted from the host);
* top-level `artifacts` collection, `[[verifier.collect]]` hooks (Pier /
  post-v0.9.0 dialect), and host→verifier artifact handoff;
* network policy: `public` and `no-network` for both phases. The agent
  container uses the SDK Docker-workspace egress boundary (nftables sidecar
  owning the container's network namespace) for `no-network`; separate
  verifier sandboxes use Docker `--network none` directly.
* Effective working directory = `[environment].workdir`, else the image
  `WORKDIR`, else `/` (Harbor's `exec -w` semantics).
* `[environment].env` (with `${VAR}` / `${VAR:-default}` resolution),
  `[environment].healthcheck`, `[environment].cpus`, `memory_mb`,
  `[agent].timeout_sec`, `[verifier].timeout_sec`, `[verifier].env`,
  `[verifier].user`.
* `instruction.md` is used **verbatim** (Harbor's canary-line stripping is not
  applied; the plan requires verbatim instructions).

Rejected before any worker starts (clear error, never silently relaxed):

| Feature | Reason |
|---|---|
| `[[steps]]` | Multi-step rollout/rollup is Phase 2. |
| `environment/docker-compose.yaml` | Compose/multi-container environments are unsupported. |
| Windows (`environment.os`) | Linux `bash -c` execution is assumed. |
| GPU/TPU requests | Local Docker adapter is CPU-only. |
| `mcp_servers`, `skills_dir`, custom `mounts_json` | Not implemented by this harness. |
| `[agent].user` other than root | The injected agent server cannot switch users for tool execution. |
| `allowlist` network mode / `allowed_hosts` | Network allowlists are not implemented. |
| schema version outside `1.0`–`1.4` | Not a declared supported schema. |

Unsupported combinations are rejected at load time or CLI preflight, before the
process pool starts.

## Usage

```bash
# CalibForge (schema 1.0, prebuilt images, nested subsets)
uv run harbor-infer .llm_config/model.json \
  --tasks-path thirdparty/CalibForge/multi_solver \
  --docker-image-prefix "$REGISTRY" \
  --agent-plugin-image "$AGENT_PLUGIN_IMAGE" \
  --num-workers 4 --n-limit 10 \
  --max-attempts 1 --max-retries 0 \
  --note calibforge-smoke

# One task directory (outside any Git repo is fine)
uv run harbor-infer .llm_config/model.json \
  --tasks-path /data/harbor/my-task --agent-plugin-image "$AGENT_PLUGIN_IMAGE"

# Explicit inference-only (no verifier): results are marked unscored
uv run harbor-infer .llm_config/model.json --tasks-path /data/harbor/tasks \
  --agent-plugin-image "$AGENT_PLUGIN_IMAGE" --skip-verifier

# Summarize a completed run
uv run harbor-eval eval_outputs/<dataset>/<model-config>
```

Key options:

| Option | Meaning |
|---|---|
| `--tasks-path` | Individual task directory or dataset root. Discovery is recursive so nested subsets work (a deliberate superset of Harbor v0.9.0, which only reads one level). |
| `--docker-image-prefix` | Rewrites the task image reference to a registry/namespace (see below), e.g. a local mirror. Never hard-coded. |
| `--agent-plugin-image` | Image providing the `/agent-server` volume injected into task images (also `AGENT_PLUGIN_IMAGE`). |
| `--select` | Text file of instance ids (one per line, `#` comments) or dataset-relative paths. Applied **after** path sorting and **before** `--n-limit`. |
| `--n-limit` | Number of tasks to keep after selection (`0` = all). |
| `--max-attempts` | Must be `1` in Phase 1; verifier-driven retries are not implemented. |
| `--max-retries` | Whole-rollout infrastructure retries; defaults to `0` (matching Harbor v0.9.0's `RetryConfig`). |
| `--skip-verifier` | Inference only; trials are recorded as `unscored`. |
| `--primary-reward-key` | Reward key used as the primary score (default `reward`). Set it explicitly for datasets with a different primary metric. |
| `--agent-timeout`, `--verifier-timeout` | Job-level overrides of the task budgets (also useful for smoke tests). |
| `--workspace-memory-limit` | Fallback Docker memory limit when a task omits `memory_mb` (default `14g`, `HARBOR_WORKSPACE_MEMORY_LIMIT`). |
| `HARBOR_WORKSPACE_STARTUP_TIMEOUT` | Seconds to wait for the injected agent server health endpoint (default `180`). |
| `HARBOR_MAX_CONTAINER_CPUS` | Clamp Docker `--cpus` when a task's `[environment].cpus` exceeds the CPUs available to Docker (e.g. 8 requested on a 4-CPU node); unset/`0` disables. The task config/fingerprint is unchanged and the cap is recorded in `trial.effective_settings.container_cpu_cap`. |

### Image registry prefix

`--docker-image-prefix` is a runtime mirror selector; it **swaps** the registry
portion of each `[environment].docker_image` instead of blindly prepending, so
already-qualified references are redirected too:

| Task `docker_image` | `--docker-image-prefix` | Resolved image |
|---|---|---|
| `aweaiteam/calibforge:tag` | `mirror.example.org` | `mirror.example.org/aweaiteam/calibforge:tag` |
| `public.ecr.aws/d3j8x8q7/swe-bench-202605:tag` | `mirror.example.org` | `mirror.example.org/d3j8x8q7/swe-bench-202605:tag` |
| `public.ecr.aws/d3j8x8q7/swe-bench-202605:tag` | `mirror.example.org/team` | `mirror.example.org/team/swe-bench-202605:tag` |
| `docker.io/xiaomimimo/mimo@sha256:…` | `mirror.example.org` | `mirror.example.org/xiaomimimo/mimo@sha256:…` |

Repository names are lowercased; tags and digests are preserved verbatim. The
same rewrite is applied to `[verifier.environment].docker_image`, and when a
verifier image is built from `tests/Dockerfile` its `FROM <task image>` line is
rewritten to the mirrored task image so the build does not fall back to the
original registry. Images built from `environment/Dockerfile` are local
(`harbor-task/...`) and unaffected.

The one supported workspace backend is local Docker (`--workspace docker`);
`flex`, `remote`, and the SDK's 14 GB hardcoded memory path are not used.

## Execution semantics

1. **Image resolution.** A prebuilt `[environment].docker_image` wins over
   `environment/Dockerfile` (Harbor parity). Otherwise the Dockerfile is built
   with `environment/` as context and a tag derived from the task id and
   content fingerprint. The resolved image digest/id is recorded per trial.
2. **Workspace.** The task image is started with the `openhands-agent-plugin`
   volume injected and the agent server as entrypoint (the
   `FlexWorkspace` pattern), while preserving Harbor's container settings:
   task env vars, cpus/memory limits, and the image's `WORKDIR`. The
   agent-server's conversation store is redirected to `/tmp/harbor/...` so it
   does not pollute the task filesystem. For prebuilt-image tasks whose
   `environment/` directory has no build spec but does contain runtime files,
   the directory is copied into the effective working directory after startup
   (Harbor parity).
3. **Healthcheck.** `[environment].healthcheck` runs once after startup and
   before the agent, with Harbor's retry/interval/start-period semantics.
3.5 **Network policy (agent phase).** Each task's `[agent].network_mode`
   (falling back to `[environment].network_mode` / legacy `allow_internet`)
   resolves to an SDK `WorkspaceNetworkPolicy` on the Docker workspace:
   `public` keeps normal networking, `no-network` starts the SDK's nftables
   egress sidecar and attaches the workspace container to its network
   namespace (all egress blocked, while the agent-server port stays published
   through the sidecar). A host `OH_NETWORK_MODE` must agree with the task when
   set; an invalid/conflicting configuration fails the run before workers
   start. Because the in-container agent server performs the model calls, a
   `no-network` task whose configured LLM base URL is outside the internal
   baseline keeps mode `no-network` and records the exact provider IP/port as an
   `infrastructure_endpoints` exception (the effective mode is not widened to
   `static-allowlist`). The provider hostname is pinned in `/etc/hosts` even
   when every address is inside `10.0.0.0/8`, because the sidecar blocks Docker's
   embedded DNS — routing coverage and name resolution are separate. The
   resolved mode and rendered policy digest are persisted in `metadata.json`
   (run level) and in each trial's `effective_settings`. A
   **shared** verifier inherits the agent container's policy; a task that
   explicitly requires a different verifier policy must use
   `environment_mode = "separate"` (the verifier sandbox honors
   `[verifier].network_mode`, DeepSWE uses `--network none`). The sidecar needs
   the `openhands-egress-static` image and a writable state root
   (`OH_EGRESS_STATE_ROOT`, default `/var/tmp/openhands-egress`;
   `OH_EGRESS_IMAGE` overrides the image).

   **Shared-verifier phase networking.** Harbor can request a different network
   policy for the verifier phase than for the agent. A shared verifier runs in
   the *same* container, so the adapter cannot switch its network after the
   agent (the egress sidecar owns the namespace). Such tasks are rejected at
   preflight by default. Passing
   `--allow-shared-verifier-network-mismatch` runs the verifier under the
   agent's (stricter) policy instead — appropriate for hermetic verifier
   scripts — and records the requested/effective verifier network modes and a
   `verifier_network_deviation` flag in `metadata.json` and each trial's
   `effective_settings`. A **separate** verifier sandbox always honors the
   requested verifier policy exactly, so prefer it when the verifier needs the
   broader network.
4. **Agent.** The SDK conversation runs the verbatim instruction with the
   default tools and configured condenser. `[agent].timeout_sec` is enforced as
   a **total** budget across fake-user continuations; on expiry the conversation
   is paused and verification still runs (Harbor parity: a timed-out agent can
   still score).
5. **Artifacts.** Collected after the agent and before the verifier, into
   `trials/<id>/attempt-<n>/<execution-id>/artifacts/`. The `/logs/artifacts`
   convention source is always included; directory exclusions use
   `tar --exclude`; failures are recorded, never raised. `solution/` is never
   uploaded or exposed.
6. **Verifier (shared).** `/logs/verifier` is cleared (stale agent-written
   rewards are removed), `tests/` is copied to `/tests` after the agent,
   `chmod +x` runs as root, and the entrypoint is invoked exactly as
   `(/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1` via `bash -c` in
   the effective working directory, with the resolved `[verifier].env` and
   `[verifier].user` and the `[verifier].timeout_sec` budget.
7. **Verifier (separate).** For `[verifier].environment_mode = "separate"` the
   agent container is stopped after the conversation archive and artifact
   collection, then a fresh verifier container runs: its image comes from
   `[verifier.environment].docker_image`, a build of `tests/Dockerfile` (tests
   baked in, `FROM` rewritten to the mirrored task image), or a copy of the task
   image (tests uploaded). The container honors `[verifier.environment]`
   cpus/memory and its network mode (DeepSWE uses `--network none`), binds
   `/logs/verifier` and `/logs/artifacts` from the trial directory, receives
   non-convention artifacts at their original paths, and executes the same
   verifier command as shared mode. Collect hooks (`[[verifier.collect]]`) run
   in the agent container *before* artifact collection; a failed hook is
   surfaced as a verifier error (raw reward preserved).
7. **Rewards.** `/logs/verifier/reward.json` takes precedence over
   `/logs/verifier/reward.txt` (Harbor parity). Rewards may be named and
   fractional; zero is a valid score. The verifier exit code does **not** gate
   scoring. `reward.json` must be an object of numeric values; numeric strings
   and booleans are coerced as Harbor's pydantic model does, while non-finite
   values (NaN/Infinity) are rejected (plan requirement) and an empty reward
   object is a verifier error, not a zero score.
8. **Cleanup.** Partial workspace startup is cleaned up inside the workspace
   adapter (the base worker has no handle when `prepare_workspace` raises), and
   timed-out verifier processes are killed before teardown.

## Output layout

```
<eval_output_dir>/
├── metadata.json                 # EvalMetadata incl. Harbor provenance + hashes
├── harbor_tasks.json             # selected tasks, relative paths, fingerprints
├── output.critic_attempt_1.jsonl # per-attempt records (canonical resume source)
├── output.jsonl                  # aggregated successful records
├── output_errors.jsonl           # callback copy of top-level errors
├── summary.json                  # written by harbor-eval
├── logs/                         # per-instance framework/agent logs
└── trials/<safe-id>/attempt-<n>/<execution-id>/
    ├── trial.json                # instance, attempt, execution id, fingerprint
    ├── history.json              # events/model-view trajectory + test_result
    ├── conversations.tar.gz      # agent-server conversation archive
    ├── verifier/                 # reward files, test-stdout, exec logs, meta.json
    └── artifacts/                # collected artifacts + manifest.json
```

`EvalOutput.test_result` (also embedded verbatim in `history.json`) has this
shape:

```json
{
  "verifier": {
    "status": "scored | verifier_error | verifier_timeout | unscored",
    "mode": "shared | separate",
    "image": "mirror/verifier:tag",
    "reward": 1.0,
    "rewards": {"reward": 1.0},
    "error": null,
    "exit_code": 0,
    "duration_sec": 12.3,
    "reward_file": "reward.txt",
    "log_dir": "trials/<id>/attempt-1/<exec>/verifier",
    "test_stdout_file": "...",
    "stdout_file": "...",
    "stderr_file": "...",
    "timed_out": false
  },
  "agent": {"status": "completed | timeout | error", "error": null, "duration_sec": 42.0},
  "artifacts": {"entries": [], "manifest": "...", "failed_count": 0},
  "trial": {"instance_id": "...", "attempt": 1, "trial_dir": "...",
            "image": "...", "image_digest": "...", "workdir": "/app",
            "network_mode": "no-network",
            "network_policy_mode": "static-allowlist",
            "network_policy_digest": "...",
            "effective_settings": {}},
  "task": {"task_id": "...", "relative_path": "...", "schema_version": "1.0",
           "fingerprint": "...", "verifier_enabled": true,
           "primary_reward_key": "reward"}
}
```

Scoring/status contract:

* `scored` — a valid reward was produced (a valid `0` is scored).
* `verifier_error` — missing/malformed/non-finite reward, or verifier execution
  failure. Not a zero score; counted as an infrastructure/verifier error.
* `verifier_timeout` — the verifier exceeded its budget; any reward file already
  written is preserved as a raw diagnostic score.
* `unscored` — explicit inference-only run (`--skip-verifier`).

A completed rollout with a grading error keeps `EvalOutput.error = null` and
stores the grading error under `test_result.verifier.error`, so the submission
and trajectory remain in the main results. Top-level `error` is reserved for
failures to produce a usable rollout.

Resume reads completed ids from `output.critic_attempt_<n>.jsonl` (including
error rows). Before `metadata.json` is rewritten, resume validates the selected
task set/content hash and the run-settings hash; a mismatch is rejected instead
of blending two different runs. This is why the output directory is a *run*
directory: use a new `--output-dir`/`--note` when the task set or settings
change.

Phase 1 keeps the framework's **completion-based** resume policy: an instance
with a row in the attempt file is considered done for that attempt, even when
the row is a top-level error. `output_errors.jsonl` retains those errors for
reporting, but a plain resume does not retry every infrastructure failure.
Explicit grading replay (Phase 2) will mint a new grading id without
overwriting the original records.

## Alternative agent loops (harnesses / mini-swe-agent)

**Blackbox harnesses** install a pinned external agent CLI (Claude Code or
DeepSeek Harness) inside the Harbor task container and capture its model traffic
through the vendored `rollout-manager` proxy:

```bash
uv run harbor-infer-harnesses .llm_config/model.json \
  --tasks-path thirdparty/deep-swe/tasks --n-limit 1 --num-workers 1 \
  --harness claude-code --agent-timeout 7200
# --harness deepseek-harness is the other supported implementation
```

Constraints: the task needs a git baseline to reset the checkout and extract a
patch. It uses `[metadata].base_commit_hash` when declared; otherwise it
resolves `HEAD` from a readable git repository at the image working directory,
`/app`, or `/testbed`. For gitless task images, pass
`--harness-synthetic-git-baseline` to create a single-commit repository of the
image's current working tree before the harness starts: the commit contains no
upstream history, so fix commits are not exposed to the agent, and the shared
verifier still grades the live container in place. Non-public agent
network modes are supported: the host-side rollout manager is started before
the restricted task container, and its exact IPv4 address/TCP port is added to
the task policy as `infrastructure_endpoints` (the provider's upstream
connection stays on the host and is not allowlisted inside the container).
Standalone `swebench-infer-harnesses` / `swerebenchv2-infer-harnesses` apply the
same `OH_NETWORK_MODE` policy to their plain task containers. The harness
distribution is cached on the host
(`HARNESS_DIST_CACHE_DIR`, default `~/.cache/openhands-benchmarks/harness-dist`)
and `--harness-dist-mode mount` can bind-mount it for large local runs.

**mini-swe-agent** runs its agent loop on the host and drives the provisioned
container through the OpenHands workspace API; the model calls happen in the
benchmark process, so Harbor `no-network` tasks are supported. Install the
optional dependency and run:

```bash
uv sync --extra miniswe
uv run harbor-infer-miniswe .llm_config/model.json \
  --tasks-path thirdparty/deep-swe/tasks --n-limit 1 --num-workers 1
```

mini's submitted patch is recorded in the trial history
(`miniswe` metadata + `git_patch`), and for tasks with a declared base commit
the checkout is reset before the rollout and committed afterwards so Harbor
collect hooks (e.g. DeepSWE's `git diff <base> HEAD`) see the agent's work.

mini resends the full transcript on every model call and has no compaction of
its own, so long rollouts can exceed the provider's prompt-token limit. Two
controls are available:

- **Tool-result pruning is opt-in, like the OpenHands SDK pruner.** When
  enabled, an oversized tool result is replaced on the model request by
  `<head>[..., tool result middle pruned ...]<tail>` using the same
  `OH_TOOL_RESULT_PRUNER_THRESHOLD_CHARS` / `_HEAD_CHARS` / `_TAIL_CHARS`
  budgets. Only the request payload changes — the stored transcript and mini's
  `extra.raw_output` keep the full command output for history and debugging —
  and the system prompt notes that pruned spans are expected. Enable with
  `--mini-tool-result-pruning on` or `HARBOR_MINI_TOOL_RESULT_PRUNING=1`; the
  effective policy is recorded in each trial's
  `miniswe.tool_result_pruning` history field.
- **Internal request-budget fallback** (no CLI flag): if a request still
  exceeds the budget, older message contents are replaced with a placeholder
  while roles/tool-call structure and the latest turns are preserved; the
  exported history keeps the full transcript. Default 800000 tokens or 75% of
  the LLM config's `max_prompt_tokens`; `HARBOR_MINI_CONTEXT_LIMIT_TOKENS`
  overrides it and an explicit `0` disables the fallback.

## `harbor-eval` methodology

`harbor-eval <run-dir>` reports:

* selected task count, recorded count, attempt records, missing records;
* counts by agent status (completed/timeout/error/missing) and verifier status
  (scored/verifier_error/verifier_timeout/unscored/missing);
* infrastructure/verifier error count, computed from attempt records without
  double-counting the `output_errors.jsonl` callback copies;
* the **primary-score mean over scored tasks**, with its explicit denominator
  (tasks that produced both `scored` status and the primary key);
* scored coverage over the selected task count.

Optional policies are printed explicitly rather than implied:

* `--errors-as-zero` — a second mean that counts unscored/errored/missing tasks
  as `0` over the selected denominator (for datasets that require it).
* `--success-threshold FLOAT` — a success rate for primary reward `>= FLOAT`.

A successful critic decision is not a benchmark score: the `pass` critic is
required in Phase 1 and aggregation ranks records by critic success, so Harbor
scores come exclusively from verifier rewards.

## Parity and rollout gates

The initial milestone is the local fixture + CalibForge gate:

* a task outside any Git repo produces an OpenHands trajectory and a verifier
  reward through one `harbor-infer` invocation;
* known-good and no-op outcomes are compared against the pinned Harbor release.

Later dataset gates (not part of the initial delivery):

| Gate | Status |
|---|---|
| DeepSWE | Supported by the loader and runner (all 113 tasks load: separate verifier, baked `tests/Dockerfile`, collect hook, named rewards, artifact handoff, `no-network` agent + verifier). Remaining before claiming parity: the DeepSWE dataset profile (`-1` crash sentinel → verifier error, git-finalize before collect, oracle/no-op parity vs pinned Pier). |
| SWE-bench Pro V2 | Loader: 642/642 tasks (`schema_version` 1.4, prebuilt `ghcr.io/scaleapi/swe-bench_pro-v2` images, shared verifier, `artifacts`/collect hooks empty). The config asks for `agent=no-network` + `verifier=public`; the hermetic verifier scripts run under `--allow-shared-verifier-network-mismatch` (or use a separate verifier sandbox for exact phase networking). Remaining for parity: oracle/no-op gate against the locked re-grader (fresh-sandbox patch replay), and a real-image smoke. Blackbox harnesses can run the `no-network` agent phase using the same shared-verifier opt-in; the rollout-manager host endpoint is the only in-container exception. |
| Converted MiMo Code / Terminal | Loader/workspace support exists (schema 1.4, workdir, healthcheck, verifier user); compare a sample against the reference job before claiming parity. |

Parity comparisons must replay the same known submission (oracle / no-op /
bad patch) so model sampling is not a confound. Dataset revisions and
reference commands are pinned in the comparison notes.

## Training-data export

Each trial already persists a full history at
`trials/<id>/attempt-<n>/<execution-id>/history.json`, using the same schema as
the other benchmarks' `*.history.json` dumps (`messages`, `model`, `tools`,
`temperature`, `top_p`, `trajectories`, `test_result`). To build a training
dataset from the trials that actually solved each task:

```bash
# 1) select passing histories (verifier "scored" + primary reward >= 1.0)
python scripts/extract_harbor_histories.py <run-dir> [...] -o histories.jsonl

# 2) flatten to one row per model-view trajectory segment, with loss masks
python scripts/extract_trajectories_jsonl.py histories.jsonl trajectories.jsonl
```

`extract_harbor_histories.py` selection rules:

* only `test_result.verifier.status == "scored"` trials (verifier errors,
  timeouts, and `--skip-verifier` unscored trials are skipped, with the skip
  reasons reported);
* primary reward `>= --min-reward` (default `1.0`; use `0.0` to keep every
  scored trial including zero-valued ones);
* one history per instance id across all run dirs, keeping the highest reward
  (ties: latest execution path). `--all-attempts` keeps every passing attempt.

Other options: `--reward-key` selects on a named metric from
`test_result.verifier.rewards` (e.g. `f2p`) instead of the primary reward, and
`--dry-run` reports the selection without writing. `harbor-eval
--success-threshold 1.0` reports the same pass-rate definition over the
selected tasks.

Harbor histories do not include SFT loss masks by default. Pass
`--assistant-loss-mask` to fill the conventional mask on the original transcript
(assistant turns = 1, system/user/tool = 0) while preserving any masks a custom
rollout pipeline already wrote; the trajectory flattener then copies those masks
onto each model-view segment.

## Deliberate deviations from Harbor v0.9.0

| Area | This adapter | Harbor v0.9.0 |
|---|---|---|
| Dataset discovery | Recursive (nested subsets supported, per the plan). | One level only. |
| Task validation | Malformed/unsupported tasks fail the run with a clear error. | Discovery silently skips invalid tasks. |
| Instruction | Verbatim `instruction.md`. | Strips canary lines. |
| Non-finite rewards | Rejected as verifier errors. | Accepted by pydantic. |
| Empty `reward.json` object | Verifier error (not scoreable). | Accepted as empty rewards. |
| Verifier timeout | Hard `docker exec` deadline + process kill; budget shared across grading steps. | `asyncio.wait_for` around the whole verify; client cancellation may leave the process running. |
| Image digest | Recorded per trial when available. | Not recorded. |
| Trial layout | Per-execution directories (`trials/<id>/attempt-n/<execution-id>/`). | Per-trial directory, overwritten on retry. |

## Testing

```bash
# Unit tests (no Docker, no LLM)
uv run pytest benchmarks/harbor/tests -q

# Docker integration (starts real containers, still no LLM)
HARBOR_DOCKER_TEST=1 \
HARBOR_TEST_AGENT_PLUGIN_IMAGE=<image with /agent-server> \
uv run pytest benchmarks/harbor/tests/test_integration_docker.py -q
```

The integration test builds a tiny fixture task from `debian:bookworm-slim`
(override with `HARBOR_TEST_BASE_IMAGE`), starts the workspace with the real
agent-server injection, runs the healthcheck, and grades a real `tests/test.sh`.

Style/type checks:

```bash
uv run pre-commit run --files benchmarks/harbor/**/*.py benchmarks/utils/fake_user_response.py
```

## Security notes

* No registry hostname is hard-coded; mirrors are supplied at runtime via
  `--docker-image-prefix` / `--agent-plugin-image`.
* The verifier's `tests/` is only uploaded after inference; `solution/` and the
  host task root are never exposed to the agent.
* `/logs/verifier` is cleared before grading so an agent cannot pre-write a
  reward; the verifier's exit code alone never determines the score.
* Secrets in `[environment].env` / `[verifier].env` are recorded by key name in
  `effective_settings`, not by value.

## Replay grading

A finished rollout can be re-graded without repeating the agent phase:

```bash
# separate-verifier tasks only (DeepSWE); writes
# <run-dir>/regrades/<instance>-<stamp>/regrade.json
uv run --frozen python scripts/regrade_harbor_trial.py <run-dir-or-parent>

# report with replay outcomes overlaid (non-destructive; attempt records keep
# their original status so resume semantics do not change)
uv run --frozen harbor-eval <run-dir> --include-regrades
```

- The replay copies the persisted ``artifacts/`` from the trial (for DeepSWE
  this contains ``model.patch``), rebuilds the separate verifier image, and
  runs it with the same ``--network none`` policy as the original verifier
  phase.
- ``regrades/<instance>-<stamp>/regrade.json`` holds the structured outcome
  (status/reward/rewards/logs); the latest stamp wins when an instance is
  regraded more than once.
- ``harbor-eval`` without ``--include-regrades`` ignores replay outcomes and
  prints a hint when they are present; with the flag it overlays them on the
  representative attempt for reporting only. The original attempt records are
  never modified.
- Shared-verifier trials cannot be replayed this way (their verifier needed the
  agent container); the script rejects them with a clear error.
- Set a writable ``DOCKER_CONFIG`` when the Docker CLI cannot write
  ``~/.docker`` (buildx activity files), e.g.
  ``DOCKER_CONFIG=$PWD/workspace/.docker``.

## Phase 2 progress

Implemented: separate verifier sandboxes (prebuilt verifier image /
`tests/Dockerfile` build / copy of the task image), `[[verifier.collect]]`
hooks, artifact handoff into the verifier sandbox, `no-network` verifier
containers, `no-network` **agent** phases via the SDK egress sidecar (with a
harness-managed model-endpoint allowlist when the LLM base URL is public),
per-task network policy resolution/provenance, replay grading via
`scripts/regrade_harbor_trial.py` + `harbor-eval --include-regrades`, and the
`schema_version` 1.3 network-policy fields.

Not implemented yet: `allowlist` network policy, multi-step tasks, compose
environments, non-root agent users, Harbor-aware
critic/retry policies (verifier-driven retries, best-of-k, pass@k), and the
DeepSWE dataset profile (`-1` crash sentinel, git-finalize before collect,
pinned-Pier parity gate).

## Validation status (development checkout)

The following checks were run for this implementation:

* **Unit tests** — `uv run pytest benchmarks/harbor/tests -q`: loader/validation
  (including separate-verifier/collect/network-policy acceptance), reward
  adapter, shared-verifier execution (fake workspace), separate-verifier
  orchestration (fake sandbox: image selection, binds, tests upload vs baked,
  artifact handoff, timeout/error classification), collect hooks, artifact
  collection, lifecycle/manifest/resume, trial layout, workspace/registry
  helpers, and `harbor-eval` aggregation. Docker integration tests are skipped
  by default.
* **Docker integration** — `HARBOR_DOCKER_TEST=1 ... pytest
  benchmarks/harbor/tests/test_integration_docker.py`: a Dockerfile-built
  fixture (healthcheck → agent-server command → real `tests/test.sh`, reward
  0.5) and a prebuilt-image fixture (reward 1.0), including container cleanup.
* **End-to-end `harbor-infer`** — one local fixture task with a live model:
  OpenHands trajectory and model-view trajectory exported, verifier reward
  `1.0`, conversation archive captured. The same fixture copied **outside any
  Git repository** scored `1.0`, confirming the runner needs no Git repo.
* **Replay grading** — re-running only the verifier on a finished DeepSWE
  trial (separate sandbox, persisted `model.patch`, `--network none`) scored
  `reward = 1.0` (`f2p 20/20`, `p2p 3/3`) without repeating the agent rollout;
  `harbor-eval --include-regrades` overlays the replay outcome while the
  original attempt record stays `unscored`.
* **`no-network` agent phase** — a `no-network` fixture over the SDK egress
  sidecar: agent-server commands worked through the sidecar, egress was
  blocked (`/dev/tcp` to the internet failed), and cleanup left no egress
  network behind; a full `harbor-infer` run over that policy with a live model
  scored `1.0` — the model endpoint was added as a harness-managed
  `static-allowlist` entry, and `network_mode`/policy mode/digest were
  persisted per trial.
* **CalibForge no-op smoke** — a real `multi_solver` task image resolved its
  image `WORKDIR` to `/app`, artifact collection succeeded, and the task's own
  `tests/test.sh` produced `reward.txt = 0` for the unmodified environment
  (`status = scored`, reward `0.0`) inside its 600 s budget.
