# OpenHands Benchmarks

This repository contains benchmark evaluation infrastructure for [OpenHands](https://github.com/OpenHands/OpenHands/) agents. It provides standardized evaluation pipelines for testing agent capabilities across various real-world tasks.

⚠️ **Migration in Progress**: We are currently migrating the [benchmarks from OpenHands V0](https://github.com/OpenHands/OpenHands/tree/main/evaluation) to work with the [OpenHands Software Agent SDK](https://github.com/OpenHands/software-agent-sdk) infrastructure in V1.

## Available Benchmarks

| Benchmark | Description | Status |
|-----------|-------------|--------|
| [SWE-Bench](benchmarks/swebench/) | Software engineering tasks from GitHub issues | ✅ Active |
| [GAIA](benchmarks/gaia/) | General AI assistant tasks requiring multi-step reasoning | ✅ Active |
| [Commit0](benchmarks/commit0/) | Python function implementation tasks with unit tests | ✅ Active |
| [DeNovoSWE](benchmarks/denovoswe/) | Whole-repository generation from a specification document | ✅ Active |
| [OpenAgentSafety](benchmarks/openagentsafety/) | AI agent safety evaluation in workplace scenarios with NPC interactions | ✅ Active |
| [Harbor](benchmarks/harbor/) | Harbor-format task directories (`harbor-infer` / `harbor-eval`) | ✅ Phase 1 |

See the individual benchmark directories for detailed usage instructions.

## Quick Start

### Prerequisites

Before running any benchmarks, you need to set up the environment and ensure the local Agent SDK submodule is initialized.

```bash
make build
```

<details>
<summary>📦 Submodule & Environment Setup (click to expand)</summary>

### 🧩 1. Initialize the Agent SDK submodule

The Benchmarks project uses a **local git submodule** for the [OpenHands Agent SDK](https://github.com/OpenHands/software-agent-sdk).
This ensures your code runs against a specific, reproducible commit.

Run once after cloning (already done in `make build` for you):

```bash
git submodule update --init --recursive
```

This command will:
- clone the SDK into `vendor/software-agent-sdk/`
- check out the exact commit pinned by this repo
- make it available for local development (`uv sync` will install from the local folder)

If you ever clone this repository again, remember to re-initialize the submodule with the same command.

---

### 🏗️ 2. Build the environment

Once the submodule is set up, install dependencies via [uv](https://docs.astral.sh/uv):

```bash
make build
```

This runs:

```bash
uv sync
```

and ensures the `openhands-*` packages (SDK, tools, workspace, agent-server) are installed **from the local workspace** declared in `pyproject.toml`.

---

### 🔄 3. Update the submodule (when SDK changes)

If you want to update to a newer version of the SDK:

```bash
cd vendor/software-agent-sdk
git fetch
git checkout <new_commit_or_branch>
cd ../..
git add vendor/software-agent-sdk
git commit -m "Update software-agent-sdk submodule to <new_commit_sha>"
```

Then re-run:

```bash
make build
```

to rebuild your environment with the new SDK code.

</details>

### Configure Your LLM

All benchmarks require an LLM configuration file. Define your LLM config as a JSON following the model fields in the [LLM class](https://github.com/OpenHands/software-agent-sdk/blob/main/openhands/sdk/llm/llm.py#L93).

**Example** (`.llm_config/example.json`):

```json
{
  "model": "litellm_proxy/anthropic/claude-sonnet-4-20250514",
  "base_url": "https://llm-proxy.eval.all-hands.dev",
  "api_key": "YOUR_API_KEY_HERE"
}
```

Validate your configuration:

```bash
uv run validate-cfg .llm_config/YOUR_CONFIG_PATH.json
```

## Running Benchmarks

After setting up the environment and configuring your LLM, see the individual benchmark directories for specific usage instructions:

- **[SWE-Bench](benchmarks/swebench/)**: Software engineering tasks from GitHub issues
- **[GAIA](benchmarks/gaia/)**: General AI assistant tasks requiring multi-step reasoning  
- **[OpenAgentSafety](benchmarks/openagentsafety/)**: AI agent safety evaluation in workplace scenarios with NPC interactions
- **[DeNovoSWE](benchmarks/denovoswe/)**: Whole-repository generation from a specification document (`uv run denovoswe-infer .llm_config/model.json --judge denovoswe`)
- **[Harbor](benchmarks/harbor/)**: Harbor-format tasks run with the customized agent harness (`uv run harbor-infer .llm_config/model.json --tasks-path <tasks>`)

### Blackbox harness runs (Claude Code, Codex, Pi + trajectory capture)

In addition to the OpenHands agent runs, SWE-bench and SWE-rebench-V2 have
`run_infer_harnesses.py` entry points that run an external agent CLI (Claude
Code, Codex CLI, Pi or DeepSeek Harness, selected with `--harness`) **inside the
task container** and capture its model traffic through the
[rollout-manager](https://github.com/lyuwen/rollout-manager) proxy. Each
instance produces a trajectory export (main conversation, compactions,
sub-agents) next to the evaluation outputs, and the collected patch is judged
exactly like a normal run.

```bash
uv run swebench-infer-harnesses .llm_config/model.json --harness claude-code --judge swebench
uv run swebench-infer-harnesses .llm_config/model.json --harness codex --judge swebench
uv run swebench-infer-harnesses .llm_config/model.json --harness pi --judge swebench
uv run swebench-infer-harnesses .llm_config/model.json --harness deepseek-harness --judge swebench
uv run swerebenchv2-infer-harnesses .llm_config/model.json --harness claude-code --judge swerebenchv2
```

See [docs/harnesses.md](docs/harnesses.md) for the full harness/protocol,
distribution and configuration reference.

All harness entry points accept `--harness-workflow-in-memory` (optionally with
`--harness-workflow-style {default,subagents}`) to move the task workflow into
the harness memory file and send the lean user prompt; see
[harness memory and workflow-in-memory](docs/harnesses.md#harness-memory-files-and-workflow-in-memory).

Pre-download the pinned harness distribution ahead of a run with
`uv run harness-prepare` (or seed it offline from an existing binary with
`--binary`; set `HARNESS_DIST_CACHE_DIR` to share the cache across nodes over
NFS). Compaction is configured explicitly for these runs
(`--harness-context-window`, `--harness-compaction-threshold`), and
Sampling parameters from the LLM config (temperature/top_p/reasoning_effort/…)
are forced through the rollout manager, Claude Code's auto-mode classifier
conversation can be captured with `--harness-permission-mode auto`, and
`uv run harness-flatten-histories` flattens the history dumps into two
HuggingFace-loadable JSONL files: agentic trajectories + compactions, and a
separate classifier file (`classifier: yes|no`) for auto-mode classifier calls;
records are normalized (`instance_id`/`messages`/`tools`/`metadata` JSON string).
Large JSONL corpora can be flattened in place with `--workers N` (local
byte-range sharding, no copy) and `--progress`. Task finalization writes the
per-attempt histories under `attempts/` as gzipped one-line JSON documents
(`zcat attempts/*.history.json.gz` is valid JSONL), re-attaches stripped stop
sequences, and emits gzipped streamlined companions with fragmented trajectories
merged and the model's original tool arguments restored, plus a plain-text
`*.history.streamlined-lite.json` (per-trajectory `turns`/aligned arrays dropped)
for streaming downstream processing. See
**[docs/harnesses.md](docs/harnesses.md)** for architecture, configuration,
outputs, flattening and troubleshooting.

### mini-swe-agent harness

SWE-bench, Scale-SWE, z021data and SWE-rebench-V2 also have mini-swe-agent
variants that keep the same `Evaluation` orchestration and swap in the
mini-swe-agent bash loop:

```bash
uv sync --extra miniswe
uv run python -m benchmarks.swebench.run_infer_miniswe model.json \
  --dataset princeton-nlp/SWE-bench_Verified --split test \
  --workspace docker --n-limit 1 --judge swebench
```

See **[docs/miniswe.md](docs/miniswe.md)** for CLI mapping, history format,
patch/submission semantics and the verification matrix.

### Routing / rollout keys (on by default)

Every rollout (one instance attempt or retry) is assigned a fresh routing key
that is shared by all of its model requests. The key is sent in two default HTTP
headers — `X-SMG-Routing-Key` (router affinity for SGLang/llm-proxy) and
`X-Session-ID` (gateway/session correlation) — so a gateway pins the whole
rollout to the same backend worker and reuses its prefix cache. This is **on by
default** in every inference mode: OpenHands SDK agent runs, mini-swe-agent runs
and blackbox harness runs.

Configure it with environment variables:

| Variable | Effect |
| --- | --- |
| `OH_ROUTING_KEY_ENABLED` | Default on. Set to `0`, `false`, `no` or `off` to disable injection/refresh. |
| `OH_ROUTING_KEY_PREFIX` | Prefix of generated keys (default `rollout-`). Set it to an empty string to omit the prefix. |
| `OH_ROUTING_KEY_HEADERS` | Comma-separated extra header names that also receive the key, in addition to the two defaults. |

```bash
# Disable routing keys for a run
OH_ROUTING_KEY_ENABLED=0 uv run swebench-infer .llm_config/model.json

# Customize the key prefix (generated keys look like eval-<32 hex chars>)
OH_ROUTING_KEY_PREFIX=eval- uv run swebench-infer-harnesses .llm_config/model.json --harness claude-code

# Add a custom routing header alongside the two defaults
OH_ROUTING_KEY_HEADERS=X-Trace-Id uv run python -m benchmarks.swebench.run_infer_miniswe .llm_config/model.json
```

A key is stable across all requests of one rollout and fresh for each attempt or
retry. When disabled, no routing headers are injected or refreshed.

## Triggering Cloud Evals from This Repo

This repo exposes a manual GitHub Actions workflow that dispatches the `run-eval.yml` workflow in the Software Agent SDK. It is useful when you want to launch evals from the benchmarks repo without switching to the SDK repo.

Requirements:
- The `ALLHANDS_BOT_GITHUB_PAT` secret must be available in this repository with permission to dispatch workflows in `OpenHands/software-agent-sdk`.

Run it with `gh`:

```bash
gh workflow run run-eval.yml --repo OpenHands/benchmarks --ref main \
  -f benchmark=swebench \
  -f sdk_ref=main \
  -f eval_limit=50 \
  -f model_ids=litellm_proxy/anthropic/claude-sonnet-4-20250514 \
  -f reason="benchmarks-trigger" \
  -f eval_branch=main \
  -f benchmarks_branch=main \
  -f instance_ids="" \
  -f num_infer_workers="" \
  -f num_eval_workers=""
```

Inputs (forwarded to the SDK `run-eval.yml` workflow):
- `benchmark`: Benchmark suite to run. Choices: `gaia`, `swebench`, `swtbench`, `commit0`. Default: `swebench`.
- `sdk_ref`: SDK commit, tag, or branch to evaluate. Default: `main`.
- `eval_limit`: Number of instances to run. Choices: `1`, `50`, `200`, `500`. Default: `1`.
- `model_ids`: Comma-separated model IDs (keys of `MODELS` in the SDK `.github/run-eval/resolve_model_config.py`). Empty uses the SDK default.
- `reason`: Free-form reason for the manual trigger (shows up in logs/PR comments). Optional.
- `eval_branch`: Branch of the evaluation repo to use (e.g., feature testing). Default: `main`.
- `benchmarks_branch`: Benchmarks repo branch to evaluate (use your feature branch to test changes). Default: `main`.
- `instance_ids`: Comma-separated instance IDs to run (overrides `eval_limit` for supported benchmarks). Optional.
- `num_infer_workers`: Override inference worker count (blank uses benchmark default). Optional.
- `num_eval_workers`: Override evaluation worker count (blank uses benchmark default). Optional.

## Workspace Types

Benchmarks support two workspace types for running evaluations:

### Docker Workspace (Default)

Uses local Docker containers to run agent evaluations. Images are built locally on-demand.

- **Pros**: No additional setup required, works offline
- **Cons**: Resource-intensive on local machine, slower for large-scale evaluations
- **Use case**: Development, testing, small-scale evaluations

### Remote Workspace

Uses a [remote runtime API](https://openhands.dev/blog/evaluation-of-llms-as-coding-agents-on-swe-bench-at-30x-speed) to provision containers in a cloud environment, enabling massive parallelization.

- **Pros**: Scalable to hundreds of parallel workers, no local resource constraints
- **Cons**: Requires pre-built images and API access
- **Use case**: Large-scale evaluations, benchmarking runs

#### How Remote Runtime Works

1. **Pre-build Agent Images**: Agent-server images must be pre-built for a specific SDK commit (SHA) and pushed to a public container registry (e.g., `ghcr.io/openhands/eval-agent-server`)
   
2. **Runtime API**: The remote workspace connects to a runtime API service (default: `https://runtime.eval.all-hands.dev`) that provisions containers on-demand

3. **Image Resolution**: Before starting evaluation, the system verifies that the required image exists in the registry with the correct tag format: `{IMAGE}:{SDK_SHA}-{CUSTOM_TAG}{SUFFIX}`

4. **Parallel Execution**: Each evaluation instance runs in its own isolated container, allowing for massive parallelization (e.g., 32+ concurrent workers)

#### Prerequisites for Remote Workspace

1. **Pre-built Images**: Images must be built and pushed to a public registry
   - In this repository, add one of the following labels to a PR to trigger image builds:
     - `build-swebench-50`: Build 50 images (quick testing)
     - `build-swebench-200`: Build 200 images (medium testing)
     - `build-swebench`: Build all images (full evaluation)
   - Images are tagged with the SDK SHA from the `vendor/software-agent-sdk` submodule

2. **Runtime API Key**: Set the `RUNTIME_API_KEY` environment variable
   ```bash
   export RUNTIME_API_KEY="your-api-key-here"
   ```

3. **Optional Configuration**:
   - `RUNTIME_API_URL`: Override the default API endpoint (default: `https://runtime.eval.all-hands.dev`)
   - `SDK_SHORT_SHA`: Override the SDK SHA for image selection (default: auto-detected from submodule)

See individual benchmark READMEs for specific usage examples.

## SDK Compatibility and Version Management

⚠️ **Important**: The benchmarks repository depends on the [OpenHands Agent SDK](https://github.com/OpenHands/software-agent-sdk), and **not every version of the benchmarks is compatible with every version of the SDK**. As the SDK evolves and introduces new features, the benchmarks code may adopt these features, creating version dependencies.

### SWE-Bench image layering (docutils/roman)

Some SWE-Bench instances (notably `sphinx-doc`) require `docutils<0.21` and `roman`. The build pipeline now wraps only those images that need the extra layer:
- `benchmarks/swebench/build_images.py` wraps images for repos in a small allowlist (currently `sphinx-doc`).
- Other repos (e.g., scikit-learn) keep the base image unchanged.
- Wrapped images reuse the same tag (no suffix) since they're evaluation-only.

When running or dispatching builds, no extra flags are needed—the selective wrapping is handled for you.

### Evaluating Different SDK Versions

When evaluating a specific SDK version, you need to ensure the benchmarks code is compatible with that SDK version. You have two options:

1. **Use the `benchmarks-commit` parameter in the workflow** (Recommended):
   - When manually triggering the `build-swebench-images` workflow (builds + wraps images in-place), specify both:
     - `sdk-commit`: The SDK version you want to evaluate
     - `benchmarks-commit`: A benchmarks commit that's compatible with that SDK version
   
2. **Manually check out compatible versions locally**:
   ```bash
   # Check out a benchmarks commit that's compatible with your target SDK version
   git checkout <benchmarks-commit>
   
   # Update the SDK submodule to your target version
   cd vendor/software-agent-sdk
   git checkout <sdk-commit>
   cd ../..
   
   # Rebuild the environment
   make build
   ```

### Example: SDK Critic Module

A notable example of version dependency is the SDK critic module. As of SDK commit [`79868ae5`](https://github.com/OpenHands/software-agent-sdk/commit/79868ae5) (November 17, 2025), the OpenHands Agent SDK introduced the `openhands.sdk.critic` module. Current benchmarks code imports `CriticBase` from this module, which means:

- **SDK versions ≥ `79868ae5`**: Compatible with current benchmarks code
- **SDK versions < `79868ae5`**: Require an older benchmarks commit (before the critic import was added)

To check if a specific benchmarks commit requires the critic module:
```bash
git show <commit>:benchmarks/utils/models.py | grep "from openhands.sdk.critic"
```

If this command returns output, that benchmarks commit requires an SDK version with the critic module.

## Links

- **Condenser wiring, tool-result pruning, and history export**: [docs/condenser-wiring.md](docs/condenser-wiring.md)
- **Blackbox harness inference with trajectory capture**: [docs/harnesses.md](docs/harnesses.md)
- **Original OpenHands**: https://github.com/OpenHands/OpenHands/
- **Agent SDK**: https://github.com/OpenHands/software-agent-sdk
- **SWE-Bench**: https://www.swebench.com/
