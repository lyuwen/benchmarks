# Blackbox harness inference (Claude Code, Codex, Pi, DeepSeek Harness)

This page documents `run_infer_harnesses.py`, the inference entry points that run
an **external agent harness as a black box inside the task container** and
capture its model traffic for trajectory synthesis.

Two task-family entry points exist today:

| Task | Entry point | Module |
| --- | --- | --- |
| SWE-bench | `swebench-infer-harnesses` | `benchmarks/swebench/run_infer_harnesses.py` |
| SWE-rebench-V2 | `swerebenchv2-infer-harnesses` | `benchmarks/swerebenchv2/run_infer_harnesses.py` |

Four harnesses are supported, selected with `--harness`:

| Harness | `--harness` | Model protocol | Portable distribution |
| --- | --- | --- | --- |
| Claude Code | `claude-code` (default) | Anthropic Messages (proxy converts to OpenAI Chat-Completions) | single native binary |
| Codex CLI | `codex` | OpenAI Responses (proxy converts to OpenAI Chat-Completions) | single static (musl) native binary |
| Pi | `pi` | OpenAI Chat-Completions directly | single native binary (Bun-compiled release) |
| DeepSeek Harness (`dsh`) | `deepseek-harness` | OpenAI Chat-Completions directly | published Python-SDK runtime wheel, unpacked (native executable + `-rg` sidecar) |

The architecture is deliberately harness-agnostic so other CLIs (Gemini CLI,
Cursor CLI, ...) can be added behind the same runner; see
[Adding another harness](#adding-another-harness).

## Why a rollout manager

Unlike `run_infer.py` (OpenHands agent through an agent server) and
`run_infer_miniswe.py` (mini-swe-agent driving the container from the host), a
blackbox harness is an opaque CLI: we can observe its effects on the container,
but not its messages. To get trajectories anyway, the harness is pointed at a
local **capture proxy**:

```text
task container                          host
┌──────────────────────────────┐    ┌───────────────────────────────────────┐
│  Claude Code / DeepSeek      │    │  rollout-manager (one process/session) │
│  Harness (native binary)     │    │  Anthropic Messages → OpenAI chat, or   │
│    model base URL ───────────┼───▶│  OpenAI Chat-Completions passthrough   │
│    (tool calls, compaction)  │    │  requests/responses captured + tree    │
│  repo at /testbed            │    │  ↓                                     │
└──────────────────────────────┘    │  OpenAI-compatible model backend       │
                                    │  (LLM config base_url)                 │
                                    └───────────────────────────────────────┘
```

The proxy is [`lyuwen/rollout-manager`](https://github.com/lyuwen/rollout-manager),
pinned as a project dependency. Per instance it:

- accepts the harness's native wire protocol — Anthropic Messages (Claude
  Code), OpenAI Responses (Codex), or OpenAI Chat-Completions (Pi, DeepSeek
  Harness) — and forwards OpenAI Chat-Completions to the benchmark backend,
  converting the Anthropic/Responses payloads in both directions;
- records every request/response pair;
- routes requests into a prefix tree and exports the session's **trajectory
  series** (main conversation, context compactions, sub-agents, forks) as one
  JSON document (`schema version 2`);
- labels compaction/auxiliary requests from Claude Code's explicit
  `x-claude-code-*` gateway hint headers (enabled via
  `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`, set by the harness adapter). DeepSeek
  Harness, Pi and Codex do not send those hints, so their requests are recorded
  as ordinary main-conversation turns (auxiliary model calls are disabled where
  the harness allows it instead of being captured as auxiliary traffic).

The harness never sees credentials: the container gets a dummy token, and the
proxy uses the real upstream key from the LLM config.

## Prerequisites

- Docker available locally (the harness runs in a *plain* task container built
  from the official image — no agent server involved).
- An OpenAI-compatible model backend reachable from the host that supports
  **tool calling**. The LLM config is the same JSON used by the other
  benchmarks (`.llm_config/*.json`).
- One-time download/disk for the pinned harness distribution, cached under
  `~/.cache/openhands-benchmarks/harness-dist`: ~380 MiB for Claude Code (a
  ~380 MiB release download), ~290 MiB for Codex CLI (a ~120 MiB release
  tarball), ~125 MiB for Pi (a ~59 MiB release tarball), and ~180 MiB for the
  unpacked DeepSeek Harness runtime (download is a ~95 MiB wheel).

### Preparing the harness distribution in advance

The evaluation entry points build/verify the distribution in the main process
before workers start, so it is downloaded exactly once per host. To fetch it
ahead of time (login node, image build, shared cache) use the dedicated command:

```bash
uv run harness-prepare                                # Claude Code (pinned release)
uv run harness-prepare --harness codex                # Codex CLI (pinned GitHub release)
uv run harness-prepare --harness pi                   # Pi (pinned GitHub release)
uv run harness-prepare --harness deepseek-harness     # DeepSeek Harness (pinned PyPI wheel)
uv run harness-prepare --harness-cache-dir /shared/harness-dist
uv run harness-prepare --check --harness pi           # cached? (no network)
```

Offline / air-gapped hosts can seed either harness from artifacts downloaded
elsewhere:

```bash
# Claude Code: the native binary
uv run harness-prepare --binary /path/to/claude --sha256 <checksum>
# Codex CLI: the extracted native binary
uv run harness-prepare --harness codex --binary /path/to/codex --sha256 <checksum>
# Pi: the extracted native binary
uv run harness-prepare --harness pi --binary /path/to/pi --sha256 <checksum>
# DeepSeek Harness: the published runtime wheel, an extracted runtime dir, or the exe
uv run harness-prepare --harness deepseek-harness --wheel runtime.whl --sha256 <checksum>
uv run harness-prepare --harness deepseek-harness --binary /path/to/runtime/
```

Resulting cache layout:

```text
<cache>/claude-code/<version>/<platform>/{claude, manifest.json}
# e.g. ~/.cache/openhands-benchmarks/harness-dist/claude-code/2.1.331/linux-x64/

<cache>/codex/<version>/<platform>/{codex, manifest.json}
# e.g. ~/.cache/openhands-benchmarks/harness-dist/codex/0.177.4/linux-x64/

<cache>/pi/<version>/<platform>/{pi, manifest.json}
# e.g. ~/.cache/openhands-benchmarks/harness-dist/pi/1.10.0/linux-x64/

<cache>/deepseek-harness/<version>/<platform>/
  deepseek-harness-sdk-runtime-linux-x64        # native executable
  deepseek-harness-sdk-runtime-linux-x64-rg     # ripgrep sidecar
  linux-x64/downloads.json                      # resource metadata
  manifest.json
# e.g. ~/.cache/openhands-benchmarks/harness-dist/deepseek-harness/0.2.2rc2/linux-x64/
```

For **air-gapped hosts**, download on a machine with network access and seed the
cache from the binary (checksum is optional but recommended; `harness-prepare`
prints it, and the release manifest publishes it):

```bash
# with network:
curl -fsSL -o claude \
  https://downloads.claude.ai/claude-code-releases/2.1.331/linux-x64/claude
sha256sum claude

# on the eval host:
uv run harness-prepare --binary /path/to/claude --sha256 <checksum>
```

Seed mode verifies size/checksum (and runs `claude --version` when the binary
matches the host platform) before writing the cache, so a truncated or wrong
platform download fails fast.

Set the cache location once for a whole cluster instead of passing a flag to
every command:

```bash
export HARNESS_DIST_CACHE_DIR=/mnt/shared/harness-dist   # NFS or other shared FS
uv run harness-prepare                                   # fill it once
uv run swebench-infer-harnesses ...                      # all nodes/workers use it
```

### Distributed / shared cache (NFS)

The cache directory can live on NFS (or any shared filesystem) and be shared by
every evaluation node and worker. It is safe against concurrent first-use:

- the cached entry is checked lock-free before any work;
- an advisory `flock` on `<entry>/.distribution.lock` serializes a first-time
  build so a shared cache is downloaded **once**, not once per node (other
  processes re-check the cache after acquiring the lock);
- downloads go to a per-process unique temp file and are published with an
  atomic `os.replace` (same filesystem as the final path), and `manifest.json`
  is written atomically — so a reader never sees a partial binary/manifest;
- the layout is per version *and* platform
  (`<cache>/claude-code/<version>/<platform>/`), so nodes preparing different
  container platforms never collide.

Filesystem caveats:

- `flock` is advisory and not guaranteed on every NFS setup. The code detects
  “lock not supported” and continues lock-free; correctness is preserved by the
  unique temp files + atomic renames, but simultaneous first downloads may be
  duplicated. Warm the cache once (`harness-prepare`) before a large run to
  avoid that.
- The cache directory must be writable by the evaluation users (and `os.replace`
  requires the temp file to be on the same filesystem, which is why temp files
  are created as siblings).
- For **performance**, prefer a shared cache as a *cold store* and a per-node
  local cache for the actual runs: 380 MiB is read per instance in `copy` mode
  (`docker cp`) and per execution in `mount` mode, which is expensive over NFS.
  Seed each node once from the shared copy:

  ```bash
  # on each evaluation node
  uv run harness-prepare \
    --harness-cache-dir ~/.cache/openhands-benchmarks/harness-dist \
    --binary /mnt/shared/harness-dist/claude-code/2.1.331/linux-x64/claude \
    --sha256 4c00839cf46beb2b38ec310105f2d538f7f9321fe46c636299b74bcab94626b1
  ```

  (`--check` confirms the local copy is present.)

## Usage

SWE-bench:

```bash
uv run swebench-infer-harnesses .llm_config/model.json \
  --dataset princeton-nlp/SWE-bench_Verified --split test \
  --harness claude-code \
  --n-limit 10 --num-workers 2 --max-attempts 1 \
  --judge swebench
```

Codex CLI (needs `harness-prepare --harness codex` first, or a seeded cache;
the proxy converts its Responses traffic to Chat-Completions):

```bash
uv run swebench-infer-harnesses .llm_config/model.json \
  --dataset princeton-nlp/SWE-bench_Verified --split test \
  --harness codex \
  --judge swebench
```

Pi (needs `harness-prepare --harness pi` first, or a seeded cache):

```bash
uv run swebench-infer-harnesses .llm_config/model.json \
  --dataset princeton-nlp/SWE-bench_Verified --split test \
  --harness pi \
  --judge swebench
```

DeepSeek Harness (needs `harness-prepare --harness deepseek-harness` first, or a
seeded cache):

```bash
uv run swebench-infer-harnesses .llm_config/model.json \
  --dataset princeton-nlp/SWE-bench_Verified --split test \
  --harness deepseek-harness \
  --judge swebench
```

SWE-rebench-V2:

```bash
uv run swerebenchv2-infer-harnesses .llm_config/model.json \
  --dataset thirdparty/SWE-rebench-V2/SWE-rebench-V2-py.jsonl \
  --harness claude-code \
  --n-limit 10 --num-workers 2 --max-attempts 1 \
  --judge swerebenchv2
```

The full argument surface is shared with the regular inference entry points
(`--dataset`, `--split`, `--n-limit`, `--select`, `--num-workers`,
`--max-attempts`, `--max-retries`, `--conversation-timeout`, `--output-dir`,
`--note`, `--critic`, judge flags, ...), plus the harness flags below.

Only `--workspace docker` is supported: the harness must execute inside the task
container and the proxy runs next to the local Docker daemon.

## Harness configuration

| Flag | Default | Meaning |
| --- | --- | --- |
| `--harness` | `claude-code` | Harness implementation |
| `--harness-version` | per harness | Pinned release (`2.1.331` Claude Code, `0.177.4` Codex CLI, `1.10.0` Pi, `0.2.2rc2` DeepSeek Harness runtime) |
| `--harness-platform` | host auto-detect | Claude Code: `linux-x64`, `linux-arm64`, `linux-x64-musl`, `linux-arm64-musl`; Codex CLI, Pi and DeepSeek Harness: `linux-x64`, `linux-arm64` (glibc; Codex binaries are static musl) |
| `--harness-cache-dir` | `~/.cache/openhands-benchmarks/harness-dist` | Host cache for the portable distribution |
| `--harness-memory-file` | unset | Local file installed as the harness memory file (`CLAUDE.md`/`AGENTS.md`) inside the task container |
| `--harness-memory-render` | `auto` | Render the memory file as a Jinja template with task context (`auto`/`on`/`off`) |
| `--harness-memory-target` | `home` | Where the memory file goes: harness home/config dir, repository root, or both |
| `--harness-workflow-in-memory` | off | Move the task's multi-phase workflow into the harness memory file and use the lean prompt |
| `--harness-workflow-style` | `default` | Workflow memory style: `default` (phases only) or `subagents` (phases + subagent/goal nudge) |
| `--harness-install-dir` | `/opt/harness` | Where the distribution payload is exposed inside the task container |
| `--harness-dist-mode` | `copy` | `copy` (`docker cp` the payload) or `mount` (bind-mount the cache; faster for large local runs) |
| `--harness-context-window` | `200000` | Real context window of the served model, reported to the harness (`0`: harness default) |
| `--harness-compaction-threshold` | `80` | Compact at this percentage of the auto-compact window (`0`: harness default) |
| `--harness-max-output-tokens` | unset | Per-response output-token cap (honored by Claude Code, Pi and DeepSeek Harness; Codex has no such config — rejected there, use `--request-param max_tokens=...`) |
| `--harness-max-turns` | `--max-iterations` | Agentic-turn cap (Claude Code only; Codex, Pi and DeepSeek Harness have no turn cap — rejected there) |
| `--harness-bash-timeout-ms` | `600000` | Default/max harness shell-command timeout (Claude Code only; the other harnesses have no global knob) |
| `--harness-api-timeout-ms` | `1200000` | Per-model-request timeout |
| `--harness-bare` | off | Run Claude Code with `--bare` (no hooks/CLAUDE.md/skills/MCP discovery); Claude Code only |
| `--harness-no-skip-permissions` | off | Do not use bypass-permissions mode (Codex and DeepSeek Harness then default to `workspace-write`; Pi has no permission system) |
| `--harness-permission-mode` | unset | Claude Code: `auto`, `bypassPermissions`, `acceptEdits`, `default`, `plan`. Codex: `danger-full-access`, `workspace-write`, `read-only` (plus the Claude names, mapped onto sandbox modes). DeepSeek Harness: `danger-full-access`, `workspace-write`, `read-only` (plus the Claude names, mapped). Pi has no permission system — rejected |
| `--harness-include-auxiliary` | off | Train auxiliary requests (auto-mode classifier, titles) instead of masking them (`--exclude-request-classes ''`); Codex, Pi and DeepSeek Harness capture no auxiliary class |
| `--harness-auto-mode-model` | main agent model | Optional model ID for Claude Code auto-mode classifier requests (Claude Code only) |
| `--harness-env KEY=VALUE` | none | Extra environment variable (repeatable) |
| `--harness-arg ARG` | none | Extra harness CLI argument (repeatable) |
| `--harness-header 'Name: Value'` | from LLM config | Extra HTTP header sent by the harness (forwarded by the proxy to the upstream) |

### Compaction is configured explicitly

Claude Code assumes a **1M-token** context window for model IDs it does not
recognize (which is the usual case for a served backend behind a proxy), so its
default compaction point would be far beyond the model's real limit. DeepSeek
Harness sizes the declared model through its provider config instead. The
pipeline therefore sets, inside the Claude Code process:

| Variable | Value |
| --- | --- |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | `--harness-context-window` |
| `CLAUDE_CODE_AUTO_COMPACT_WINDOW` | `--harness-context-window` (only when ≥ 100k) |
| `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | `--harness-compaction-threshold` |

With the defaults (200k window, 80%), Claude Code compacts when the conversation
reaches ~160k tokens. Compaction requests are captured as their own trajectory
(kind `compaction`) and labelled in the export, so the trajectory series shows
the pre-compaction conversation, the summary call, and the continuation. For
DeepSeek Harness the same percentage becomes
`compaction-basic.thresholdRatio` in the `--patch` overlay, for Pi
`compaction.reserveTokens`, and for Codex
`model_auto_compact_token_limit` (their summary calls are ordinary
main-conversation turns in the capture).

### Sampling / request parameters

Harness CLIs do not necessarily send the sampling parameters a benchmark wants
(and Claude Code may use its own defaults), so the pipeline forwards the LLM
config's explicit generation settings to the rollout manager. By default these
come from the LLM config:

- top-level `temperature`, `top_p`, `top_k`, `seed`, `reasoning_effort`,
  `max_tokens` / `max_output_tokens` (mapped to `max_tokens`), and
  `presence_penalty` / `frequency_penalty` / `repetition_penalty`;
- the same keys under `litellm_params` as fallbacks;
- provider `extra_body` entries (top-level or under `litellm_params`), e.g.
  `{"thinking": {"type": "enabled"}}`;
- structural fields (`messages`, `stream`, `stream_options`, `tools`) are never
  forwarded as parameters.

The rollout manager overlays them onto **every** upstream Chat-Completions
payload after protocol conversion (overriding values the harness sent), and the
effective per-turn `request` in the trajectory export shows them. `--model`
still wins over a `model` request-param.

Override or extend on the command line:

```bash
# single key/value pairs, JSON-parsed when possible (repeatable)
--request-param temperature=0.2 --request-param reasoning_effort=high
# or a JSON object
--request-params '{"temperature": 0.2, "top_p": 0.95, "thinking": {"type": "enabled"}}'
# ignore the LLM config's sampling values (CLI values still apply)
--no-llm-request-params
```

The proxy side lives in the vendored `vendor/rollout-manager` package (pinned
upstream snapshot + the `--request-params` overlay; see its `VENDORED.md`).

### Harness memory files and workflow-in-memory

`--harness-memory-file PATH` optionally installs a local file as the harness
memory file (`CLAUDE.md` for Claude Code, `AGENTS.md` for Codex, Pi and DeepSeek
Harness). It is rendered as a Jinja template with the task context (instance
data, `repo_path`, `base_commit`, ...) by default; `--harness-memory-target`
chooses the harness home/config dir, the repository root, or both. Project-root
files are restored after the run so they never leak into the candidate patch.

`--harness-workflow-in-memory` is a convenience mode available on every harness
entry point: it puts the task's multi-phase workflow into that memory file and
switches the user instruction to a lean prompt. Each prompt-template task ships
`harness-default-memory.j2` (lean prompt), `workflow.md` (default phases) and
`workflow-subagents.md` (phases plus a development-style block under
`<development-style>` that has the lead agent delegate planning,
implementation, and review to subagents when the harness exposes them, and to
create a harness goal / keep iterating across goal rounds until the code is
ready to submit).
`--harness-workflow-style {default,subagents}` selects the workflow memory
variant and requires `--harness-workflow-in-memory`. Pass
`--harness-memory-file` explicitly to override the bundled workflow file; pass a
custom `--prompt-path` to keep a custom prompt.

```bash
# Put the workflow in CLAUDE.md/AGENTS.md and send the lean prompt
uv run swebench-infer-harnesses .llm_config/model.json \
  --harness claude-code --harness-workflow-in-memory

# Add the autonomous subagent + goal-loop workflow
uv run scaleswe-infer-harnesses .llm_config/model.json \
  --harness deepseek-harness --harness-workflow-in-memory \
  --harness-workflow-style subagents
```

Harbor tasks carry their own `instruction.md` and have no prompt template; on
`harbor-infer-harnesses` the flag installs the bundled generic workflow into the
harness memory file and leaves the task instruction unchanged.

### Permission modes, auto mode and auxiliary traffic

By default the harness runs with bypass permissions (`--dangerously-skip-permissions`
plus `IS_SANDBOX=1`). To run Claude Code's **auto mode** — where a second model,
the classifier, reviews each action — use:

```bash
uv run swebench-infer-harnesses .llm_config/model.json \
  --harness-permission-mode auto --judge swebench
```

How this is wired:

- The classifier uses the **same model as the main agent**: no extra model is
  configured by default, and the rollout manager forces the served backend model
  on every upstream request anyway. `--harness-auto-mode-model <id>` pins a
  different classifier model ID only if you need one.
- `CLAUDE_CODE_AUTO_MODE_SERVER=0` forces client-side classifier requests so
  they go through the capture proxy (server-side review is unavailable behind a
  custom gateway and would not be visible to the capture).
- Classifier calls are Claude Code **`auxiliary`** requests: the rollout manager
  records them as their own trajectories/turns with `request_class: auxiliary`.
  They are masked out of training by default (`--exclude-request-classes
  auxiliary`): they stay in the export (`excluded_turns`,
  `exclude_from_training=true`, `loss_mask=0`). `harness-flatten-histories`
  always routes these `<block>yes|no</block>` classifier samples into the
  separate classifier JSONL (with the verdict in `classifier`), so they never
  pollute the main training file.

How to read the masks in an auto-mode history dump:

- The **main conversation** is split into fragment trajectories by the capture
  tree; each fragment trains only the turns it owns (`loss_mask=1` on those
  assistant messages) while the shared prefix is context (`loss_mask=0`). A
  29-request auto-mode run, for example, had 6 main fragments with 17 trained
  turns in total and the final answer trained in the last fragment.
- The **auxiliary** (security-monitor/classifier) calls are the only trajectories
  whose `loss_mask` is entirely zero — by design, not a missing assistant
  target. Their assistant verdicts (`<block>no`, …) are masked at capture time.

To include non-classifier auxiliary traffic in training, either capture
differently or post-process; classifier samples always go to the classifier
JSONL regardless:

```bash
# capture-side: do not mask any request class (rerun needed)
uv run swebench-infer-harnesses ... --harness-permission-mode auto --harness-include-auxiliary
# equivalent explicit form
uv run swebench-infer-harnesses ... --harness-permission-mode auto --exclude-request-classes ""

# post-hoc: recompute loss masks for excluded non-classifier trajectories
uv run harness-flatten-histories histories.jsonl -o flat.jsonl --train-excluded
```

Verified against Claude Code 2.1.331: with auto mode and a network Bash command
that the classifier reviews, one run produced 12 requests — 2 `main` turns and
10 `auxiliary` classifier calls — and the export contained the 10 auxiliary
turns plus the main trajectory. Actions auto-approved by mode rules (for example
simple file edits in the working directory) may not trigger a classifier call.

**Session titles**: a `claude -p` run started from a shell/script does not
generate a session title, so these entry points see no naming request. If
Claude Code does emit an auxiliary request (titles, summaries, classifiers — in
this or another harness), it is captured exactly like the classifier traffic and
follows the same `--exclude-request-classes` rules. To make auxiliary traffic
trainable end-to-end, run with `--exclude-request-classes ""` (capture nothing
as excluded) and flatten without `--exclude` filtering.

### DeepSeek Harness specifics

Select it with `--harness deepseek-harness` (pinned runtime `0.2.2rc2`). The
adapter runs the packaged runtime headless:

```text
dsh --patch /tmp/harness/dsh-patch.json --profile headless --json \
    --permission-mode <preset> --approval-policy never "<instruction>"
```

The `--patch` overlay configures a benchmark-only OpenAI Chat-Completions
provider (route id `benchmark`) pointing at the capture proxy, makes it the
`agent-default-model`, and disables the session-title model call so it is not
captured as extra training traffic. pi-ai compatibility switches are pinned for
generic OpenAI-compatible gateways (`supportsStore: false`,
`maxTokensField: max_tokens`, no `developer` role, no harness-sent
`reasoning_effort`); the benchmark's sampling parameters still reach the backend
through the proxy overlay.

- **Retries and timeouts:** the provider route sets `retryPolicy` to normal mode
  with `maxRetries: 0`, and both `timeoutMs` and `streamIdleTimeoutMs` follow
  `--harness-api-timeout-ms`. Without this, dsh's default five retries and
  5-minute stream-idle watchdog would abort a call the capture proxy is still
  forwarding (it waits for the full upstream reply before streaming to the
  client) and retry it, overlapping a second in-flight upstream request. The
  benchmark's conversation timeout remains the single outer bound.
- **Permissions:** `--harness-permission-mode` maps onto dsh presets:
  `danger-full-access` / `bypassPermissions` / `auto` → unrestricted (default
  when skip-permissions is on), `workspace-write` / `acceptEdits` / `default` →
  workspace-confined, `plan` / `read-only` → read-only. Headless has no live
  approval responder, so the runner always passes `--approval-policy never`.
- **Compaction:** `--harness-compaction-threshold` is expressed as
  `compaction-basic.thresholdRatio` (percentage of the context window);
  `--harness-context-window` and `--harness-max-output-tokens` size the declared
  model. dsh compaction summary calls are ordinary main-conversation turns in
  the capture (no gateway hint headers, so no separate `compaction` trajectory).
- **Limitations:** `--harness-max-turns` is unsupported (dsh has no turn cap);
  use `--conversation-timeout`. `--harness-bare` and
  `--harness-auto-mode-model` are Claude Code-specific and rejected. Request
  classes are not labelled, so `--exclude-request-classes` /
  `--harness-include-auxiliary` do not change dsh captures.
- **Output:** `--json` streams NDJSON events to the harness log
  (`.harness.jsonl`); the terminal `final` event is parsed into
  `history.run.result` (`type`, `sessionId`, `reason`, `text`). Session state
  lives under `/tmp/harness/dsh-home` inside the container and is discarded with
  it.
- **Distribution:** `harness-prepare --harness deepseek-harness` downloads the
  pinned PyPI wheel and unpacks it; the whole payload (executable, `-rg` sidecar,
  `downloads.json`) is copied or bind-mounted into the container. dsh publishes
  glibc/manylinux wheels only (`linux-x64`, `linux-arm64`) — musl images need a
  separately built payload seeded with `--wheel`.

### Codex CLI specifics

Select it with `--harness codex` (pinned CLI `0.177.4`). The adapter runs the
static release binary headless:

```text
codex exec --json --skip-git-repo-check --ephemeral --sandbox <mode> -m <model> "<instruction>"
```

Codex speaks the **OpenAI Responses API**: the adapter writes a benchmark-only
provider into `$CODEX_HOME/config.toml` whose `base_url` is the capture proxy
(`<proxy>/v1`, `wire_api = "responses"`), with the container holding only a dummy
key (`env_key`). The proxy implements `/v1/responses` and converts the traffic
to OpenAI Chat-Completions for the benchmark backend in both directions. The
vendored proxy normalizes Codex's `developer` messages to the Chat-Completions
`system` role, which most open-model chat templates require, and replays the
prior `reasoning` items Codex sends in the Responses `input` as
`reasoning_content` on the corresponding assistant messages — the model backend
therefore sees the previous turns' reasoning, as DeepSeek-style thinking models
with tool calls expect.

- **Permissions:** `--harness-permission-mode` maps onto Codex sandbox modes:
  `danger-full-access` / `bypassPermissions` / `auto` → unrestricted (default
  when skip-permissions is on), `workspace-write` / `acceptEdits` / `default` →
  workspace-confined, `plan` / `read-only` → read-only. Approvals are always
  `never` (headless has no approval responder): a sandbox-confined command that
  needs escalation fails and is reported to the model instead of hanging.
- **Compaction:** `--harness-context-window` becomes `model_context_window` and
  `--harness-compaction-threshold` becomes `model_auto_compact_token_limit`
  (percentage of the window). Summary calls arrive as ordinary
  main-conversation turns in the capture.
- **Non-essential traffic:** update checks, analytics, feedback, web search,
  multi-agent and memory features are disabled in the generated config; the
  Responses WebSocket transport is turned off (the proxy speaks plain HTTP) and
  provider retries are set to zero.
- **Limitations:** `--harness-max-turns` is unsupported (no turn cap); use
  `--conversation-timeout`. `--harness-max-output-tokens` is not configurable in
  Codex (use `--request-param max_tokens=<n>`, which the proxy forces upstream).
  `--harness-bare` and `--harness-auto-mode-model` are Claude Code-specific and
  rejected. Request classes are not labelled.
- **Output:** `--json` streams NDJSON events to the harness log
  (`.harness.jsonl`); the last `turn.completed` event plus the last
  `agent_message` item is parsed into `history.run.result` (`type`, `usage`,
  `text`); `turn.failed`/`error` events are kept on failure. State lives under
  `/tmp/harness/codex-home` inside the container and is discarded with it.
- **Distribution:** `harness-prepare --harness codex` downloads the pinned
  GitHub release tarball and extracts its single statically linked (musl) binary,
  which runs on glibc and musl images alike (`linux-x64`, `linux-arm64`).

### Pi specifics

Select it with `--harness pi` (pinned `@earendil-works/pi-coding-agent`
`1.10.0`). Pi publishes a self-contained Bun-compiled release binary, so its
adapter runs the binary headless with no Node.js in the container:

```text
pi --mode json --no-session --agent-dir /tmp/harness/pi-agent \
   --provider benchmark --model <model> --tools read,bash,edit,write \
   --thinking off --no-extensions --no-skills --no-prompt-templates --no-mcp \
   --no-approve "<instruction>"
```

Pi speaks OpenAI Chat-Completions directly. The adapter writes two files into an
isolated agent directory (`$PI_CODING_AGENT_DIR`, `/tmp/harness/pi-agent`):

- `models.json` — a benchmark-only provider (`api: openai-completions`,
  `baseUrl: <proxy>/v1`, dummy capture key) declaring the served model with the
  configured `contextWindow` / `maxTokens`; compatibility switches disable
  `store`, the developer role, harness-sent `reasoning_effort` and prompt-cache
  keys for generic OpenAI-compatible gateways.
- `settings.json` — selects that provider/model and disables analytics, prompt
  cache warming, harness-level retries and thinking. `--harness-compaction-threshold`
  becomes `compaction.reserveTokens` (the context each run keeps free);
  `keepRecentTokens` is derived from the context window.

`PI_OFFLINE=1` disables startup requests to `pi.dev` (version checks and model
catalog refreshes). Project-provided extensions/skills/prompt templates/MCP
servers are disabled and project trust is not granted, so a repository cannot
change harness behavior; `AGENTS.md` context files (the harness memory file) are
still loaded from the agent dir and the repository.

- **Permissions:** Pi has no permission system (the container is the sandbox;
  it never prompts before tool calls), so `--harness-permission-mode` is
  rejected. The tool set is fixed to `read,bash,edit,write`.
- **Limitations:** `--harness-max-turns` is unsupported (no turn cap); use
  `--conversation-timeout`. `--harness-bare` and `--harness-auto-mode-model` are
  Claude Code-specific and rejected. Images are not enabled on the declared
  model (text-only benchmarks). No auxiliary model calls are made; compaction
  summaries are ordinary main-conversation turns in the capture.
- **Output:** `--mode json` streams NDJSON events to the harness log
  (`.harness.jsonl`); the terminal `agent_settled` event (and the last turn's
  stop reason) is parsed into `history.run.result`. `--mode json` exits zero even
  when a model call fails, so the stop reason/error are recorded in the result.
- **Distribution:** `harness-prepare --harness pi` downloads the pinned GitHub
  release tarball and extracts the single native binary (`linux-x64`,
  `linux-arm64`). The binary needs glibc ≥ 2.17, so Alpine/musl images are not
  supported.

### Upstream model resolution

The rollout manager needs the OpenAI-compatible URL, key and model name:

- URL: `--upstream-base-url`, else the LLM config `base_url` with `/v1`
  appended when missing (`https://llm-proxy...` → `https://llm-proxy.../v1`).
- key: `--upstream-api-key`, else the LLM config `api_key`.
- model: `--upstream-model`, else the LLM config `model` with client-side
  LiteLLM prefixes stripped (`litellm_proxy/anthropic/claude-sonnet-4` →
  `anthropic/claude-sonnet-4`, `openai/foo` → `foo`).
- the harness is told the resolved model name (`--harness-model` overrides it).

Headers configured under `litellm_params.extra_headers` in the LLM config are
injected into the harness requests (via `ANTHROPIC_CUSTOM_HEADERS` for Claude
Code, as provider `http_headers` for Codex and as provider `headers` for Pi),
so provider beta flags keep working through the proxy. Transport/auth headers
are stripped. When routing keys are enabled (the default), routing headers from
the LLM config are stripped too because the proxy owns the backend routing
headers; when disabled, they pass through like any other provider header.

The two default backend routing headers are `X-SMG-Routing-Key` (router
affinity) and `X-Session-ID` (session correlation). Their value is the rollout's
routing key, generated per instance attempt and shared by every upstream request
of that rollout. The benchmark host passes it to the proxy as `--routing-key`
along with `--routing-headers`; `OH_ROUTING_KEY_PREFIX` changes the generated key
prefix (default `rollout-`), `OH_ROUTING_KEY_HEADERS` appends extra header names,
and `OH_ROUTING_KEY_ENABLED=0` disables injection via `--no-routing`. These are
the same environment variables used by the OpenHands SDK and mini-swe-agent
entry points (see the repository README).

## What happens per instance

1. The official task image is pulled (if missing) and a long-lived container is
   started from it (`--entrypoint sleep infinity`); no agent server is involved.
2. The portable harness payload is installed (`docker cp`) or mounted
   (`-v ...:ro`), then smoke-checked inside the container (`--version` of the
   installed binary for Claude Code, Codex, Pi and DeepSeek Harness).
3. The repository is reset to the dataset `base_commit`
   (`/testbed` for SWE-bench, `/<repo>` for SWE-rebench-V2) and pre-existing
   untracked files are recorded so image build artifacts never leak into the
   patch.
4. One `rollout-manager` process is started on the host, bound to the Docker
   bridge gateway, and the harness runs headless inside the container (Claude
   Code with `-p --output-format stream-json`; Codex with `exec --json`; Pi with
   `--mode json`; DeepSeek Harness with `--profile headless --json`), with its
   model endpoint pointing at the proxy.
5. The harness JSONL event log is streamed line-by-line to the output directory
   (line-buffered, so `tail -f` shows events live while the run is in progress;
   stderr is interleaved); the proxy is finalized (`POST /rollout/finish`) and
   the export is validated.
6. `git add -A` + a `harness patch` commit + `git diff <base_commit> HEAD`
   yields the candidate patch (pre-existing untracked files are removed from it).
7. The optional `--judge` runs exactly like in the regular inference entry
   points, and a per-attempt history dump is written.

## Outputs

Everything lands in the evaluator's structured output directory, under
`.../harnesses/<harness>/` (`claude-code`, `codex`, `pi` or
`deepseek-harness`; separate from OpenHands runs, so resume and attempt
bookkeeping never mix):

```text
<eval_output_dir>/harnesses/<harness>/
├── metadata.json
├── output.jsonl                          # EvalOutput per instance (test_result.git_patch)
├── output_errors.jsonl
├── output.critic_attempt_<N>.jsonl
├── attempts/
│   ├── <instance>.attempt<N>.history.json.gz              # trajectory + patch + run metadata
│   ├── <instance>.attempt<N>.history.streamlined.json.gz  # auto-streamlined companion
│   └── <instance>.attempt<N>.history.streamlined-lite.json  # plain-text lite companion
├── <instance>.history.json.gz                         # winning attempt (published after the run)
├── <instance>.history.streamlined.json.gz             # streamlined winning attempt
├── <instance>.history.streamlined-lite.json           # plain-text lite winning attempt
├── rollout/
│   └── <instance>.attempt<N>.json        # rollout-manager trajectory export (schema v2)
├── logs/
│   ├── instance_<id>.log                 # framework log
│   ├── instance_<id>.output.log          # worker stdout/stderr
│   ├── <id>.attempt<N>.harness.jsonl     # Claude Code stream-json transcript
│   └── <id>.attempt<N>.rollout-manager.log
└── judge_logs/                           # swebench judge logs, when enabled
```

The **trajectory export** is the primary artifact: `trajectories` (prefix-tree
order) with strict OpenAI Chat-Completions `messages`, `loss_mask`,
`reasoning_content`, per-turn `request`/`response`, plus `request_log` (capture
order) and `stats`. In the **raw export** `messages` stays strict OpenAI
(`role`/`content`/`tools`/`tool_call_id`/`name`) and reasoning lives in the
message-aligned `reasoning_content` array (`null` where the model produced none).
The **assembled** artifacts (finalized history dumps, streamlined companions and
flattened records) mirror the model-facing request representation: assistant
messages carry the reasoning field right after `role`:

```json
{"role": "assistant", "reasoning_content": "...", "content": "...", "tool_calls": [...], "loss_mask": 0}
```

`loss_mask` is folded into assistant messages (`0`/`1`, last field) so each
sample carries its training targets directly; non-assistant messages have no
`loss_mask`, and the aligned trajectory array is kept for provenance.

The aligned `reasoning_content` arrays are kept on the trajectories for
provenance and older consumers. See the upstream
[rollout-manager README](https://github.com/lyuwen/rollout-manager#export-format)
for the export schema.

The per-instance **history JSON** mirrors the other benchmarks' dumps:

| Key | Content |
| --- | --- |
| `messages` | messages of the main conversation trajectory |
| `tools` | OpenAI function-tool list resolved for the main trajectory (directly usable by a trainer) |
| `tool_sets` | deduplicated raw tool-list variants seen in the session (provenance; per-turn mapping lives in the export's `turns[].tool_set`) |
| `trajectories`, `request_log`, `stats` | the rollout export's trajectory data |
| `test_result.git_patch` | candidate patch (also in `output.jsonl`) |
| `evaluation` | judge verdict (`true`/`false`/`null`), when a judge ran |
| `run` | harness exit code, duration, timeout flag, and the parsed terminal event (`stream-json` `result` for Claude Code, `final` for DeepSeek Harness) |
| `rollout_export` | relative path to the trajectory export |
| `repository` | repo path, base commit, ignored pre-existing untracked files |
| `warnings` | non-fatal harness/proxy problems (e.g. no captures) |
| `streamlined_history` | relative path to the gzipped auto-streamlined companion file |
| `streamlined_lite_history` | relative path to the plain-text streamlined-lite companion file |
| `restored_stop_sequences` | number of stripped stop sequences re-attached (when any) |

Every history dump is written as **one compact JSON document per file, terminated
by a newline**. Raw and streamlined histories are gzipped; the lite companion is
plain text. Concatenate them directly into a JSONL corpus:

```bash
# raw winning attempts (gzipped JSONL)
zcat <eval_output_dir>/harnesses/claude-code/*.history.json.gz > histories.jsonl
# or the plain-text lite companions, without per-trajectory turn bookkeeping
cat <eval_output_dir>/harnesses/claude-code/*.history.streamlined-lite.json > lite.jsonl
```

Task finalization also writes the gzipped streamlined companion
`attempts/<instance>.attempt<N>.history.streamlined.json.gz` (and
`<instance>.history.streamlined.json.gz` for the canonically published winning
attempt): prefix fragments merged, original tool arguments restored and stripped
stop sequences re-attached. Next to each streamlined file, the plain-text
`*.history.streamlined-lite.json` drops each trajectory's `turns` and the
aligned `reasoning_content`/`loss_mask`/`path_turn_indices` arrays, because the
streamliner already folded the reasoning and training mask into the message
dicts. It keeps the identifying/filter fields (`trajectory_id`, `kind`,
`exclude_from_training`, `tool_sets`, ...) plus two aligned per-turn arrays:
`request_classes[i]` is the request class (e.g. `main`, `auxiliary`,
`compaction`) of the turn whose assistant message is
`messages[turn_message_indices[i]]`. Training status for that turn is the folded
`loss_mask` on the message, so the full `turns` records are not needed. This
keeps agent, auxiliary-classifier and compaction turns distinguishable even in
runs that deliberately train auxiliary calls. Use the lite file for streaming
downstream processing and the full streamlined file when per-turn request
metadata is needed (e.g. `--split-tool-sets`). Disable the companions with
`--no-streamline-history`; the raw history is always written. See
[Streamlining fragmented histories](#streamlining-fragmented-histories).

## Building training data: flattening histories

`harness-flatten-histories` turns per-instance history dumps into **two**
HuggingFace-loadable JSONL files:

- the main file (``-o``): agentic trajectories **and compaction/summarization**
  records;
- the classifier file (derived as ``<output stem>.classifier.jsonl``, or
  ``--classifier-output``): auto-mode classifier samples whose reply is
  ``<block>yes</block>`` / ``<block>no</block>``, with the verdict extracted into
  a top-level ``classifier`` field (``"yes"`` / ``"no"``).

Classifier trajectories are exported even when they are capture-excluded (the
main file still honours ``--include-excluded`` / ``--train-excluded``).

Collect the history files first: the reader accepts plain or gzipped JSONL,
concatenated pretty-printed dumps, raw histories, streamlined histories and the
plain-text streamlined-lite companions. Flattening a **streamlined** history is
preferred (fragments already merged, original tool arguments restored, reasoning
and loss masks folded into messages); the lite file is the cheapest input if you
do not need per-turn metadata:

```bash
# one-line gzipped JSON docs -> JSONL
zcat eval_outputs/.../harnesses/claude-code/*.history.json.gz > histories.jsonl
# or the plain-text lite companions
cat eval_outputs/.../harnesses/claude-code/*.history.streamlined-lite.json > histories.jsonl
# or point the flatten command straight at gzipped streamlined files
uv run harness-flatten-histories \
  eval_outputs/.../harnesses/claude-code/*.history.streamlined.json.gz -o flat.jsonl

# main file: flat.jsonl, classifier file: flat.classifier.jsonl
uv run harness-flatten-histories histories.jsonl -o flat.jsonl
# explicit classifier destination
uv run harness-flatten-histories histories.jsonl -o flat.jsonl \
  --classifier-output classifier.jsonl
# raw (non-HF-normalized) records for debugging
uv run harness-flatten-histories histories.jsonl -o flat-raw.jsonl \
  --no-normalize-for-hf
```

Classifier samples can only be split into a file: when writing the main output
to stdout, either pass ``-o FILE`` or ``--classifier-output FILE``.

For the derived DeNovoSWE implement→review→fix histories,
`scripts/extract_review_trajectories_jsonl.py` is the multi-stage counterpart of
`scripts/extract_trajectories_jsonl.py`: it emits one row per stage trajectory,
preserves each trajectory's embedded `loss_mask`, treats each workflow stage as
an independent replay-masking scope, and copies the final root `evaluation` to
every row as the terminal reward for that instance.

Both tools report progress on stderr (enabled automatically when stderr is a
TTY). Serial flattening and streamline print periodic status lines such as
`[flatten] 12.3s histories=2 emitted_main=14 emitted_classifier=3`; `--workers`
mode shows a **tqdm progress bar** over input rows with a live record count,
e.g. `flatten: 63%|██████ | 10310/16384 [04:12<02:28, 41.2row/s, records=20311]`.
Use `--progress` to force progress in a log file, `--no-progress` to disable
it and `--progress-interval N` to change the cadence. In workers mode pass
`--total-rows N` (e.g. `--total-rows 16384`) so the bar has a total, percentage
and ETA; without it you still get rows done and rate but no ETA.

### Large NFS corpora (speed)

The flattener is optimized for large in-place JSONL corpora (many-GB files that
must stay on NFS):

- JSONL input is decoded with `orjson` (a first-line check selects the JSONL
  fast path; concatenated pretty-printed documents still use the slower scanner)
  and output records are written as buffered binary JSONL;
- per-record format validation is **off by default** (`--validate` enables it;
  `--strict` implies it) because it walks every message;
- `--workers N` shards a JSONL file across N **local** worker processes without
  copying it: each worker seeks to its own byte range of the same file, reads
  only that slice (so the file is read once in total) and writes its own
  `<output>.partNNN.jsonl` / `<classifier>.partNNN.jsonl` files. Only JSONL input
  and a file `--output` are supported;
- without `--merge-parts` the final files are the parts, which HuggingFace loads
  directly with `data_files="flat.part*.jsonl"` (and
  `"flat.classifier.part*.jsonl"`). `--merge-parts` streams the parts into the
  regular `-o`/classifier paths, but that re-reads and re-writes the whole
  output, so it is not recommended for 100 GB+ results.

For a 126 GB / 16k-row corpus on NFS:

```bash
# N = physical cores you can spare; each worker reads a disjoint byte range
uv run harness-flatten-histories histories.jsonl -o flat.jsonl \
  --workers 16 --total-rows 16384 --progress
# outputs: flat.part000.jsonl ... flat.part015.jsonl (+ classifier parts)
# load with HuggingFace: data_files="flat.part*.jsonl"
```

The tools stay self-contained (no SLURM dependency); `--workers` uses the local
cores only.

Two output shapes:

```bash
# default: one loss-masked record per captured trajectory fragment
uv run harness-flatten-histories histories.jsonl -o flat-fragments.jsonl

# one linear record per history row (the 6 fragments of a fragmented Claude Code
# session become a single 25-message trajectory)
uv run harness-flatten-histories histories.jsonl -o flat-stitched.jsonl --mode stitch

# same, but restore the model's original tool-call arguments where Claude Code
# normalized them before replaying history (e.g. stripped "cd /testbed &&")
uv run harness-flatten-histories histories.jsonl --mode stitch --stitch-verbatim

# split samples whenever the harness changed its tool list mid-trajectory
# (one record per contiguous tool-set phase, context duplicated)
uv run harness-flatten-histories histories.jsonl -o flat-tools.jsonl --split-tool-sets

# train already-masked auxiliary calls (auto-mode classifier/security monitor):
# keeps excluded trajectories and recomputes loss_mask so assistant messages are
# targets (implies --include-excluded)
uv run harness-flatten-histories histories.jsonl -o flat-aux.jsonl --train-excluded

# keep assistant content exactly as the API returned it (do not re-attach a
# single configured stop sequence, e.g. the auto-mode classifier's </block>)
uv run harness-flatten-histories histories.jsonl --include-excluded \
  --no-restore-stop-sequences

# keep uncommitted retry/attempt branch tails instead of dropping them
uv run harness-flatten-histories histories.jsonl -o flat-raw-branches.jsonl \
  --keep-dead-branches

# fail on format/consistency problems (useful in CI)
uv run harness-flatten-histories histories.jsonl --strict
```

Each output record has a stable top-level schema (normalized for
`datasets.load_dataset("json", ...)`):

| Key | Meaning |
| --- | --- |
| `instance_id` | instance identifier |
| `messages` | chat messages: `role`/`content` strings; `tool_calls` with JSON-string `function.arguments`; assistant messages additionally carry `reasoning_content` right after `role` when present and `loss_mask` (0/1) as the last field |
| `tools` | normalized function tools: `description` string, `parameters` as a JSON **string**, `required` string list, `strict` bool; `[]` for tool-less requests |
| `metadata` | JSON **string** with everything else (provenance, `attempt`, `harness`, `model`, `instruction`, `test_result`, `evaluation`, `rollout_export`, `stats`, trajectory ids/turn sets, aligned `loss_mask`/`reasoning_content` arrays, `restored_stop_sequences`, split/stitch fields, ...) |
| `classifier` | only in the classifier file: `"yes"` or `"no"` (extracted from `<block>yes|no</block>`) |

The normalization mirrors `zjlm/scripts/normalize_agentic_jsonl.py`: content is
always a string (structured content is JSON-serialized), tool-call arguments are
JSON strings, tools are wrapped/normalized (`parameters` serialized,
`required` defaulted) and all other entries are moved into the JSON-string
`metadata`, which HuggingFace loads as a plain string instead of inferring a
deep nested schema. Use `--no-normalize-for-hf` to keep the raw flattened
records for debugging.

Notes:

- The capture is one fragment per trajectory leaf; a single linear Claude Code
  conversation can produce several fragments because the client normalizes
  replayed tool inputs (Bash `cd <cwd> &&` stripping, Edit defaults). Use
  `--mode stitch` (optionally `--stitch-verbatim`) for one trajectory per
  session, or keep fragments as separate loss-masked samples.
- The capture also exports retry/attempt leaves whose final assistant reply was
  never committed (equivalent requests share the same prompt but the harness
  continued a different reply). Flattening drops such an uncommitted final
  reply, and drops the whole record if no training targets remain; pass
  `--keep-dead-branches` to preserve the raw fragments.
- Tool lists are per request: the history dump keeps deduplicated variants in
  `trajectories[].tool_sets` with a `turns[].tool_set` index. The flattened
  `tools` field is the variant used by the trajectory's last turn (falling back
  to the first variant), or `[]` when the request was tool-less. The root-level
  `tools` in `*.history.json[.gz]` is already the resolved list for the main
  trajectory; `tool_sets` keeps all variants for provenance (older dumps without
  per-trajectory sets may still expose the legacy list-of-lists `tools`).
- Flattening a `*.history.streamlined-lite.json` recovers `loss_mask` and
  `reasoning_content` from the folded message fields. It cannot provide
  `trained_turns`/per-turn indices and cannot split tool-set phases, because
  `turns` is omitted; use the full `*.history.streamlined.json.gz` (or raw
  history) when those are needed.
- `--split-tool-sets` handles trajectories whose tool list changed mid-way: the
  capture intentionally keeps them as one trajectory (tools are not part of the
  message-prefix identity), so the flattener emits one record per contiguous
  tool-set phase. Each record has `source: "trajectory-split"`, the phase's
  `tools`/`tool_set_index`, duplicated preceding context and only the phase's
  turns as training targets; `split_index`/`split_count`/
  `split_from_trajectory_id` are in `metadata` for reassembly.
- `tool.message` ids are checked against preceding assistant calls; trailing
  assistant tool calls without results are allowed (that continuation lives in
  the next fragment).
- `--include-excluded` keeps non-classifier trajectories masked out of training
  (`exclude_from_training`); they are dropped from the main file by default.
- `--train-excluded` does the same but recomputes `loss_mask` from the messages
  (assistant = 1) and sets `loss_mask_recomputed: true` (in `metadata`), for
  using excluded non-classifier turns as training data without re-capturing.
- Auto-mode classifier samples (`<block>yes|no</block>`) are always written to
  the classifier file, even if capture-excluded, so the main file never contains
  them; `--include-excluded`/`--train-excluded` do not move them into the main
  file.
- **Stop sequences are re-attached.** Chat-Completions and the Anthropic
  Messages API strip the matched stop sequence from the returned content.
  Claude Code's auto-mode classifier sends `stop: ["</block>"]` and gets back
  `<block>no`, so training on that reply would omit the closing token the model
  actually generated. The flattener appends a stop sequence back when the turn
  (a) configured exactly one string stop sequence, (b) finished with
  `finish_reason == "stop"`, and (c) the assistant reply is non-empty text
  without tool calls and does not already end with it. Each change is recorded
  in `restored_stop_sequences: [{message_index, turn_index, stop_sequence}]`.
  Multiple stop sequences are ambiguous (the API does not report which matched)
  and are left verbatim; use `--no-restore-stop-sequences` to disable the
  normalization entirely. New runs already have stop sequences re-attached at
  task finalization (raw and streamlined histories), so flattening is a no-op
  there — it is kept for older captures and for the capture export.
- A summary (`histories=… emitted_main=… emitted_classifier=… warnings=…`) is
  printed to stderr; warnings never change stdout, which is pure JSONL.

## Streamlining fragmented histories

Claude Code replays the conversation on every request but normalizes the replayed
tool arguments first (strips a leading `cd <cwd> &&` from Bash, adds
`replace_all: false` and trims trailing whitespace in Edit). Those replays no
longer match the stored assistant responses, so one logical conversation can be
exported as many prefix fragments (6 fragments for a 23-request run). The
`harness-streamline-histories` tool merges them **in the history JSON**, next to
the flattening step:

- fragments are grouped when one message list is a prefix of the other after
  both sides' tool calls are restored to the captured originals (the matching
  view is the same one written to the output, so any client replay rewrite is
  tolerated as long as the captured response recovers the original; Bash `cd`,
  Edit `replace_all` and trailing whitespace are recognized for contexts whose
  original response is missing); this covers the main conversation, sub-agents
  and other side conversations;
- a merged trajectory reuses the longest fragment's messages, restores the
  tool-call arguments the model originally generated (recovered from the
  captured responses, so the `cd <cwd> &&` prefix is back), unions the fragments'
  trained turns into `loss_mask`, re-interns `tool_sets`, and records the merge
  under `streamlined`; kept branch leaves that were not merged also get their
  original tool-call arguments restored;
- auxiliary requests (auto-mode classifier/security monitor) and
  compaction/summarization trajectories are kept unchanged (never merged);
- the root `messages`/`tools` come from the latest main-agent conversation
  trajectory (auxiliary and compaction trajectories are excluded);
- divergent conversation branches that are not prefixes of the chosen canonical
  fragment are kept as separate trajectories (no data is silently dropped).
  Auto-compaction is the common case: the compaction request branches from the
  pre-compaction leaf (`:N+1.parent = :N`), so a long session with 6 compactions
  keeps 7 merged chains plus the 6 pre-compaction branch leaves — both are needed
  because their trained turns are disjoint;
- output is written next to the input as gzipped
  `<id>.history.streamlined.json.gz` (one compact JSON line + trailing newline,
  like the raw dumps); a plain-text `<id>.history.streamlined-lite.json` drops
  the per-trajectory `turns`/`reasoning_content`/`loss_mask`/`path_turn_indices`
  fields (already folded into messages) for streaming consumers. The original
  history is never modified and existing outputs are skipped unless
  `--overwrite` is passed (a missing lite companion is written on skip).

```bash
# one claude-code dir
uv run harness-streamline-histories --dir \
  eval_outputs/.../harnesses/claude-code

# recursively discover directories for a job-array list
uv run harness-streamline-histories --root /path/to/run --list > dirs.txt

# dry-run / include per-attempt histories / keep API-verbatim aux replies
uv run harness-streamline-histories --dir ... --dry-run
uv run harness-streamline-histories --dir ... --include-attempts  # also attempts/*.json.gz
uv run harness-streamline-histories --dir ... --no-restore-stop-sequences
```

### Distributed SLURM job array

`scripts/streamline_histories_slurm.sh` processes one job directory per array
task. It is meant to run with the **run root** (the directory containing the
`{i}` job directories) as its working directory; `SLURM_ARRAY_TASK_ID` selects
`{i}` (zero-padded names like `00000` are handled, otherwise the i-th sorted
sub-directory is used):

```bash
cd logs/dsv41f1017-high-synth-cc-swerebenchv2-osr-all-run2
sbatch --array=0-$(($(find . -maxdepth 1 -mindepth 1 -type d | wc -l) - 1)) \
  /path/to/repo/scripts/streamline_histories_slurm.sh          # extra flags OK

# or one task per precomputed claude-code directory
uv run harness-streamline-histories --root "$PWD" --list > dirs.txt
sbatch --array=0-$(($(wc -l < dirs.txt) - 1)) \
  /path/to/repo/scripts/streamline_histories_slurm.sh dirs.txt
```

The launcher forwards extra arguments (`--overwrite`, `--dry-run`, ...), runs the
module via `uv run`, and falls back to the active Python interpreter when `uv`
is not on `PATH`. Run `uv sync` once on the cluster so the project environment
is available; the job itself needs no GPU and only reads/writes the run tree.

### Repairing runs produced before finalization existed

New runs need no post-processing: the runner writes the finalized raw history
and the streamlined companion itself. Older runs can be brought to the same
format by re-running the streamliner over the run tree; it detects streamlined
files written by old code (the `reasoning_embedded_messages` /
`loss_mask_embedded_messages` markers are missing), regenerates those, and skips
up-to-date ones:

```bash
# one task per job directory, repairing stale companions (add --include-attempts
# for runs that only have attempts/<id>.attemptN.history.json.gz files)
uv run harness-streamline-histories --root <run-root> --list > dirs.txt
sbatch --array=0-$(($(wc -l < dirs.txt) - 1)) \
  /path/to/repo/scripts/streamline_histories_slurm.sh dirs.txt
# or locally in one process
uv run harness-streamline-histories --root <run-root> [--include-attempts]
```

The raw `*.history.json[.gz]` files are left untouched (legacy plain dumps are
still valid inputs); the repaired `<id>.history.streamlined.json.gz` companion is
the compact, merged, reasoning-embedded artifact to use downstream, and
`<id>.history.streamlined-lite.json` is the plain-text derivative for streaming
consumers. `harness-flatten-histories`
also upgrades old raw histories on the fly (one-line records with reasoning
embedded, restored tool arguments and stop sequences).

Reference effects:

- `unidata__netcdf-c-1692` (23 requests): 6 fragments / 11 MB → 1 merged
  trajectory / 4.4 MB, 23 trained turns, 22 restored tool-call messages, root
  messages from the last (23rd) trajectory.
- `unidata__netcdf-c-2106` (506 requests, 6 compactions): 47 fragments / 566 MB
  → 13 trajectories / 358 MB (7 merged chains + 6 pre-compaction branch leaves),
  all 506 trained turns conserved, 500 unique tool-call messages restored (994
  restorations in total because branch-leaf contexts are duplicated; see
  `branch_trajectories_restored` in the `streamlined` summary), root messages
  from the last (506th) trajectory.

## Reliability notes

- Harness-level failures (non-zero exit, timeout, empty capture) are **outcomes,
  not exceptions**: the patch (possibly empty) is still scored, and the attempt
  is not re-run. Infrastructure failures (image pull, container start, proxy
  start, repo reset, patch extraction) raise and go through the normal retry
  loop with a fresh container.
- `--conversation-timeout` is a wall-clock budget for the harness run; the
  process is wrapped in the container's `timeout` and a host-side backstop kills
  the exec client if Docker hangs.
- A `rollout-manager` snapshot is written after every turn, so a crashed
  harness/proxy still leaves a partial (but valid) export.
- Requests are always made non-streaming to the upstream and re-rendered as SSE
  by the proxy; the proxy also serves `/v1/messages/count_tokens` with a
  character-based estimate (no tokenizer on the capture path).
- For streaming clients, the proxy sends SSE headers after a short delay and a
  `: keep-alive` comment every 15 seconds until the upstream reply arrives. Slow
  model calls therefore cannot trip the client stack's own silent-response
  timeout (for example Node/undici's default five-minute headers/body timeout)
  before the benchmark's configured request timeout.

## Manual smoke test

`scripts/harness_smoke.py` runs the full pipeline against a scripted fake
upstream and a local task image (no model backend needed):

```bash
# Reuse a downloaded native binary (skips the ~380 MiB download)
uv run python scripts/harness_smoke.py \
  --image <task-image-with-git-and-bash> \
  --claude-binary /path/to/claude \
  --dist-mode mount
```

It creates a git repo in the container, scripts one Bash tool call through the
capture proxy, and asserts that the patch and the trajectory export are
produced. DeepSeek Harness uses the same script (the shell tool is `bash`, and
the runtime can be seeded from a local runtime directory or wheel):

```bash
uv run python scripts/harness_smoke.py \
  --image <task-image-with-git-and-bash> \
  --harness deepseek-harness \
  --dsh-runtime /path/to/deepseek_harness_runtime/runtime \
  --dist-mode mount
```

## Debugging what the manager sends upstream

The **effective request body** is always captured per turn in the trajectory
export (`turns[].request`), including prompt messages, tools and the forced
sampling parameters. To also inspect what the proxy actually puts on the wire
(headers + body) in its own log, enable upstream request logging:

```bash
uv run swebench-infer-harnesses .llm_config/model.json \
  --rollout-log-upstream full \
  --rollout-log-upstream-max-chars 50000      # 0 = unlimited (default 20000)
```

- `--rollout-log-upstream summary` logs method/URL, model, message/tool counts,
  header *names* and body keys (cheap, no prompt content).
- `--rollout-log-upstream full` additionally logs the redacted headers and the
  JSON request body. Credentials (`Authorization`, `x-api-key`, `api-key`,
  cookies, ...) are always replaced with `<redacted>`; the body can be truncated
  with `--rollout-log-upstream-max-chars`.

Lines appear in
`<eval_output_dir>/logs/<instance>.attempt<N>.rollout-manager.log` as
`upstream request: POST ...` entries. Note that the logged body contains prompt
and tool-result content, so treat these logs with the same care as the
trajectory exports.

### Debugging protocol conversion (raw agent requests)

`--rollout-log-client` logs the **raw request the harness sent**, before the
rollout manager converts it (e.g. Codex's Responses `input` items, including
replayed `reasoning` items and tool calls). Pair it with
`--rollout-log-upstream full` to compare what the harness sent with what the
model backend received:

```bash
uv run swebench-infer-harnesses .llm_config/model.json \
  --rollout-log-client summary \
  --rollout-log-upstream full --rollout-log-upstream-max-chars 50000
```

`--rollout-log-client summary` logs method/protocol/body keys and
message/item/tool counts; `--rollout-log-client full` logs redacted headers and
the raw JSON body (truncated with `--rollout-log-client-max-chars`, default
20000; `0` = unlimited). Lines appear as `client request: POST ...` in the
per-instance rollout-manager log; credentials are always redacted, but the body
contains prompt/tool content.

To check whether model reasoning is being replayed into subsequent requests,
run the diagnostic over one or more rollout exports (or history dumps):

```bash
uv run python scripts/diagnose_rollout_reasoning.py \
  <eval_output_dir>/harnesses/codex/rollout/<instance>.attempt1.json
# add --turns for a per-turn table and --preview-chars N for longer samples
```

It reports, per trajectory, how many responses carry `reasoning_content`, how
many request assistant messages carry it, and whether the trajectory dump's
aligned `reasoning_content` array is complete. Missing `reasoning_content` is
attributed to its source so the protocol matters:

- **replay gap** — the response had reasoning text but the assistant message in
  the requests does not carry it. For `responses` (Codex) this means the proxy
  conversion dropped the replayed `reasoning` items; for `chat` (Pi, DeepSeek
  Harness; passthrough) it means the harness did not replay it.
- **no reasoning text** — the response itself had no reasoning text (for
  example the backend reported `reasoning_tokens` without returning reasoning
  text, as happened once in the DSH smoke run), so there is nothing to replay.
- **unmatched** — the assistant message does not correspond to a response in
  this session (e.g. resumed context), so replay cannot be verified.

The script exits non-zero when a replay gap or an unmatched message is found.
Remember that `turns[].request` is the effective payload sent to the model
backend (so missing `reasoning_content` there is a replay issue, not a dump
issue), while a trajectory's strict `messages` intentionally omit
`reasoning_content` — it lives in the aligned `reasoning_content` array.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `Cannot use --dangerously-skip-permissions as root` | The adapter sets `IS_SANDBOX=1`; if you removed it, restore it or run as non-root |
| Model reasoning missing from later Codex requests | Fixed by replaying Responses `reasoning` items as `reasoning_content`; verify with `scripts/diagnose_rollout_reasoning.py` and inspect raw traffic with `--rollout-log-client full` |
| `rollout-manager` not installed | Run `uv sync` (it is a core dependency) |
| `harness binary ... does not run in the task container` | Wrong `--harness-platform`, musl vs glibc image, or a non-Linux container |
| DeepSeek Harness runtime fails with a glibc error | The published runtime wheel is manylinux (glibc) only; use a glibc image or seed a payload built for that platform with `harness-prepare --harness deepseek-harness --wheel ...` |
| Day-one DeepSeek Harness download is slow / host offline | Download the `deepseek_harness_runtime_bin` wheel elsewhere and seed the cache: `harness-prepare --harness deepseek-harness --wheel runtime.whl --sha256 <checksum>`; the cache is then reused with no network |
| `Cannot create /opt/harness` | The image user cannot write `/opt`; pass `--harness-install-dir /tmp/harness-dist` |
| Upstream 400 / unsupported params | The backend must accept Chat-Completions with function tools; try `--harness-model` pinning, `--harness-bare`, or disable provider betas (`--harness-header` / LLM-config headers) |
| `rollout-manager did not become healthy ... (timed out)` while its log shows it running | The host-side control request was routed through an `http_proxy`/`all_proxy` in your shell. Control traffic bypasses proxies (and the manager subprocess gets `NO_PROXY` for loopback), so update to the current revision; the error now prints a TCP probe and the proxy environment. If it persists, check the host firewall for the Docker bridge and `--rollout-bind-host` |
| Model calls fail after roughly five minutes with `UND_ERR_HEADERS_TIMEOUT` / `Request timed out` while the proxy log shows no response yet | The proxy now sends SSE headers/heartbeats for streaming requests; if you still see a client-side five-minute timeout, confirm the harness actually requested a stream and that the proxy is the current vendored build |
| Instance is retried as `timed out` even though the harness log shows a normal harness-level failure | The finish request silently timed out because its client timeout matched the server's in-flight drain window. The runner now gives the finish request a grace period and reports finish transport failures as warnings |
| Proxy unreachable from container | Use the default Docker bridge; `--rollout-bind-host` can pin the host interface |
| Empty patch / zero captures | Harness never reached the model (check `logs/*.harness.jsonl` and `logs/*.rollout-manager.log`); the instance is scored unresolved |

## Adding another harness

1. Implement an `install`/`run` adapter (see
   `benchmarks/utils/harnesses/claude_code.py` or
   `benchmarks/utils/harnesses/deepseek_harness.py`) that installs a portable
   distribution into the container and runs the CLI headless with its model
   endpoint pointed at `proxy_url`; reuse the shared `InstalledHarness` /
   `HarnessRun` types from `base.py`.
2. Register it in `benchmarks/utils/harnesses/base.py` (`_FACTORY_PATHS`) and add
   the name to `SUPPORTED_HARNESSES` plus the per-harness maps in `config.py`
   (default version, platforms, permission modes).
3. Add a distribution source in `benchmarks/utils/harnesses/distribution.py` (and
   a `harness-prepare` seed path) if the harness does not use the Claude Code
   release feed or the DeepSeek Harness runtime wheel.

The per-instance pipeline (`runner.py`), capture proxy lifecycle (`rollout.py`),
Docker plumbing (`workspace.py`), patch extraction, judging and history dumping
are harness-independent.
