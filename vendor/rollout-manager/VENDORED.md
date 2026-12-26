# Vendored rollout-manager

Snapshot of <https://github.com/lyuwen/rollout-manager> at commit
`380427cfae49ac429c5cb7c5904982c7ab756ca6` ("Correlate tool results by id and
retain native prompts"), vendored into this repository so the harness pipeline
is self-contained: the proxy is installed from a tracked local path instead of
being fetched from GitHub at `uv sync` time.

## Local changes on top of upstream

- `--request-params JSON` (and `$ROLLOUT_REQUEST_PARAMS`): merge (override) a
  fixed set of Chat-Completions parameters into every upstream request *after*
  protocol conversion, so the benchmark's LLM sampling configuration
  (`temperature`, `top_p`, `top_k`, `reasoning_effort`, `seed`, `max_tokens`,
  provider `extra_body` entries, ...) applies to harness traffic that does not
  carry those parameters. Structural fields (`messages`, `stream`,
  `stream_options`, `tools`) are rejected; an explicit `--model` still wins over
  a `request_params` `model` entry. The overlay is visible in the captured
  per-turn `request`, so exports stay self-describing.
- Tests for the overlay and for `--request-params` parsing/validation.
- `--routing-key`, `--routing-headers` and `--no-routing`: make the backend
  routing headers configurable. Without the new flags the behaviour is unchanged
  (both default headers set to a fresh `rollout-<hex>` key per launch).
  `--routing-key` sets the exact key, `--routing-headers` replaces the header
  list (comma-separated), and `--no-routing` disables injecting and replacing
  routing headers. Used by the benchmark host to align the proxy with the shared
  routing-key environment configuration (`OH_ROUTING_KEY_*`).
- `--log-upstream-requests {summary,full}` and
  `--log-upstream-max-chars`: opt-in logging of the requests sent to the backend
  (`summary`: method/url/body shape/header names; `full`: redacted headers plus
  the JSON body, truncated to the configured character limit). Credential
  headers are always redacted.
- Responses API → Chat-Completions conversion normalizes the Responses
  `developer` message role to the legacy Chat-Completions `system` role. Codex
  sends its instructions as `developer` messages, and most open-model chat
  templates only accept `system`. Chat-Completions passthrough traffic is
  untouched.
- Responses API → Chat-Completions conversion replays prior `reasoning` items
  (the summary/content text; opaque `encrypted_content` is ignored) as
  `reasoning_content` on the assistant message of the same turn. Codex sends
  its previous reasoning back in the Responses `input`; without this replay the
  model backend never sees the reasoning it produced on earlier turns (notably
  DeepSeek-style thinking models with tool calls). Orphan reasoning items that
  are not followed by assistant output are dropped.
- `--log-client-requests {summary,full}` and `--log-client-max-chars`: opt-in
  logging of the raw agent request before protocol conversion (e.g. Responses
  `input` items), complementing `--log-upstream-requests` for debugging harness
  message conversion. Credential headers are always redacted.
- Streaming requests whose upstream reply takes longer than
  `--sse-early-header-delay-sec` get their SSE headers early and a periodic
  `: keep-alive` comment (`--sse-heartbeat-interval-sec`) while the proxy waits
  for the non-streaming upstream call. This keeps clients with short silent-
  response timeouts (Node/undici defaults to five minutes) from aborting slow
  model calls, without changing the capture path. Fast replies and fast
  upstream failures still take the original HTTP-status path.

## Updating / upstreaming

Push the same change to the upstream repository, then switch
`pyproject.toml [tool.uv.sources] rollout-manager` back to a pinned git `rev`
and remove this directory plus the `vendor/rollout-manager` entry from
`[tool.uv.workspace]`-adjacent configuration (none) / `uv.lock` regeneration.
Until then, re-sync this snapshot from the upstream clone at the commit above
and re-apply the two local commits when bumping the vendored version.
