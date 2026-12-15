"""Replay-style context condensation for mini-swe-agent rollouts.

mini-swe-agent resends the full transcript on every model call and has no
condenser. This module adds an opt-in ``replay`` condenser that mirrors the
OpenHands SDK ``ReplaySummarizingCondenser`` (itself adapted from DeepSeek
Harness's ``compaction-basic`` plugin):

- pressure is measured in estimated tokens against the agent model's context
  budget (``threshold_ratio`` * window) or an absolute ``max_tokens``;
- the pinned front (``keep_first`` messages) and the newest
  ``retain_ratio``/``retain_tokens`` of the transcript are kept verbatim;
- the forgotten span is summarized by **replaying its real messages** (tool
  calls, arguments and outputs included) with the SDK compaction prompt;
- the summary is framed exactly like the SDK/DSH checkpoint
  (``CHECKPOINT_PREAMBLE`` + ``<compacted-summary>``), so the same checkpoint
  markers are recognizable downstream;
- a summary that does not shrink its source is rejected and retried with a
  larger forgotten span.

The condenser only changes the **request view** passed to the wrapped mini
model. The agent's own ``messages`` (and therefore the stored transcript) stay
untouched; condensation provenance is exposed separately for history export.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Sequence

from pydantic import BaseModel, Field, model_validator

from benchmarks.utils.miniswe.context import estimate_prompt_tokens
from openhands.sdk import get_logger


logger = get_logger(__name__)

CHECKPOINT_PREAMBLE = (
    "This is an automatically generated checkpoint condensing an earlier span of the "
    "conversation to free up context. Treat the captured context as established "
    "background and build on it without restating it. Continue the task directly from "
    "the messages that follow, without acknowledging this checkpoint."
)
SUMMARY_OPEN_TAG = "<compacted-summary>"
SUMMARY_CLOSE_TAG = "</compacted-summary>"

_FALLBACK_SUMMARY_PROMPT = """You are now acting as a compaction engine for this AI coding assistant. The messages above are the verbatim history of an earlier span of the conversation. Condense them into a structured checkpoint that lets another model resume the work with no loss of essential context.

Output EXACTLY the Markdown structure below: keep every section, in order. Use terse bullets, not prose paragraphs. Write "(none)" for an empty section.

## Primary Request and Intent
## Key Technical Concepts
## Files and Code
## Errors and Fixes
## Pending Jobs
## Current Work
## Next Step
## Critical Context

Rules:
- Preserve exact file paths, commands, error strings, identifiers and code fragments.
- Do not mention this summarization request or that the context was compacted.
- If the messages already contain a checkpoint, merge newer information into one consolidated checkpoint instead of copying it forward verbatim.
- Output only the checkpoint text: do not call any tool.
"""

SummaryFn = Callable[[list[dict[str, Any]], str], "SummaryResult"]
"""Callable ``(messages, prompt) -> SummaryResult`` used for the condensation call."""


class SummaryResult(BaseModel):
    """One summarizer response plus optional accounting."""

    text: str
    response_id: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class MiniReplayCondenserConfig(BaseModel):
    """Configuration for :class:`MiniReplayCondenser` (SDK-compatible names)."""

    threshold_ratio: float = Field(default=0.8, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, gt=0)
    retain_ratio: float | None = Field(default=0.16, gt=0.0, lt=1.0)
    retain_tokens: int | None = Field(default=None, gt=0)
    keep_first: int = Field(default=2, ge=1)
    max_event_chars: int | None = Field(default=None, gt=0)
    compaction_retries: int = Field(default=1, ge=0)
    checkpoint_framing: bool = True
    context_window_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_retain_budget(self) -> "MiniReplayCondenserConfig":
        if self.retain_ratio is not None and self.retain_tokens is not None:
            raise ValueError("retain_ratio and retain_tokens are mutually exclusive")
        if self.retain_ratio is None and self.retain_tokens is None:
            self.retain_ratio = 0.16
        return self

    def pressure_tokens(self) -> int | None:
        """Token pressure that triggers condensation, or None if unmeasurable."""
        limits: list[int] = []
        if self.context_window_tokens:
            limits.append(int(self.context_window_tokens * self.threshold_ratio))
        if self.max_tokens is not None:
            limits.append(int(self.max_tokens))
        return min(limits) if limits else None

    def retain_budget(self, scale: float = 1.0) -> int:
        """Verbatim retained-tail budget in tokens (0 if unmeasurable)."""
        if self.retain_tokens is not None:
            return max(int(self.retain_tokens * scale), 1)
        if self.retain_ratio is not None and self.context_window_tokens:
            return max(int(self.context_window_tokens * self.retain_ratio * scale), 1)
        return 0


def load_compaction_prompt() -> str:
    """Reuse the SDK/DSH replay summarization prompt when available."""
    try:
        from openhands.sdk.context.condenser import replay_summarizing_condenser

        prompt_dir = replay_summarizing_condenser.PROMPT_DIR
        prompt_file = replay_summarizing_condenser.PROMPT_FILE
        with open(f"{prompt_dir}/{prompt_file}", encoding="utf-8") as handle:
            return handle.read()
    except (ImportError, AttributeError, FileNotFoundError):  # pragma: no cover
        return _FALLBACK_SUMMARY_PROMPT


def resolve_replay_config(
    raw: dict[str, Any] | None,
    *,
    context_window_tokens: int | None,
) -> MiniReplayCondenserConfig:
    """Validate user config and fill the context window from the LLM config."""
    values = dict(raw or {})
    # ``retain_ratio`` defaults to 0.16; an explicit ``retain_tokens`` replaces
    # that default unless the caller also supplied ``retain_ratio`` itself.
    if "retain_tokens" in values and "retain_ratio" not in values:
        values["retain_ratio"] = None
    config = MiniReplayCondenserConfig.model_validate(values)
    if config.context_window_tokens is None and context_window_tokens:
        config = config.model_copy(
            update={"context_window_tokens": int(context_window_tokens)}
        )
    if config.pressure_tokens() is None:
        raise ValueError(
            "mini replay condenser needs a context window: set "
            "max_input_tokens in the LLM config or pass max_tokens/"
            "context_window_tokens in --mini-condenser-config"
        )
    return config


def _is_tool_result(message: dict[str, Any]) -> bool:
    return (
        message.get("type") == "function_call_output" or message.get("role") == "tool"
    )


def message_text(message: dict[str, Any]) -> str:
    """Text carried by a mini message (chat content or tool output)."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    output = message.get("output")
    return output if isinstance(output, str) else ""


def _truncate_message(message: dict[str, Any], max_chars: int | None) -> dict[str, Any]:
    if not max_chars:
        return message
    text = message_text(message)
    if len(text) <= max_chars:
        return message
    shortened = text[:max_chars] + "\n...[truncated for summarization]"
    if "content" in message:
        return {**message, "content": shortened}
    if "output" in message:
        return {**message, "output": shortened}
    return message


def _safe_tail_start(messages: Sequence[dict[str, Any]], end: int) -> int:
    """Move a retained-tail boundary backwards so it never starts with a tool result."""
    while end < len(messages) and end > 0 and _is_tool_result(messages[end]):
        end -= 1
    return end


def _matching_tool_call_message(messages: Sequence[dict[str, Any]], index: int) -> int:
    """Return the assistant tool-call message owning the tool result at ``index``."""
    while index > 0 and _is_tool_result(messages[index]):
        index -= 1
    return index


def _frame_summary(summary: str, *, framing: bool) -> str:
    if not framing:
        return summary.strip()
    return (
        f"{CHECKPOINT_PREAMBLE}\n\n"
        f"{SUMMARY_OPEN_TAG}\n{summary.strip()}\n{SUMMARY_CLOSE_TAG}"
    )


def _checkpoint_message(framed_summary: str) -> dict[str, Any]:
    return {"role": "user", "content": framed_summary}


class _NoCondensation(Exception):
    pass


class MiniReplayCondenser:
    """Stateful request-view condenser for mini-swe-agent."""

    def __init__(
        self,
        config: MiniReplayCondenserConfig,
        summarize: SummaryFn,
        *,
        token_counter: Callable[[list[dict[str, Any]]], int] | None = None,
        prompt: str | None = None,
    ) -> None:
        self.config = config
        self._summarize = summarize
        self._token_counter = token_counter or estimate_prompt_tokens
        self._prompt = prompt or load_compaction_prompt()
        self._summary: str | None = None
        self._cutoff: int | None = None
        self._last_view: list[dict[str, Any]] | None = None
        self.stats: list[dict[str, Any]] = []
        self._segments: list[list[dict[str, Any]]] = []
        self._compaction_entries: list[dict[str, Any]] = []
        self._checkpoint_id: str | None = None

    # -- public API --------------------------------------------------------

    @property
    def summary(self) -> str | None:
        return self._summary

    @property
    def cutoff(self) -> int | None:
        return self._cutoff

    @property
    def last_view(self) -> list[dict[str, Any]] | None:
        return self._last_view

    @property
    def report(self) -> dict[str, Any]:
        return {
            "kind": "replay",
            "config": self.config.model_dump(),
            "threshold_tokens": self.config.pressure_tokens(),
            "compactions": list(self.stats),
            "trajectory_segments": len(self._segments) + 1,
            "checkpoint": self._summary,
            "cutoff": self._cutoff,
        }

    def view(self, messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Model-facing view: pinned front + latest checkpoint + retained tail."""
        if self._summary is None or self._cutoff is None:
            return list(messages)
        checkpoint = _checkpoint_message(self._summary)
        pinned = list(messages[: self.config.keep_first])
        tail = list(messages[self._cutoff :])
        return pinned + [checkpoint] + tail

    def tokens(self, messages: Sequence[dict[str, Any]]) -> int:
        return self._token_counter(list(messages))

    def prepare(self, messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return the request view, condensing first when pressure is exceeded.

        This is called once per model query. It never mutates ``messages``.
        """
        view = self.view(messages)
        threshold = self.config.pressure_tokens()
        if threshold is None or self.tokens(view) <= threshold:
            self._last_view = view
            return view

        # At most two compactions per request keep one oversized turn from
        # causing an unbounded summarizer loop.
        for _ in range(2):
            try:
                view = self._compact(messages, view)
            except _NoCondensation as exc:
                logger.warning("mini replay condenser skipped: %s", exc)
                break
            self._last_view = view
            if self.tokens(view) <= threshold:
                break
        self._last_view = view
        return view

    # -- compaction --------------------------------------------------------

    def _compact(
        self, messages: Sequence[dict[str, Any]], view: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        raw_messages = list(messages)
        before_view = list(view)
        keep_first = self.config.keep_first
        threshold = self.config.pressure_tokens()
        assert threshold is not None

        last_error: Exception | None = None
        for attempt in range(self.config.compaction_retries + 1):
            scale = 0.5**attempt
            try:
                end = self._select_end(view, self.config.retain_budget(scale))
                forgotten = view[keep_first:end]
                if not forgotten:
                    raise _NoCondensation("no balanced forgotten span fits")
                summarize_messages = [
                    _truncate_message(message, self.config.max_event_chars)
                    for message in (view[:keep_first] + forgotten)
                ]
                try:
                    summary_result = self._summarize(summarize_messages, self._prompt)
                except Exception as exc:
                    raise _NoCondensation(
                        f"summarizer call failed: {type(exc).__name__}: {exc}"
                    ) from exc
                if not summary_result.text.strip():
                    raise _NoCondensation("summarizer returned an empty checkpoint")
                framed = _frame_summary(
                    summary_result.text,
                    framing=self.config.checkpoint_framing,
                )
                summary_tokens = self.tokens([_checkpoint_message(framed)])
                forgotten_tokens = self.tokens(forgotten)
                if summary_tokens >= forgotten_tokens:
                    raise _NoCondensation(
                        f"summary did not shrink its source "
                        f"({summary_tokens} >= {forgotten_tokens} tokens)"
                    )
                new_cutoff = self._raw_cutoff(end)
                if self._cutoff is not None and new_cutoff <= self._cutoff:
                    raise _NoCondensation("compaction did not advance the cutoff")
                before_tokens = self.tokens(view)
                old_cutoff = self._cutoff
                if old_cutoff is None:
                    forgotten_event_ids = [
                        f"message:{index}"
                        for index in range(self.config.keep_first, new_cutoff)
                    ]
                else:
                    forgotten_event_ids = [f"checkpoint:{self._checkpoint_id}"] + [
                        f"message:{index}" for index in range(old_cutoff, new_cutoff)
                    ]
                compaction_id = f"condensation-{uuid.uuid4().hex}"
                compaction_timestamp = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                )
                self._summary = framed
                self._cutoff = new_cutoff
                self._checkpoint_id = compaction_id
                compacted = self.view(raw_messages)
                result_payload = {
                    "id": compaction_id,
                    "kind": "Condensation",
                    "timestamp": compaction_timestamp,
                    "source": "mini-replay-condenser",
                    "summary": framed,
                    "summary_offset": new_cutoff,
                    "forgotten_event_ids": forgotten_event_ids,
                    "forgotten_messages": len(forgotten),
                    "forgotten_tokens": forgotten_tokens,
                    "summary_tokens": summary_tokens,
                    "llm_response_id": summary_result.response_id,
                }
                self.stats.append(
                    {
                        "attempt": attempt,
                        **result_payload,
                        "tokens_before": before_tokens,
                        "tokens_after": self.tokens(compacted),
                        "cutoff": new_cutoff,
                        "prompt_tokens": summary_result.prompt_tokens,
                        "completion_tokens": summary_result.completion_tokens,
                    }
                )
                # OpenHands trajectory contract: the segment that ended at this
                # compaction, followed by the compaction request/response record.
                self._segments.append(before_view)
                self._compaction_entries.append(
                    {
                        "type": "compaction",
                        "trigger": "pressure",
                        "trigger_events": [],
                        "request": summarize_messages
                        + [{"role": "user", "content": self._prompt}],
                        "response": {
                            "role": "assistant",
                            "content": summary_result.text,
                        },
                        "result": result_payload,
                    }
                )
                logger.info(
                    "mini replay condenser: %d messages / %d tokens -> %d tokens "
                    "(cutoff=%d)",
                    len(forgotten),
                    before_tokens,
                    self.tokens(compacted),
                    new_cutoff,
                )
                return compacted
            except _NoCondensation as exc:
                last_error = exc
                logger.warning(
                    "mini replay condenser attempt %d rejected: %s", attempt, exc
                )
        raise _NoCondensation(str(last_error) if last_error else "no condensation")

    def _select_end(self, view: list[dict[str, Any]], retain_budget: int) -> int:
        keep_first = self.config.keep_first
        if len(view) <= keep_first:
            raise _NoCondensation("conversation has no condenseable messages")
        end = len(view)
        retained_tokens = 0
        while end > keep_first and retained_tokens < max(retain_budget, 1):
            end -= 1
            retained_tokens += self.tokens([view[end]])
        if end <= keep_first:
            raise _NoCondensation("retained tail covers the whole condenseable span")
        end = _safe_tail_start(view, end)
        # With an existing checkpoint, view[keep_first] is that checkpoint. A
        # span containing only the old checkpoint forgets no real message.
        minimum = keep_first + (2 if self._summary is not None else 1)
        if end < minimum:
            raise _NoCondensation("no forgotten messages before the retained tail")
        return end

    def _raw_cutoff(self, view_end: int) -> int:
        if self._summary is None or self._cutoff is None:
            return view_end
        return self._cutoff + (view_end - self.config.keep_first - 1)

    def trajectory_entries(
        self, messages: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Return alternating trajectory/compaction export entries.

        A trajectory entry holds the accumulated model view at the end of a
        segment; compaction entries carry the summarizer request, response and
        result. The final entry is the model view after the last compaction and
        includes the last response/observation.
        """
        entries: list[dict[str, Any]] = []
        for segment, compaction in zip(
            self._segments, self._compaction_entries, strict=True
        ):
            entries.append({"type": "trajectory", "messages": list(segment)})
            entries.append(compaction)
        entries.append({"type": "trajectory", "messages": self.view(messages)})
        return entries


class CondensingMiniModel:
    """mini model proxy that applies replay condensation to each request."""

    def __init__(self, model: Any, condenser: MiniReplayCondenser) -> None:
        self._model = model
        self._condenser = condenser

    @property
    def condenser(self) -> MiniReplayCondenser:
        return self._condenser

    @property
    def report(self) -> dict[str, Any]:
        return self._condenser.report

    @property
    def model_view(self) -> list[dict[str, Any]] | None:
        return self._condenser.last_view

    def trajectory_entries(
        self, messages: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return self._condenser.trajectory_entries(messages)

    def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return self._model.query(self._condenser.prepare(messages), **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def build_litellm_summarizer(
    *,
    llm: Any,
    timeout: int | None = None,
    rollout_key: str | None = None,
) -> SummaryFn:
    """Build a summarizer that calls the configured LLM through LiteLLM.

    The call reuses the agent LLM's request kwargs (extra body/headers,
    reasoning/proxy options) but deliberately sends no tools. ``rollout_key``
    keeps the summarizer's routing headers on the same key as the rollout.
    """
    from benchmarks.utils.miniswe.model import litellm_model_kwargs

    kwargs = litellm_model_kwargs(llm=llm, rollout_key=rollout_key, timeout=timeout)
    kwargs.pop("tools", None)
    kwargs.pop("tool_choice", None)
    model_name = llm.model

    def _summarize(messages: list[dict[str, Any]], prompt: str) -> SummaryResult:
        import litellm

        request = list(messages) + [{"role": "user", "content": prompt}]
        response: Any = litellm.completion(
            model=model_name,
            messages=request,
            **kwargs,
        )
        choice: Any = response.choices[0]
        message: Any = choice.message
        text = message.content
        if isinstance(text, list):
            text = "\n".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in text
            )
        usage: Any = getattr(response, "usage", None)
        return SummaryResult(
            text=str(text or ""),
            response_id=getattr(response, "id", None),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

    return _summarize
