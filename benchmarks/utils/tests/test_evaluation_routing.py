"""Tests for per-rollout routing-key assignment in the Evaluation worker."""

from __future__ import annotations

from typing import Any, List
from unittest.mock import Mock

import pytest
from pydantic import PrivateAttr

from benchmarks.utils.evaluation import Evaluation
from benchmarks.utils.models import EvalInstance, EvalMetadata, EvalOutput
from openhands.sdk import LLM
from openhands.sdk.critic import PassCritic


@pytest.fixture(autouse=True)
def _clean_routing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OH_ROUTING_KEY_ENABLED",
        "OH_ROUTING_KEY_PREFIX",
        "OH_ROUTING_KEY_HEADERS",
    ):
        monkeypatch.delenv(name, raising=False)


def _llm() -> LLM:
    return LLM(
        model="openai/gpt-4o-mini",
        api_key="sk-test",
        base_url="http://localhost:1/v1",
        extra_headers={"X-Test": "1"},
    )


def _metadata(tmp_path: Any, llm: LLM | None = None) -> EvalMetadata:
    return EvalMetadata(
        llm=llm or _llm(),
        dataset="test",
        dataset_split="test",
        max_iterations=1,
        eval_output_dir=str(tmp_path / "out"),
        details={},
        max_attempts=1,
        max_retries=0,
        critic=PassCritic(),
    )


class _DummyEvaluation(Evaluation):
    def prepare_instances(self) -> List[EvalInstance]:
        return []

    def prepare_workspace(
        self,
        instance: EvalInstance,
        resource_factor: int = 1,
        forward_env: list[str] | None = None,
    ) -> Any:
        return Mock()

    def evaluate_instance(self, instance: EvalInstance, workspace: Any) -> EvalOutput:
        return EvalOutput(
            instance_id=instance.id,
            test_result={},
            instruction=None,
            error=None,
            history=[],
            instance=instance.data,
        )


def test_rollout_routing_key_is_fresh_per_rollout(tmp_path) -> None:
    evaluator = _DummyEvaluation(metadata=_metadata(tmp_path), num_workers=1)

    key = evaluator.rollout_routing_key()
    assert key is not None
    assert key.startswith("rollout-")
    assert evaluator.metadata.llm.extra_headers == {
        "X-Test": "1",
        "X-SMG-Routing-Key": key,
        "X-Session-ID": key,
    }
    # Accessing the key again within the same rollout is stable.
    assert evaluator.rollout_routing_key() == key

    next_key = evaluator._begin_rollout_routing()
    assert next_key is not None
    assert next_key != key
    assert evaluator.rollout_routing_key() == next_key
    assert evaluator.metadata.llm.extra_headers == {
        "X-Test": "1",
        "X-SMG-Routing-Key": next_key,
        "X-Session-ID": next_key,
    }


def test_rollout_routing_key_respects_disable(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OH_ROUTING_KEY_ENABLED", "0")
    llm = LLM(
        model="openai/gpt-4o-mini",
        api_key="sk-test",
        extra_headers={"X-SMG-Routing-Key": "static"},
    )
    evaluator = _DummyEvaluation(metadata=_metadata(tmp_path, llm=llm), num_workers=1)

    assert evaluator.rollout_routing_key() is None
    assert evaluator._begin_rollout_routing() is None
    assert llm.extra_headers == {"X-SMG-Routing-Key": "static"}


class _RecordingEvaluation(_DummyEvaluation):
    _seen: list[tuple[str | None, dict[str, str]]] = PrivateAttr(default_factory=list)

    def prepare_workspace(
        self,
        instance: EvalInstance,
        resource_factor: int = 1,
        forward_env: list[str] | None = None,
    ) -> Any:
        workspace = Mock()
        workspace.__exit__ = Mock()
        return workspace

    def evaluate_instance(self, instance: EvalInstance, workspace: Any) -> EvalOutput:
        self._seen.append(
            (
                self.rollout_routing_key(),
                dict(self.metadata.llm.extra_headers or {}),
            )
        )
        return super().evaluate_instance(instance, workspace)

    @property
    def seen(self) -> list[tuple[str | None, dict[str, str]]]:
        return self._seen


def test_worker_assigns_fresh_routing_key_per_rollout(tmp_path) -> None:
    llm = _llm()
    evaluator = _RecordingEvaluation(
        metadata=_metadata(tmp_path, llm=llm), num_workers=1
    )

    evaluator._process_one_mp(EvalInstance(id="a", data={}), None, critic_attempt=1)
    evaluator._process_one_mp(EvalInstance(id="b", data={}), None, critic_attempt=1)

    assert len(evaluator.seen) == 2
    key_a, headers_a = evaluator.seen[0]
    key_b, headers_b = evaluator.seen[1]
    assert key_a is not None and key_b is not None
    assert key_a != key_b
    assert headers_a["X-SMG-Routing-Key"] == key_a
    assert headers_a["X-Session-ID"] == key_a
    assert headers_b["X-SMG-Routing-Key"] == key_b
    assert headers_b["X-Session-ID"] == key_b
