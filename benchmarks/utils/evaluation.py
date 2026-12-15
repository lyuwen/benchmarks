"""
Evaluation orchestrator.
"""

import json
import math
import os
import signal
import sys
import time
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from uuid import UUID

from lmnr import Laminar
from pydantic import BaseModel, Field, PrivateAttr
from tqdm import tqdm

from benchmarks.utils.constants import OUTPUT_FILENAME
from benchmarks.utils.critics import get_completed_instances
from benchmarks.utils.iterative import aggregate_results, get_failed_instances
from benchmarks.utils.laminar import LMNR_ENV_VARS, LaminarEvalMetadata, LaminarService
from benchmarks.utils.models import (
    EvalInstance,
    EvalInstanceID,
    EvalMetadata,
    EvalOutput,
    RemoteRuntimeAllocation,
)
from benchmarks.utils.routing_key import (
    apply_routing_key_to_llm,
    maybe_generate_routing_key,
)
from openhands.sdk import get_logger
from openhands.sdk.critic import CriticBase
from openhands.sdk.workspace import RemoteWorkspace
from openhands.workspace import APIRemoteWorkspace


logger = get_logger(__name__)

SHUTDOWN_GRACE_SECONDS_ENV_VAR = "OH_SHUTDOWN_GRACE_SECONDS"
DEFAULT_SHUTDOWN_GRACE_SECONDS = 30.0


def resolve_shutdown_grace_seconds() -> float:
    """Resolve the worker shutdown grace period from the environment.

    Reads ``OH_SHUTDOWN_GRACE_SECONDS`` and falls back to
    ``DEFAULT_SHUTDOWN_GRACE_SECONDS`` (30.0) when it is unset, unparseable,
    or not a positive finite number. A malformed value is logged as a warning
    rather than raised, so a bad host setting never breaks a shutdown path.
    """
    raw = os.environ.get(SHUTDOWN_GRACE_SECONDS_ENV_VAR)
    if raw is None or raw.strip() == "":
        return DEFAULT_SHUTDOWN_GRACE_SECONDS

    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not a number; using default %.1fs",
            SHUTDOWN_GRACE_SECONDS_ENV_VAR,
            raw,
            DEFAULT_SHUTDOWN_GRACE_SECONDS,
        )
        return DEFAULT_SHUTDOWN_GRACE_SECONDS

    if not math.isfinite(value) or value <= 0:
        logger.warning(
            "%s=%r must be a positive finite number; using default %.1fs",
            SHUTDOWN_GRACE_SECONDS_ENV_VAR,
            raw,
            DEFAULT_SHUTDOWN_GRACE_SECONDS,
        )
        return DEFAULT_SHUTDOWN_GRACE_SECONDS

    return value


def install_worker_signal_handlers() -> None:
    """Make SIGTERM/SIGINT raise so the worker's cleanup `finally` runs.

    ProcessPoolExecutor shutdown sends SIGTERM. Under the default disposition
    the process dies immediately and the `finally` that calls
    workspace.__exit__ never executes, orphaning containers and networks.
    Raising KeyboardInterrupt routes termination through normal unwinding.

    The handler only raises: no Docker or other I/O work happens inside an
    asynchronous signal handler.
    """

    def _raise_on_signal(signum, frame):  # type: ignore[no-untyped-def]
        raise KeyboardInterrupt(f"worker received signal {signum}")

    signal.signal(signal.SIGTERM, _raise_on_signal)
    signal.signal(signal.SIGINT, _raise_on_signal)


OnResult = Callable[[EvalInstance, EvalOutput], None]


class Evaluation(ABC, BaseModel):
    """Abstract orchestrator for instance processing (process-based)."""

    metadata: EvalMetadata
    num_workers: int = Field(default=1, ge=1)
    current_attempt: int = Field(
        default=1, description="Current attempt number (1-indexed)"
    )

    _current_routing_key: str | None = PrivateAttr(default=None)
    _routing_key_initialized: bool = PrivateAttr(default=False)

    def _begin_rollout_routing(self) -> str | None:
        """Assign a fresh routing key to this rollout and apply it to the LLM.

        Called once per rollout (instance attempt or retry) in the worker. The
        key is also cached for modes that pass it explicitly to their adapter
        (mini-swe-agent and blackbox harnesses). Disabled via
        ``OH_ROUTING_KEY_ENABLED``, in which case the LLM config is untouched
        and ``None`` is returned.
        """
        key = maybe_generate_routing_key()
        self._current_routing_key = key
        self._routing_key_initialized = True
        if key is not None:
            apply_routing_key_to_llm(self.metadata.llm, key)
        return key

    def rollout_routing_key(self) -> str | None:
        """Routing key for the current rollout.

        Lazily generates one when the rollout was not started through the normal
        worker path (e.g. a direct ``evaluate_instance`` test).
        """
        if not self._routing_key_initialized:
            return self._begin_rollout_routing()
        return self._current_routing_key

    def model_post_init(self, __context) -> None:
        """Save metadata to output directory after initialization."""
        # Ensure output directory exists
        os.makedirs(self.metadata.eval_output_dir, exist_ok=True)

        # Resolve and persist the egress policy before writing metadata.json.
        # Resolution must happen here (not in prepare_workspace) because
        # metadata.json is written below and prepare_workspace runs much later.
        from benchmarks.utils.workspace_network import resolve_network_policy
        from openhands.workspace.docker.nftables_renderer import (
            policy_digest,
            render_rules,
        )

        policy = resolve_network_policy(self.metadata.workspace_type)
        self.metadata.network_mode = policy.mode
        self.metadata.network_policy_digest = (
            policy_digest(render_rules(policy)) if policy.requires_sidecar else None
        )

        # Save metadata to JSON file
        metadata_file = os.path.join(self.metadata.eval_output_dir, "metadata.json")
        with open(metadata_file, "w", encoding="utf-8") as f:
            f.write(self.metadata.model_dump_json(indent=2))
        logger.info(f"Saved metadata to {metadata_file}")

        # A previous run killed by SIGKILL or a host failure cannot have run
        # cleanup, so reclaim its leftovers before this run starts. Never let
        # a reconciliation problem prevent the evaluation from starting.
        try:
            from openhands.workspace.docker.egress_runtime import reconcile_orphans

            reclaimed = reconcile_orphans()
            if reclaimed:
                logger.info(
                    "Reclaimed %d orphaned egress workspace(s): %s",
                    len(reclaimed),
                    ", ".join(reclaimed),
                )
        except Exception as exc:  # noqa: BLE001 - never block startup
            logger.warning("Orphan reconciliation skipped: %s", exc)

    @property
    def output_path(self) -> str:
        return os.path.join(self.metadata.eval_output_dir, OUTPUT_FILENAME)

    def _get_completed_instances(self) -> set[EvalInstanceID]:
        """Return the set of completed instance IDs."""
        completed_instances: set[EvalInstanceID] = set()
        if os.path.exists(self.output_path):
            with open(self.output_path, "r", encoding="utf-8") as f:
                for line in f:
                    out = json.loads(line)
                    completed_instances.add(out["instance_id"])
            logger.info(
                f"Found {len(completed_instances)} completed instances "
                f"in {self.output_path}"
            )
        return completed_instances

    @abstractmethod
    def prepare_instances(self) -> List[EvalInstance]:
        """Return the list of instances to evaluate."""
        raise NotImplementedError

    @abstractmethod
    def prepare_workspace(
        self,
        instance: EvalInstance,
        resource_factor: int = 1,
        forward_env: list[str] | None = None,
    ) -> RemoteWorkspace:
        """Create and return a context-managed Workspace for the given instance.

        Args:
            instance: The evaluation instance to prepare workspace for.
            resource_factor: Resource factor for runtime allocation (default: 1).
            forward_env: Environment variables to forward into the workspace.
        """
        raise NotImplementedError

    @abstractmethod
    def evaluate_instance(
        self, instance: EvalInstance, workspace: RemoteWorkspace
    ) -> EvalOutput:
        """Run evaluation for a single instance in the provided workspace."""
        raise NotImplementedError

    def _create_error_output(
        self, instance: EvalInstance, error: Exception, retry_count: int
    ) -> EvalOutput:
        """Create an EvalOutput object for a failed instance."""
        return EvalOutput(
            instance_id=instance.id,
            test_result={},
            instruction=None,
            error=(
                f"Instance failed after {retry_count} retries. Last error: {str(error)}"
            )[:200],
            history=[],
            instance=instance.data,
        )

    def _capture_conversation_archive(
        self,
        workspace: RemoteWorkspace,
        instance: EvalInstance,
    ) -> None:
        """Capture conversation trajectory from the remote runtime.

        Persists the /workspace/conversations directory from the remote runtime
        to a per-instance tar.gz file in the evaluation output directory.

        This provides a complete record of the agent's conversation history,
        which is valuable for debugging, analysis, and reproducibility.

        Args:
            workspace: The remote workspace to capture from
            instance: The evaluation instance being processed
        """
        try:
            # Build the archive inside the container, then download it via the
            # dedicated file-download endpoint. Piping a large base64 blob back
            # through execute_command truncates/corrupts it: the remote bash
            # search API caps results at 100 BashOutput events with no
            # pagination, so big archives lose their tail and fail to decode
            # ("Incorrect padding"). file_download streams the full file over
            # HTTP instead.
            remote_tar_path = "/tmp/conversations.tar.gz"
            tar_cmd = workspace.execute_command(
                "cd / && "
                "if [ -d workspace/conversations ]; then "
                f"tar -czf {remote_tar_path} workspace/conversations; "
                "else exit 3; fi"
            )

            if tar_cmd.exit_code == 3:
                logger.debug(
                    "[child] No conversation archive for %s (directory not found)",
                    instance.id,
                )
                return

            if tar_cmd.exit_code != 0:
                logger.warning(
                    "[child] Failed to build conversation archive for %s "
                    "(exit_code=%s): %s",
                    instance.id,
                    tar_cmd.exit_code,
                    tar_cmd.stderr,
                )
                return

            # Save to instance-specific file to support parallel execution
            conversations_dir = Path(self.metadata.eval_output_dir) / "conversations"
            conversations_dir.mkdir(parents=True, exist_ok=True)
            conv_tar_path = conversations_dir / f"{instance.id}.tar.gz"

            result = workspace.file_download(remote_tar_path, conv_tar_path)
            if result.success:
                logger.info(
                    "[child] Saved conversation archive for %s to %s",
                    instance.id,
                    conv_tar_path,
                )
            else:
                logger.warning(
                    "[child] Failed to download conversation archive for %s: %s",
                    instance.id,
                    result.error,
                )
        except Exception as e:
            logger.warning(
                "[child] Failed to capture conversation trajectory for %s: %s",
                instance.id,
                e,
            )

    # --- Runner ---
    def run(
        self,
        *,
        on_result: Optional[OnResult] = None,
    ) -> List[EvalOutput]:
        """
        Run evaluation with iterative mode support.

        If max_attempts > 1, will retry failed instances multiple times.
        If max_attempts == 1, will run once without retries.
        """
        logger.info("Starting evaluation (process pool)")
        logger.info("metadata=%s", self.metadata)
        logger.info("workers=%d", self.num_workers)
        logger.info("max_attempts=%d", self.metadata.max_attempts)

        # Use iterative mode for all cases
        return self._run_iterative_mode(on_result=on_result)

    def _get_instances_for_attempt(
        self,
        attempt: int,
        all_instances: List[EvalInstance],
        critic: CriticBase,
    ) -> List[EvalInstance]:
        """
        Determine which instances need processing for a specific attempt.

        This method handles all resume scenarios naturally without special cases:
        - New instances: Not completed in attempt 1 yet → include them
        - Resume: Already completed in this attempt → exclude them
        - Expansion: Just more instances not in attempt 1 yet → include them

        Args:
            attempt: The attempt number (1-indexed)
            all_instances: All instances in the dataset
            critic: The critic to use for determining failures

        Returns:
            List of instances that need processing for this attempt
        """
        attempt_file = os.path.join(
            self.metadata.eval_output_dir,
            f"output.critic_attempt_{attempt}.jsonl",
        )
        completed_in_attempt = get_completed_instances(attempt_file)

        if attempt == 1:
            # Attempt 1: Process everything not yet completed in attempt 1
            return [
                inst for inst in all_instances if inst.id not in completed_in_attempt
            ]
        else:
            # Attempt N: Process what failed in N-1 and isn't completed in N
            prev_file = os.path.join(
                self.metadata.eval_output_dir,
                f"output.critic_attempt_{attempt - 1}.jsonl",
            )
            if not os.path.exists(prev_file):
                return []

            failed_in_prev = get_failed_instances(prev_file, critic)
            return [
                inst
                for inst in all_instances
                if inst.id in failed_in_prev and inst.id not in completed_in_attempt
            ]

    def _run_iterative_mode(
        self,
        *,
        on_result: Optional[OnResult] = None,
    ) -> List[EvalOutput]:
        """Run evaluation with support for single or multiple attempts."""
        all_instances = self.prepare_instances()

        # Initialize Laminar
        LaminarService.get().initialize()

        # Create Laminar evaluation
        now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.metadata.lmnr = LaminarEvalMetadata(
            eval_id=LaminarService.get().create_evaluation(
                name=f"{self.metadata.dataset} {self.metadata.dataset_split} {now}",
                group_name=f"{self.metadata.dataset} {self.metadata.dataset_split}",
                metadata=self.metadata.model_dump(mode="json"),
            )
        )

        total_instances = len(all_instances)
        logger.info("prepared %d instances for evaluation", total_instances)

        if total_instances == 0:
            logger.warning("No instances to process.")
            return []

        critic = self.metadata.critic
        all_outputs: List[EvalOutput] = []

        for attempt in range(1, self.metadata.max_attempts + 1):
            self.current_attempt = attempt
            logger.info(f"Starting attempt {attempt}/{self.metadata.max_attempts}")

            instances_to_process = self._get_instances_for_attempt(
                attempt, all_instances, critic
            )

            logger.info(f"Processing {len(instances_to_process)} instances")

            if not instances_to_process:
                logger.info("No instances to process, skipping to next attempt")
                continue

            # Adjust temperature for retries (deterministic -> non-deterministic)
            original_temperature = self.metadata.llm.temperature
            if attempt > 1 and original_temperature == 0.0:
                logger.info("Adjusting temperature from 0.0 to 0.1 for retry attempt")
                self.metadata.llm.temperature = 0.1

            # Create attempt-specific output callback
            attempt_outputs: List[EvalOutput] = []

            def attempt_on_result(instance: EvalInstance, out: EvalOutput) -> None:
                attempt_outputs.append(out)
                # Write to attempt-specific file
                attempt_file = os.path.join(
                    self.metadata.eval_output_dir,
                    f"output.critic_attempt_{attempt}.jsonl",
                )
                try:
                    with open(attempt_file, "a") as f:
                        f.write(out.model_dump_json() + "\n")
                except Exception as e:
                    logger.warning(
                        f"Failed to write to attempt file {attempt_file}: {e}"
                    )

                # Call original callback if provided
                if on_result:
                    try:
                        on_result(instance, out)
                    except Exception as cb_err:
                        logger.warning("on_result callback failed: %s", cb_err)

            # Run evaluation for this attempt
            pool = ProcessPoolExecutor(max_workers=self.num_workers)
            futures = []
            try:
                futures = []
                lmnr_datapoints: dict[str, UUID] = dict()
                for index, inst in enumerate(instances_to_process):
                    datapoint_id, lmnr_span_ctx = (
                        LaminarService.get().create_evaluation_datapoint(
                            self.metadata.lmnr.eval_id,
                            inst.id,
                            self.metadata.model_dump(mode="json"),
                            index,
                        )
                    )
                    if datapoint_id is not None:
                        lmnr_datapoints[inst.id] = datapoint_id

                    futures.append(
                        pool.submit(self._process_one_mp, inst, lmnr_span_ctx, attempt)
                    )

                for fut in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc=f"Attempt {attempt}",
                    leave=False,
                ):
                    try:
                        instance, out = fut.result()

                        # Add Laminar metadata to EvalOutput so we can use it in the evaluation process
                        if out.metadata is None:
                            out.metadata = self.metadata.model_copy(deep=True)
                        out.metadata.lmnr = LaminarEvalMetadata(
                            eval_id=self.metadata.lmnr.eval_id,
                            datapoint_id=lmnr_datapoints.get(instance.id, None),
                        )

                        attempt_on_result(instance, out)
                    except Exception as e:
                        logger.error(
                            f"Unexpected error from worker process: {str(e)[:50]}",
                            exc_info=True,
                            stack_info=True,
                        )

                # Normal completion - shutdown gracefully
                pool.shutdown(wait=True)
            except KeyboardInterrupt:
                logger.warning("KeyboardInterrupt received, shutting down workers...")
                self._cleanup_pool(pool, futures, wait=False)
                logger.info("All workers terminated")
                raise
            except Exception:
                self._cleanup_pool(pool, futures, wait=False)
                raise

            # Restore original temperature
            if attempt > 1 and original_temperature == 0.0:
                self.metadata.llm.temperature = original_temperature

            logger.info(
                f"Attempt {attempt} complete: "
                f"{len(attempt_outputs)} instances processed"
            )
            all_outputs.extend(attempt_outputs)

        # Aggregate results from all attempts
        logger.info("Aggregating results from all attempts")
        aggregate_results(
            output_dir=self.metadata.eval_output_dir,
            max_attempts=self.metadata.max_attempts,
            critic=self.metadata.critic,
            final_output_file="output.jsonl",
        )

        logger.info(
            f"Evaluation complete: {total_instances} total instances, "
            f"{self.metadata.max_attempts} max attempts"
        )
        return all_outputs

    def _cleanup_pool(
        self,
        pool: ProcessPoolExecutor,
        futures: list,
        wait: bool = False,
        grace_seconds: float | None = None,
    ) -> None:
        """Clean up pool by canceling futures, terminating workers, and shutting down.

        Args:
            pool: The ProcessPoolExecutor to clean up
            futures: List of futures to cancel
            wait: Whether to wait for workers to finish (True) or terminate immediately (False)
            grace_seconds: Seconds to wait for workers to exit after SIGTERM
                before SIGKILL. When None (the default) the value is read from
                the ``OH_SHUTDOWN_GRACE_SECONDS`` environment variable, a
                host-operator setting, falling back to 30.0s; an explicit
                argument always wins over the environment. The value must
                comfortably exceed the container stops a worker performs
                sequentially in its cleanup ``finally``
                (``workspace.__exit__``): each Docker stop uses a 10s stop
                timeout, and normal cleanup stops the main workspace container
                and then the egress sidecar, so a short window risks SIGKILL
                landing mid-cleanup and orphaning Docker resources. 30.0s
                covers both stops plus margin. Note that forked workers inherit
                non-daemon Laminar SDK threads that keep the process alive past
                the end of its own work, so some workers will still need the
                SIGKILL at the deadline: the grace period protects cleanup, it
                does not guarantee a clean exit.
        """
        if grace_seconds is None:
            grace_seconds = resolve_shutdown_grace_seconds()
        logger.info("Worker shutdown grace period: %.1fs", grace_seconds)

        # Cancel all pending futures
        for fut in futures:
            fut.cancel()

        # Forcefully terminate all worker processes if not waiting
        if not wait and hasattr(pool, "_processes") and pool._processes:
            processes = list(pool._processes.values())

            # Shut down the executor first so the management thread stops
            # scheduling new futures to workers that are about to be
            # interrupted.  cancel_futures=True drains the pending call
            # queue; workers that just finished a KBI exception will receive
            # a poison pill instead of a fresh work item.
            pool.shutdown(wait=False, cancel_futures=True)

            # SIGTERM: gives each worker a chance to run its cleanup finally
            # block (workspace.__exit__) before we SIGKILL.
            for process in processes:
                try:
                    process.terminate()
                except Exception:
                    pass

            # Wait for workers to exit gracefully before escalating
            deadline = time.time() + grace_seconds
            while time.time() < deadline:
                if not any(p.is_alive() for p in processes):
                    break
                time.sleep(0.1)

            # SIGKILL any stragglers that survived the grace period
            for process in processes:
                try:
                    if process.is_alive():
                        logger.warning(
                            "Worker %s did not exit within %.1fs; sending SIGKILL",
                            getattr(process, "pid", "?"),
                            grace_seconds,
                        )
                        process.kill()
                except Exception:
                    pass
        else:
            pool.shutdown(wait=wait, cancel_futures=True)

    def _calculate_resource_factor(self, runtime_failure_count: int) -> int:
        """Calculate the resource factor based on runtime failure count.

        Uses exponential backoff: base_factor * 2^runtime_failure_count
        Capped at max_resource_factor from metadata.

        Args:
            runtime_failure_count: Number of runtime failures encountered so far.

        Returns:
            The resource factor to use for this attempt.
        """
        if runtime_failure_count <= 0:
            return self.metadata.base_resource_factor

        factor = self.metadata.base_resource_factor * (2**runtime_failure_count)
        return min(factor, self.metadata.max_resource_factor)

    # --- Worker-side method (executed in child processes) ---------------------------
    def _process_one_mp(
        self, instance: EvalInstance, eval_span_ctx: str | None, critic_attempt: int
    ) -> Tuple[EvalInstance, EvalOutput]:
        """Execute one instance in a child process with retry logic.

        - Creates workspace in the *child* process
        - Handles retries within the worker process
        - Tracks runtime failures and increases resource_factor exponentially
        - Ensures proper context-managed cleanup
        - Returns (instance, output) so the parent can stream results
        """
        # Convert SIGTERM/SIGINT to KeyboardInterrupt so the finally block that
        # calls workspace.__exit__ runs when ProcessPoolExecutor terminates us.
        install_worker_signal_handlers()

        # Set up instance-specific logging
        log_dir = os.path.join(self.metadata.eval_output_dir, "logs")
        reset_logger_for_multiprocessing(log_dir, instance.id)

        # Get log file path for stdout/stderr redirection
        log_file = os.path.join(log_dir, f"instance_{instance.id}.output.log")

        # Redirect stdout/stderr to capture all output (SDK visualizations, etc.)
        with redirect_stdout_stderr(log_file):
            logger.info("[child] start id=%s", instance.id)

            retry_count = 0
            runtime_failure_count = 0
            last_error = None
            max_retries = self.metadata.max_retries
            runtime_runs: list[RemoteRuntimeAllocation] = []

            while retry_count <= max_retries:
                workspace = None

                # Start Laminar execution span and inject context into os.environ so workspace can pick it up
                # Escape the serialized context to safely pass as a cli argument
                lmnr_span = Laminar.start_active_span(
                    "Execution",
                    span_type="EXECUTOR",  # type: ignore
                    parent_span_context=Laminar.deserialize_span_context(eval_span_ctx)
                    if eval_span_ctx
                    else None,
                )
                exec_span_ctx = json.dumps(Laminar.serialize_span_context(lmnr_span))
                os.environ["LMNR_SPAN_CONTEXT"] = exec_span_ctx or ""

                try:
                    # Fresh routing key for this rollout attempt (headers are
                    # applied to the LLM before any adapter manages requests).
                    routing_key = self._begin_rollout_routing()
                    if routing_key is not None:
                        logger.debug(
                            "[child] routing key id=%s attempt=%d retry=%d key=%s",
                            instance.id,
                            critic_attempt,
                            retry_count + 1,
                            routing_key,
                        )

                    # Calculate resource factor based on runtime failures
                    resource_factor = self._calculate_resource_factor(
                        runtime_failure_count
                    )
                    if runtime_failure_count > 0:
                        logger.warning(
                            f"[child] Instance {instance.id}: "
                            f"attempt {retry_count + 1}/{max_retries + 1}, "
                            f"runtime_failure_count={runtime_failure_count}, "
                            f"resource_factor={resource_factor}"
                        )

                    workspace = self.prepare_workspace(
                        instance,
                        resource_factor=resource_factor,
                        forward_env=LMNR_ENV_VARS,
                    )

                    # Record runtime/pod mapping only for remote runtimes
                    if isinstance(workspace, APIRemoteWorkspace):
                        retry_number = retry_count + 1  # 1-indexed for readability
                        runtime_run = RemoteRuntimeAllocation(
                            runtime_id=getattr(workspace, "_runtime_id", None),
                            session_id=getattr(workspace, "session_id", None),
                            runtime_url=getattr(workspace, "_runtime_url", None),
                            resource_factor=resource_factor,
                            critic_attempt=critic_attempt,
                            retry=retry_number,
                            started_at=datetime.now(timezone.utc),
                        )
                        runtime_runs.append(runtime_run)
                        logger.info(
                            "[child] runtime allocated instance=%s attempt=%d retry=%d workspace=%s runtime_id=%s session_id=%s resource_factor=%s",
                            instance.id,
                            critic_attempt,
                            retry_number,
                            workspace.__class__.__name__,
                            runtime_run.runtime_id,
                            runtime_run.session_id,
                            runtime_run.resource_factor,
                        )
                    out = self.evaluate_instance(instance, workspace)
                    if runtime_runs:
                        out.runtime_runs = runtime_runs
                    logger.info("[child] done id=%s", instance.id)
                    return instance, out
                except Exception as e:
                    last_error = e
                    retry_count += 1
                    lmnr_span.record_exception(e)

                    # Log structured runtime allocation/init failures so we can trace instance -> runtime/pod
                    runtime_id = (
                        getattr(workspace, "_runtime_id", None) if workspace else None
                    )
                    session_id = (
                        getattr(workspace, "session_id", None) if workspace else None
                    )
                    if isinstance(workspace, APIRemoteWorkspace) or (
                        "Runtime not yet ready" in str(e)
                    ):
                        logger.warning(
                            "[child] runtime init failure instance=%s attempt=%d retry=%d runtime_id=%s session_id=%s error=%s",
                            instance.id,
                            critic_attempt,
                            retry_count,
                            runtime_id,
                            session_id,
                            str(e),
                        )

                    # TODO(#277): add an exception classifier to decide when to bump resources
                    runtime_failure_count += 1
                    logger.warning(
                        f"[child] Instance {instance.id}: runtime_failure_count="
                        f"{runtime_failure_count}"
                    )

                    if retry_count <= max_retries:
                        logger.warning(
                            f"[child] Instance {instance.id} failed "
                            f"(attempt {retry_count}/{max_retries}): "
                            f"{str(e)}"
                        )
                    else:
                        logger.error(
                            f"[child] Instance {instance.id} failed after "
                            f"{max_retries} retries. Last error: {str(e)}",
                            exc_info=True,
                        )
                        # Create error output for final failure
                        error_output = self._create_error_output(
                            instance, last_error, max_retries
                        )
                        if runtime_runs:
                            error_output.runtime_runs = runtime_runs
                        return instance, error_output
                finally:
                    # Ensure workspace cleanup happens regardless of success or failure
                    if workspace is not None:
                        try:
                            self._capture_conversation_archive(workspace, instance)
                        except Exception as archive_error:
                            logger.warning(
                                "[child] Failed to capture conversation archive for %s: %s",
                                instance.id,
                                archive_error,
                            )
                        try:
                            # Use the context manager protocol for cleanup
                            workspace.__exit__(None, None, None)
                            logger.debug(
                                "[child] cleaned up workspace for id=%s", instance.id
                            )
                        except Exception as cleanup_error:
                            logger.warning(
                                f"[child] Failed to cleanup workspace for {instance.id}: "
                                f"{str(cleanup_error)[:50]}"
                            )
                    lmnr_span.end()

            # This should never be reached, but added for type safety
            error_output = self._create_error_output(
                instance, Exception("Unexpected error: no attempts made"), max_retries
            )
            if runtime_runs:
                error_output.runtime_runs = runtime_runs
            return instance, error_output


# ---------- Multiprocessing logging helper ---------------------------------------


def reset_logger_for_multiprocessing(log_dir: str, instance_id: str) -> None:
    """Reset the logger for multiprocessing with instance-specific logging.

    Save logs to a separate file for each instance, instead of trying to write to the
    same file/console from multiple processes. This provides:
    - One INFO line to console at start with tail hint
    - All subsequent logs go to instance-specific file
    - Only WARNING+ messages go to console after initial message

    Args:
        log_dir: Directory to store log files
        instance_id: Unique identifier for the instance being processed
    """
    import logging

    # Set up logger
    log_file = os.path.join(log_dir, f"instance_{instance_id}.log")
    output_log_file = os.path.join(log_dir, f"instance_{instance_id}.output.log")

    # Get root logger and remove all existing handlers
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    class ConversationEventFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:  # type: ignore[override]
            msg = record.getMessage()
            return msg in {"conversation_event", "conversation_event_metadata"}

    # Datadog/console handler for conversation events (bypasses stdout redirection)
    from pythonjsonlogger.json import JsonFormatter

    dd_handler = logging.StreamHandler(sys.__stdout__)
    dd_handler.setLevel(logging.INFO)
    dd_handler.addFilter(ConversationEventFilter())
    dd_handler.setFormatter(
        JsonFormatter(
            fmt="%(asctime)s %(levelname)s %(name)s %(message)s %(run_id)s %(instance_id)s %(attempt)s %(event_type)s %(event_size)s"
        )
    )
    root_logger.addHandler(dd_handler)

    # Create console handler for initial message
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(
        logging.Formatter(
            f"Instance {instance_id} - " + "%(asctime)s - %(levelname)s - %(message)s"
        )
    )
    root_logger.addHandler(console_handler)
    root_logger.setLevel(logging.DEBUG)

    # Print one INFO line with helpful hint
    root_logger.info(
        f"""
    === Evaluation Started (instance {instance_id}) ===
    View live output:
    • tail -f {log_file}          (logger)
    • tail -f {output_log_file}   (stdout/stderr)
    ===============================================
    """.strip()
    )

    # Now set console to WARNING+ only
    console_handler.setLevel(logging.WARNING)

    # Add file handler for detailed logs
    os.makedirs(log_dir, exist_ok=True)
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    )
    file_handler.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)


@contextmanager
def redirect_stdout_stderr(log_file_path: str):
    """Context manager to redirect stdout/stderr to a log file.

    This captures all print() statements, SDK visualizations, and any other
    output that goes to stdout/stderr.

    Args:
        log_file_path: Path to the log file where output should be redirected
    """
    # Save original stdout/stderr
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_file = None

    try:
        # Open log file in append mode with line buffering
        log_file = open(log_file_path, "a", buffering=1, encoding="utf-8")

        # Redirect stdout and stderr
        sys.stdout = log_file
        sys.stderr = log_file

        yield

    finally:
        # Restore original stdout/stderr
        sys.stdout = original_stdout
        sys.stderr = original_stderr

        # Close the log file if it was opened
        if log_file is not None and not log_file.closed:
            log_file.close()
