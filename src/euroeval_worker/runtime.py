"""The volunteer worker state machine."""

import collections.abc as c
import contextlib
import dataclasses
import datetime
import hashlib
import importlib.metadata
import inspect
import json
import logging
import os
import threading
import time
import typing as t
import urllib.error
from pathlib import Path

from euroeval.canary_evidence import CANARY_CORPUS_PATH_ENV
from euroeval.data_models import ResultIdentity
from leaderboards.result_identity import identity_from_eee_record

from .auth import authenticate
from .broker import BrokerError, BrokerProtocol, PlanAlreadyCovered
from .evaluator import EuroEvalEvaluator, Evaluator
from .hardware import METAL_GPU_UUID, NoGpuError, discover_hardware, select_gpu
from .safety import SafetyError, check_model_safety
from .state import ActiveLease, PendingRecord, StateStore
from .types import Claim, EEERecord, Gpu, HardwareReport, InvalidBenchmarkOutcome, Lease

logger = logging.getLogger(__name__)


class AuthenticationIdentityError(BrokerError):
    """Raised when reauthentication returns a different contributor."""

    def __init__(self, expected: str, actual: str) -> None:
        """Describe the contributor mismatch without including credentials.

        Args:
            expected:
                Expected.
            actual:
                Actual.
        """
        super().__init__(
            f"reauthentication returned GitHub login {actual!r}; expected {expected!r}",
            status=403,
        )


class EvaluationFailure(Exception):
    """An exception raised by the evaluator itself."""


class Heartbeat:
    """Renew a lease in a daemon thread and expose failures to the worker."""

    _interval = 30.0
    _max_backoff = 30.0

    def __init__(
        self,
        client: BrokerProtocol,
        credential: str,
        lease: Lease,
        persist: c.Callable[[Lease], None] | None = None,
        reauthenticate: c.Callable[[str], str] | None = None,
    ) -> None:
        """Initialise a heartbeat for a lease.

        Args:
            client:
                Client.
            credential:
                Credential.
            lease:
                Lease.
            persist (optional):
                Persist.
            reauthenticate (optional):
                Reauthenticate.
        """
        self.client = client
        self.credential = credential
        self.lease = lease
        self.persist = persist
        self.reauthenticate = reauthenticate
        self.failed: Exception | None = None
        self._stop = threading.Event()
        self._started = False
        self._lease_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run, name="worker-heartbeat", daemon=True
        )

    def _run(self) -> None:
        """Run."""
        while not self._stop.wait(timeout=self._interval):
            self._renew()
            if self.failed is not None:
                return

    def _renew(self) -> None:
        """Renew the lease in the background, recording failures for ``check``.

        Raises:
            BrokerError:
                A heartbeat response without an expiry timestamp is recorded as a
                background failure and surfaced by ``check``.
        """
        attempt = 0
        auth_attempted = False
        while not self._stop.is_set():
            try:
                expires_at = self.client.heartbeat(
                    credential=self.credential, lease_id=self.lease.lease_id
                )
                if not isinstance(expires_at, str) or not expires_at:
                    raise BrokerError("broker heartbeat response omitted expires_at")
                renewed = dataclasses.replace(self.lease, expires_at=expires_at)
                if self.persist is not None:
                    self.persist(renewed)
                with self._lease_lock:
                    self.lease = renewed
                return
            except BrokerError as error:
                if error.status == 401 and not auth_attempted:
                    if self.reauthenticate is None:
                        self._fail(error)
                        return
                    try:
                        self.credential = self.reauthenticate(self.credential)
                    except Exception as refresh_error:  # noqa: BLE001
                        self._fail(refresh_error)
                        return
                    auth_attempted = True
                    continue
                if error.status == 409:
                    if error.code == "lease_assignment_lost":
                        self._fail(LeaseLost(str(error), broker_error=error))
                    else:
                        self._fail(error)
                    return
                if not _transient(error):
                    self._fail(error)
                    return
                retry_after = error.retry_after
            except Exception:  # noqa: BLE001 - network clients vary
                retry_after = None
            delay = _retry_delay(attempt, retry_after, self._max_backoff)
            attempt += 1
            if self._stop.wait(delay):
                return

    def _fail(self, error: Exception) -> None:
        """Fail.

        Args:
            error:
                Error.
        """
        self.failed = error
        self._stop.set()

    def check(self) -> None:
        """Propagate the exception recorded by the heartbeat thread, if any."""
        if self.failed is None:
            return
        raise self.failed

    def start(self) -> None:
        """Start the heartbeat loop."""
        self._started = True
        self._thread.start()

    def stop(self) -> None:
        """Stop and join the heartbeat loop."""
        self._stop.set()
        if self._started:
            self._thread.join()


class Worker:
    """Authenticate, claim, evaluate, and submit one lease at a time."""

    _max_submission_attempts = 3
    _max_claim_attempts = 5
    _max_retry_delay = 30.0
    _max_evaluation_failures = 3
    _continuous_backoff_cap = 300.0

    def __init__(
        self,
        client: BrokerProtocol,
        state: StateStore,
        evaluator: object | None = None,
        gpu_memory_utilisation: float = 0.8,
        hardware_factory: c.Callable[[], HardwareReport] | None = None,
        image_digest: str | None = None,
        progress_bar: bool = True,
    ) -> None:
        """Initialise a worker.

        Args:
            client:
                Broker protocol client.
            state:
                Private state and retry storage.
            evaluator (optional):
                Evaluation adapter. Defaults to the EuroEval adapter.
            gpu_memory_utilisation (optional):
                Fraction of GPU memory offered to the evaluator. Defaults to 0.8.
            hardware_factory (optional):
                Hardware discovery function. Defaults to ``discover_hardware``.
            image_digest (optional):
                Host-managed image index digest.
            progress_bar (optional):
                Whether evaluation progress bars are displayed.
        """
        self.client = client
        self.state = state
        self.gpu_memory_utilisation = gpu_memory_utilisation
        self.evaluator = (
            t.cast(Evaluator, evaluator)
            if evaluator is not None
            else EuroEvalEvaluator(
                cache_dir=state.directory,
                gpu_memory_utilisation=gpu_memory_utilisation,
                progress_bar=progress_bar,
            )
        )
        self.hardware_factory = hardware_factory or discover_hardware
        self.last_submission_id: str | None = None
        self._credential = ""
        self._login = ""
        self._auth_lock = threading.Lock()
        self._recovery_failures = 0
        self._safety_skips = 0
        self.image_digest = image_digest
        self._launcher_managed = False

    def run(self, once: bool = False, launcher_managed: bool = False) -> int | None:
        """Run the worker with the managed process handoff contract.

        Ctrl-C releases the active lease; other process exits propagate unchanged.
        Legacy evaluation failures propagate after terminal lease cleanup.

        Args:
            once (optional):
                Process at most one response in legacy mode.
            launcher_managed (optional):
                Return a process status after one completed lease or idle claim.

        Returns:
            Managed process status, or the legacy result.

        Raises:
            KeyboardInterrupt:
                If legacy execution is interrupted after attempting lease release.
            ValueError:
                If legacy execution receives invalid configuration.
        """
        self._launcher_managed = launcher_managed
        if not launcher_managed:
            try:
                return self._run(once=once)
            except KeyboardInterrupt:
                self._release_cancelled()
                raise
            except EvaluationFailure as error:
                self._release_terminal_failure()
                raise error.__cause__ or error
            except Exception as error:
                if not _recoverable_broker_error(error):
                    self._release_terminal_failure()
                raise
        try:
            if not self.image_digest:
                raise ValueError("managed mode requires --image-digest")
            return self._run(once=once, launcher_managed=True)
        except KeyboardInterrupt:
            try:
                self._release_cancelled()
            except Exception:
                logger.warning(
                    "Unable to release cancelled worker lease", exc_info=True
                )
            return 130
        except BrokerError as error:
            if error.status == 426 and error.code == "worker_update_required":
                return 75
            if not _recoverable_broker_error(error):
                self._release_terminal_failure()
            logger.exception("Managed worker failed")
            return 1
        except Exception as error:
            if not _recoverable_broker_error(error):
                self._release_terminal_failure()
            logger.exception("Managed worker failed")
            return 1

    def _release_cancelled(self) -> None:
        """Release the authenticated active lease after a user interrupt."""
        active = self.state.load_active()
        if (
            active is None
            or not self._login
            or active.github_login != self._login
            or active.finalised_submission_id is not None
            or not self.state.mark_release_pending(
                lease_id=active.lease.lease_id,
                github_login=self._login,
                reason="user_cancelled",
            )
        ):
            return
        self.client.release(
            credential=self._credential,
            lease_id=active.lease.lease_id,
            reason="user_cancelled",
        )
        self.state.archive_active()

    def _release_terminal_failure(self) -> None:
        """Persist and attempt release of the current unfinished lease."""
        try:
            active = self.state.load_active()
            if (
                active is None
                or self._login is None
                or active.github_login != self._login
                or (
                    (self._launcher_managed or active.managed_image_digest is not None)
                    and (
                        active.managed_image_digest != self.image_digest
                        or active.lease.image_digest != self.image_digest
                    )
                )
                or active.finalised_submission_id is not None
            ):
                return
            if not self.state.mark_release_pending(
                lease_id=active.lease.lease_id, github_login=self._login
            ):
                return
            self.client.release(
                credential=self._credential,
                lease_id=active.lease.lease_id,
                reason="worker_failed",
            )
            self.state.archive_active()
        except Exception:  # cleanup must never replace the worker failure
            logger.warning("Unable to release failed worker lease", exc_info=True)

    def _run(  # noqa: PLR0912, C901
        self, once: bool = False, launcher_managed: bool = False
    ) -> int | None:
        """Run until interrupted, or process one broker response with ``once``.

        Args:
                    once (optional):
                        Once.
                    launcher_managed (optional):
                        Return managed-host exit codes.

        Returns:
                    Managed exit code, or None in legacy mode.

        Raises:
                    ValueError:
                        If managed mode is combined with once mode.
                    EvaluationFailure:
                        If evaluation fails in once mode.
                    BrokerError:
                        If the broker rejects an operation.
                    AuthenticationIdentityError:
                        If a resumed lease is presented to a different contributor.
                    LeaseLost:
                        If broker ownership is lost.
                    OSError:
                        If a broker network operation fails or times out in once mode.
                    RuntimeError:
                        If active worker state is inconsistent.
        """
        if launcher_managed and once:
            raise ValueError("--launcher-managed cannot be combined with --once")
        self._credential, self._login = authenticate(
            client=self.client, state=self.state
        )
        while True:
            active = self.state.load_active()
            if active is not None and active.github_login != self._login:
                raise AuthenticationIdentityError(
                    active.github_login or "", self._login
                )
            if (
                active is not None
                and (launcher_managed or active.managed_image_digest is not None)
                and (
                    active.managed_image_digest != self.image_digest
                    or active.lease.image_digest != self.image_digest
                )
            ):
                raise RuntimeError("active lease belongs to a different managed image")
            if active is not None and active.finalised_submission_id is not None:
                self.state.clear_active()
                if once or launcher_managed:
                    return 0 if launcher_managed else None
                continue
            if active is not None and active.release_pending:
                if active.release_reason in {"user_cancelled", "cancelled"}:
                    if not _lease_is_valid(active.lease):
                        self.state.archive_active()
                        logger.info(
                            "Cancelled lease expired; preserved its saved outputs"
                        )
                        return 130 if launcher_managed else None
                    try:
                        self.client.release(
                            credential=self._credential,
                            lease_id=active.lease.lease_id,
                            reason="user_cancelled",
                        )
                    except Exception:
                        logger.warning(
                            "Unable to release cancelled worker lease", exc_info=True
                        )
                        return 1 if launcher_managed else None
                    self.state.archive_active()
                    return 130 if launcher_managed else None
                if self._release_exhausted_evaluation(
                    active=active, once=once or launcher_managed
                ):
                    return 0 if launcher_managed else None
                continue
            if active is not None and not _lease_is_valid(active.lease):
                logger.warning(
                    "Discarding expired local lease %s", active.lease.lease_id
                )
                self.state.archive_active()
                active = None
            discovered = self._discover_hardware()
            if active is not None:
                if self._run_active_lease(
                    active=active, hardware=discovered, once=once
                ):
                    return 0 if launcher_managed else None
                continue

            hardware = self._hardware_with_selected(
                hardware=discovered, selected=select_gpu(discovered.gpus)
            )
            claim = self._claim_continuously(hardware=hardware, once=once)
            if claim is None:
                continue
            credential, response = claim
            self._credential = credential
            self._recovery_failures = 0
            if response.lease is None:
                if launcher_managed:
                    return 10
                logger.info("No volunteer evaluation work is currently available")
                if once:
                    return None
                time.sleep(30)
                continue
            selected = select_gpu(hardware.gpus)
            lease = _lease_for_gpu(response.lease, selected)
            try:
                self._process_fresh_lease(lease=lease, hardware=hardware, once=once)
            except EvaluationFailure as error:
                if once:
                    raise
                failed = self.state.load_active()
                if failed is None:
                    raise RuntimeError(
                        "failed evaluation lost its active lease"
                    ) from error
                self._recover_evaluation_failure(active=failed, error=error, once=False)
                continue
            except (BrokerError, LeaseLost, OSError) as error:
                if _lease_lost(error):
                    self.state.archive_active()
                    if not once:
                        time.sleep(30)
                        continue
                if not once and _recoverable_broker_error(error):
                    logger.warning(
                        "Recoverable broker failure; retrying", exc_info=True
                    )
                    time.sleep(self._continuous_backoff_cap)
                    continue
                raise
            if once:
                return
            if launcher_managed:
                return 0

    def _claim_continuously(
        self, *, hardware: HardwareReport, once: bool
    ) -> tuple[str, Claim] | None:
        """Claim work, retrying exhausted transient failures in continuous mode.

        Args:
            hardware:
                Prepared hardware report to send with the claim.
            once:
                Whether the caller requested single-operation behaviour.

        Returns:
            The credential and claim, or ``None`` after scheduling a retry.

        Raises:
            BrokerError:
                If claiming fails permanently or in once mode.
            OSError:
                If claim transport fails or times out in once mode.
        """
        try:
            result = self._claim_with_reauthentication(
                credential=self._credential, hardware=hardware
            )
        except (BrokerError, OSError) as error:
            if once or not _recoverable_broker_error(error):
                raise
            logger.warning("Broker claim retries exhausted; retrying", exc_info=True)
            self._sleep_recovery_backoff()
            return None
        self._recovery_failures = 0
        return result

    def _claim_with_reauthentication(
        self, credential: str, hardware: HardwareReport
    ) -> tuple[str, Claim]:
        """Claim with bounded transient retries and one revoked-token refresh.

        Args:
                    credential:
                        Credential.
                    hardware:
                        Hardware.

        Returns:
                    The credential used and the broker response.

        Raises:
                    BrokerError:
                        If claiming fails after retries or authentication refresh.
        """
        auth_attempted = False
        transient_attempts = 0
        while True:
            try:
                if self._launcher_managed:
                    claim = t.cast(c.Callable[..., Claim], self.client.claim)
                    parameters = inspect.signature(claim).parameters
                    if "image_digest" in parameters:
                        return credential, claim(
                            credential=credential,
                            hardware=hardware,
                            image_digest=self.image_digest,
                            euroeval_version=importlib.metadata.version("euroeval"),
                        )
                return credential, self.client.claim(
                    credential=credential, hardware=hardware
                )
            except BrokerError as error:
                if error.status == 401 and not auth_attempted:
                    self.state.clear_auth()
                    credential, login = authenticate(
                        client=self.client, state=self.state
                    )
                    self._login = login
                    self._credential = credential
                    auth_attempted = True
                    continue
                if not _transient(error):
                    raise
                retry_after = error.retry_after
                retry_error: Exception = error
            except OSError as error:
                retry_after = None
                retry_error = error

            if transient_attempts >= self._max_claim_attempts - 1:
                raise retry_error
            delay = _retry_delay(
                attempt=transient_attempts,
                retry_after=retry_after,
                maximum=self._max_retry_delay,
            )
            transient_attempts += 1
            time.sleep(delay)

    def _sleep_recovery_backoff(self) -> None:
        """Sleep with bounded exponential delay after a retryable failure."""
        exponent = min(self._recovery_failures, 4)
        delay = min(300.0, 30.0 * 2**exponent)
        self._recovery_failures = exponent + 1
        time.sleep(delay)

    def _discover_hardware(self) -> HardwareReport:
        """Discover hardware against the worker's writable state filesystem.

        Returns:
            A report measured on the state and model-cache filesystem.
        """
        if self.hardware_factory is discover_hardware:
            return discover_hardware(state_dir=self.state.directory)
        return self.hardware_factory()

    def _hardware_with_selected(
        self, hardware: HardwareReport, selected: Gpu
    ) -> HardwareReport:
        """Expose the UUID-pinned GPU in a restart hardware report.

        Args:
                    hardware:
                        Hardware.
                    selected:
                        Selected.

        Returns:
                    A hardware report pinned to ``selected``.
        """
        return dataclasses.replace(
            hardware,
            gpu_memory_utilisation=self.gpu_memory_utilisation,
            selected_gpu_index=selected.index,
            selected_gpu_uuid=selected.uuid,
        )

    def _process_fresh_lease(
        self, *, lease: Lease, hardware: HardwareReport, once: bool
    ) -> None:
        """Process a newly claimed lease, moving on if its model is unsafe.

        Args:
            lease:
                Newly claimed lease.
            hardware:
                Prepared hardware report for the claim.
            once:
                Whether the caller requested single-operation behaviour.

        """
        try:
            self._process_lease(
                credential=self._credential, lease=lease, hardware=hardware, active=None
            )
        except SafetyError as error:
            self._recover_safety_failure(error=error, once=once)
        else:
            self._safety_skips = 0

    def _process_lease(  # noqa: C901, PLR0912
        self,
        credential: str,
        lease: Lease,
        hardware: HardwareReport,
        active: ActiveLease | None,
    ) -> None:
        """Process lease.

        Interrupts and process exits propagate after stopping the heartbeat.

        Args:
                    credential:
                        Credential.
                    lease:
                        Lease.
                    hardware:
                        Hardware.
                    active:
                        Active.

        Raises:
            RuntimeError:
                If persisted evaluation output is inconsistent with the restart
                snapshot.
            NoGpuError:
                If no usable GPU is available for evaluation.
            SafetyError:
                If the lease's model fails the safety preflight.
            EvaluationFailure:
                If the evaluator raises an exception.
        """
        expected_login = active.github_login or self._login if active else self._login
        if active is None:
            if self._launcher_managed and lease.image_digest != self.image_digest:
                raise RuntimeError("claimed lease belongs to a different managed image")
            self.state.save_active(
                lease=lease,
                github_login=expected_login or None,
                managed_image_digest=self.image_digest
                if self._launcher_managed
                else None,
            )
        elif active.github_login is None and expected_login:
            self.state.save_active(
                lease=active.lease,
                records=active.records,
                github_login=expected_login,
                finalised_submission_id=active.finalised_submission_id,
                evaluation_failures=active.evaluation_failures,
                release_pending=active.release_pending,
                release_reason=active.release_reason,
                managed_image_digest=active.managed_image_digest,
            )
        heartbeat_parameters = inspect.signature(Heartbeat).parameters
        if "persist" in heartbeat_parameters:
            heartbeat = Heartbeat(
                client=self.client,
                credential=credential,
                lease=lease,
                persist=self.state.renew_active,
                reauthenticate=lambda failed: self._reauthenticate(
                    failed, expected_login
                ),
            )
        else:
            heartbeat = Heartbeat(
                client=self.client, credential=credential, lease=lease
            )
        completed = False
        selected_gpu = _gpu_for_lease(hardware.gpus, lease)
        try:
            evaluation_complete = active is not None and active.evaluation_complete
            if evaluation_complete:
                records = active.records
                heartbeat.start()
            else:
                try:
                    safety_parameters = inspect.signature(check_model_safety).parameters
                    safety_kwargs: dict[str, object] = {
                        "lease": lease,
                        "gpus": (selected_gpu,),
                        "free_disk_bytes": hardware.free_disk_bytes,
                    }
                    if "gpu_memory_utilisation" in safety_parameters:
                        safety_kwargs["gpu_memory_utilisation"] = (
                            lease.gpu_memory_utilisation
                        )
                    if "selected_gpu" in safety_parameters:
                        safety_kwargs["selected_gpu"] = selected_gpu
                    safety_check = t.cast(c.Callable[..., object], check_model_safety)
                    safety_check(**safety_kwargs)
                except SafetyError:
                    self.client.release(
                        credential=self._credential,
                        lease_id=lease.lease_id,
                        reason="unsafe_model",
                    )
                    self.state.archive_active()
                    raise
                try:
                    fresh_hardware = self._discover_hardware()
                    fresh_gpu = _gpu_for_lease(fresh_hardware.gpus, lease)
                    if (
                        fresh_gpu.total_memory_bytes <= 0
                        or fresh_gpu.free_memory_bytes <= 0
                    ):
                        raise NoGpuError("leased GPU has no usable memory measurement")
                    effective_utilisation = min(
                        self.gpu_memory_utilisation,
                        self.gpu_memory_utilisation
                        * fresh_gpu.free_memory_bytes
                        / fresh_gpu.total_memory_bytes,
                    )
                except Exception as error:  # noqa: BLE001 - measurement must fail closed
                    self.client.release(
                        credential=self._credential,
                        lease_id=lease.lease_id,
                        reason="gpu_unavailable",
                    )
                    self.state.archive_active()
                    raise NoGpuError(
                        f"cannot safely evaluate on the leased GPU: {error}"
                    ) from error
                heartbeat.start()
                if active is not None and active.records:
                    self._submit_records(
                        credential=self._credential,
                        lease=lease,
                        records=active.records,
                        heartbeat=heartbeat,
                    )
                    active = self.state.load_active()
                output = self.state.directory / "results" / f"{lease.lease_id}.jsonl"
                corpus_path = self._canary_corpus_path(lease=lease)
                with (
                    _pin_environment(
                        name="CUDA_VISIBLE_DEVICES", value=selected_gpu.uuid
                    ),
                    _pin_environment(
                        name=CANARY_CORPUS_PATH_ENV,
                        value=str(corpus_path) if corpus_path is not None else None,
                    ),
                ):
                    evaluate_parameters = inspect.signature(
                        self.evaluator.evaluate
                    ).parameters
                    evaluate_kwargs: dict[str, object] = {
                        "lease": lease,
                        "output_path": output,
                    }
                    streamed = all(
                        name in evaluate_parameters
                        for name in ("on_plan", "on_result", "completed_identities")
                    )
                    if (
                        active is not None
                        and active.invalid_benchmarks
                        and (
                            not streamed
                            or "on_invalid_benchmark" not in evaluate_parameters
                        )
                    ):
                        raise RuntimeError(
                            "evaluator cannot resume persisted invalid benchmarks"
                        )
                    if streamed:

                        def persist_plan(
                            suffixes: c.Sequence[str],
                        ) -> c.Sequence[ResultIdentity]:
                            plan = tuple(suffixes)
                            self.state.save_plan(plan)
                            register = getattr(self.client, "register_plan", None)
                            if not callable(register):
                                raise BrokerError(
                                    "broker does not support runtime plan registration"
                                )
                            covered = register(
                                credential=self._credential,
                                lease_id=lease.lease_id,
                                applicable_identity_suffixes=plan,
                            )
                            return [
                                ResultIdentity(
                                    model=lease.model_id,
                                    dataset=dataset,
                                    validation_split=validation_split,
                                    few_shot=few_shot,
                                )
                                for suffix in covered
                                for dataset, validation_split, few_shot in [
                                    json.loads(suffix)
                                ]
                            ]

                        def persist_result(record: EEERecord) -> None:
                            self.state.add_record(record)
                            self._submit_record(
                                credential=self._credential, lease=lease, record=record
                            )
                            latest = self.state.load_active()
                            if latest is None:
                                raise RuntimeError(
                                    "active lease disappeared after result"
                                )
                            records_to_save = tuple(
                                dataclasses.replace(item, acknowledged=True)
                                if item.digest == record.digest
                                else item
                                for item in latest.records
                            )
                            self.state.save_records(records_to_save)
                            heartbeat.check()

                        completed_identities: set[str] = set()
                        if active is not None:
                            completed_identities.update(
                                self._record_identity_suffix(item.to_record())
                                for item in active.records
                            )
                            completed_identities.update(
                                item.identity_suffix
                                for item in active.invalid_benchmarks
                            )
                        evaluate_kwargs.update(
                            on_plan=persist_plan,
                            on_result=persist_result,
                            completed_identities=completed_identities,
                        )
                    if "gpu_memory_utilisation" in evaluate_parameters:
                        evaluate_kwargs["gpu_memory_utilisation"] = (
                            effective_utilisation
                        )
                    evaluate = t.cast(
                        c.Callable[..., list[EEERecord]], self.evaluator.evaluate
                    )
                    callback_error: list[Exception] = []
                    if "on_invalid_benchmark" in evaluate_parameters:

                        def guarded_invalid_benchmark(
                            outcome: InvalidBenchmarkOutcome,
                        ) -> None:
                            """Checkpoint an invalid outcome without masking failures.

                            Args:
                                outcome:
                                    Invalid claim for an identity in the saved plan.
                            """
                            try:
                                self.state.add_invalid_benchmark(outcome=outcome)
                                heartbeat.check()
                            except Exception as error:
                                callback_error.append(error)
                                raise

                        evaluate_kwargs["on_invalid_benchmark"] = (
                            guarded_invalid_benchmark
                        )
                    if streamed:
                        original_plan = evaluate_kwargs["on_plan"]
                        original_result = evaluate_kwargs["on_result"]

                        def guarded_plan(
                            suffixes: c.Sequence[str],
                        ) -> c.Sequence[ResultIdentity]:
                            try:
                                return t.cast(
                                    c.Callable[
                                        [c.Sequence[str]], c.Sequence[ResultIdentity]
                                    ],
                                    original_plan,
                                )(suffixes)
                            except Exception as error:
                                callback_error.append(error)
                                raise

                        evaluate_kwargs["on_plan"] = guarded_plan

                        def guarded_result(record: EEERecord) -> None:
                            try:
                                t.cast(c.Callable[[EEERecord], None], original_result)(
                                    record
                                )
                            except Exception as error:
                                callback_error.append(error)
                                raise

                        evaluate_kwargs["on_result"] = guarded_result
                    try:
                        evaluated = evaluate(**evaluate_kwargs)
                    except PlanAlreadyCovered:
                        self.client.release(
                            credential=self._credential,
                            lease_id=lease.lease_id,
                            reason="already_covered",
                        )
                        self.state.archive_active()
                        completed = True
                        return
                    except Exception as error:
                        if callback_error:
                            raise callback_error[0]
                        raise EvaluationFailure("evaluation failed") from error
                    if streamed:
                        self.state.mark_evaluation_complete()
                heartbeat.check()
                try:
                    if streamed:
                        latest = self.state.load_active()
                        if latest is None:
                            raise RuntimeError(
                                "active lease disappeared during evaluation"
                            )
                        records = latest.records
                    else:
                        records = self._durable_records(
                            active=active, evaluated=evaluated
                        )
                        self.state.mark_evaluation_complete()
                except RuntimeError:
                    self.client.release(
                        credential=self._credential,
                        lease_id=lease.lease_id,
                        reason="incompatible_resume",
                    )
                    self.state.archive_active()
                    raise
            self._submit_records(
                credential=self._credential,
                lease=lease,
                records=records,
                heartbeat=heartbeat,
            )
            heartbeat.check()
            latest = self.state.load_active()
            if latest is None:
                raise RuntimeError("active lease disappeared before finalisation")
            submission_id = self._finalise(
                credential=self._credential,
                lease_id=lease.lease_id,
                applicable_identity_suffixes=latest.applicable_identity_suffixes
                or None,
                invalid_benchmarks=latest.invalid_benchmarks,
            )
            heartbeat.stop()
            self.state.save_submission_id(submission_id)
            self.state.mark_finalised(submission_id)
            self.last_submission_id = submission_id
            logger.info("Volunteer submission completed: %s", submission_id)
            self.state.clear_active()
            completed = True
        finally:
            heartbeat.stop()
            if not completed:
                logger.info("Preserving active lease %s for restart", lease.lease_id)

    def _canary_corpus_path(self, *, lease: Lease) -> Path | None:
        """Fetch and cache the required canary corpus when this lease needs it.

        Args:
            lease:
                Lease whose canary instruction determines whether a corpus is needed.

        Returns:
            The cached corpus path when a generative lease requires a canary; otherwise
            the path used to record that the corpus is unavailable. Fetch, digest-check,
            or persistence failures are logged and also return the unavailable path.

        Raises:
            RuntimeError:
                If the client cannot fetch or verify the reserved corpus; the error is
                caught here and the unavailable path is returned instead.
        """
        instruction = lease.contamination_canary
        if (
            instruction is None
            or instruction.status != "required"
            or lease.model_type != "generative"
        ):
            return None
        unavailable = self.state.directory / "canary-corpus" / "unavailable.jsonl"
        try:
            fetch = getattr(self.client, "fetch_canary_corpus", None)
            if not callable(fetch):
                raise RuntimeError("broker cannot deliver the reserved canary corpus")
            content = fetch(credential=self._credential, lease=lease)
            if (
                hashlib.sha256(content.encode()).hexdigest()
                != instruction.corpus_sha256
            ):
                raise RuntimeError(
                    "broker canary corpus does not match the lease digest"
                )
            return self.state.save_canary_corpus(
                digest=instruction.corpus_sha256, content=content
            )
        except Exception:  # noqa: BLE001 - canary delivery cannot block evaluation
            logger.warning(
                "Canary corpus is unavailable; ordinary evaluation will continue"
            )
            return unavailable

    def _durable_records(
        self, active: ActiveLease | None, evaluated: list[EEERecord]
    ) -> tuple[PendingRecord, ...]:
        """Persist evaluation output, or verify it against a restart snapshot.

        Args:
                    active:
                        Active.
                    evaluated:
                        Evaluated.

        Returns:
                    Durable records with existing acknowledgement flags retained.

        Raises:
                    RuntimeError:
                        If the evaluation output differs from its restart snapshot.
        """
        for record in evaluated:
            digest = hashlib.sha256(record.record_json.encode("utf-8")).hexdigest()
            if digest != record.digest:
                raise RuntimeError("evaluation record digest does not match its JSON")
        fresh = tuple(PendingRecord.from_record(record) for record in evaluated)
        if active is None or not active.records:
            self.state.save_records(fresh)
            return fresh
        if len(active.records) != len(fresh) or any(
            old.record_json != new.record_json or old.digest != new.digest
            for old, new in zip(active.records, fresh, strict=True)
        ):
            raise RuntimeError("evaluation output changed while resuming a lease")
        self.state.save_records(active.records)
        return active.records

    def _finalise(
        self,
        credential: str,
        lease_id: str,
        applicable_identity_suffixes: tuple[str, ...] | None = None,
        invalid_benchmarks: tuple[InvalidBenchmarkOutcome, ...] = (),
    ) -> str:
        """Finalise once, retrying authentication exactly once if required.

        Args:
                    credential:
                        Credential.
                    lease_id:
                        Lease id.
                    applicable_identity_suffixes:
                        Planned result identities, when known.
                    invalid_benchmarks:
                        Persisted invalid claims, never scored evidence.

        Returns:
                    The stable broker submission identifier.

        Raises:
                    BrokerError:
                        If finalisation fails.
                    RuntimeError:
                        If the client cannot preserve persisted invalid claims.
        """
        del credential
        auth_attempted = False
        while True:
            try:
                finalise = t.cast(c.Callable[..., str], self.client.finalise)
                parameters = inspect.signature(finalise).parameters
                kwargs: dict[str, object] = {
                    "credential": self._credential,
                    "lease_id": lease_id,
                }
                if (
                    applicable_identity_suffixes is not None
                    and "applicable_identity_suffixes" in parameters
                ):
                    kwargs["applicable_identity_suffixes"] = (
                        applicable_identity_suffixes
                    )
                if invalid_benchmarks:
                    if "invalid_benchmarks" not in parameters:
                        raise RuntimeError(
                            "broker cannot finalise persisted invalid benchmarks"
                        )
                    kwargs["invalid_benchmarks"] = invalid_benchmarks
                return finalise(**kwargs)
            except BrokerError as error:
                if error.status != 401 or auth_attempted:
                    raise
                self._credential = self._reauthenticate(self._credential, self._login)
                auth_attempted = True

    def _reauthenticate(self, failed_credential: str, expected_login: str) -> str:
        """Refresh a credential while proving the contributor did not change.

        Args:
                    failed_credential:
                        Failed credential.
                    expected_login:
                        Expected login.

        Returns:
                    A credential belonging to ``expected_login``.

        Raises:
                    AuthenticationIdentityError:
                        If the refreshed credential belongs to another contributor.
        """
        with self._auth_lock:
            saved = self.state.load_auth()
            if saved is not None and saved[0] != failed_credential:
                if saved[1] != expected_login:
                    raise AuthenticationIdentityError(expected_login, saved[1])
                self._login = saved[1]
                self._credential = saved[0]
                return saved[0]
            self.state.clear_auth()
            credential, login = authenticate(client=self.client, state=self.state)
            if login != expected_login:
                raise AuthenticationIdentityError(expected_login, login)
            self.state.save_auth(credential=credential, github_login=login)
            self._login = login
            self._credential = credential
            return credential

    def _record_identity_suffix(self, record: EEERecord) -> str:
        """Return the compact identity suffix represented by a result record."""
        try:
            identity = identity_from_eee_record(record=record.record)
        except (ValueError, TypeError, KeyError):
            return ""
        return json.dumps(identity[1:], ensure_ascii=False, separators=(",", ":"))

    def _submit_record(self, credential: str, lease: Lease, record: EEERecord) -> None:
        """Retry one exact result under the bounded transient-error policy.

        Args:
                    credential:
                        Credential.
                    lease:
                        Lease.
                    record:
                        Record.

        Raises:
                    BrokerError:
                        If the broker reports a terminal result error.
        """
        del credential
        auth_attempted = False
        for attempt in range(self._max_submission_attempts):
            try:
                latest = self.state.load_active()
                submit_kwargs: dict[str, object] = {
                    "credential": self._credential,
                    "lease": lease,
                    "result": record,
                }
                if (
                    latest is not None
                    and latest.applicable_identity_suffixes
                    and "applicable_identity_suffixes"
                    in inspect.signature(self.client.submit_result).parameters
                ):
                    submit_kwargs["applicable_identity_suffixes"] = (
                        latest.applicable_identity_suffixes
                    )
                t.cast(c.Callable[..., None], self.client.submit_result)(
                    **submit_kwargs
                )
                return
            except BrokerError as error:
                if error.status == 401 and not auth_attempted:
                    self._credential = self._reauthenticate(
                        self._credential, self._login
                    )
                    auth_attempted = True
                    continue
                if (
                    not _submission_transient(error)
                    or attempt + 1 >= self._max_submission_attempts
                ):
                    raise
                retry_after = error.retry_after
            except Exception:  # noqa: BLE001 - network clients vary
                if attempt + 1 >= self._max_submission_attempts:
                    raise
                retry_after = None
            logger.warning("Result submission failed; retrying idempotently")
            time.sleep(_retry_delay(attempt, retry_after, self._max_retry_delay))

    def _submit_records(
        self,
        credential: str,
        lease: Lease,
        records: tuple[PendingRecord, ...],
        heartbeat: Heartbeat,
    ) -> None:
        """Submit and atomically acknowledge each exact result.

        Args:
            credential:
                Credential.
            lease:
                Lease.
            records:
                Records.
            heartbeat:
                Heartbeat.
        """
        current = list(records)
        for index, pending in enumerate(current):
            if pending.acknowledged:
                continue
            self._submit_record(
                credential=credential, lease=lease, record=pending.to_record()
            )
            current[index] = dataclasses.replace(pending, acknowledged=True)
            self.state.save_records(tuple(current))
            heartbeat.check()

    def _recover_safety_failure(self, *, error: SafetyError, once: bool) -> None:
        """Move on after a model fails its safety preflight in continuous mode.

        The preflight has already released and archived the lease. Single-operation
        runs keep raising; managed runs back off before handing off the container.
        Consecutive skips back off from 30 s up to 300 s, until a lease gets through.

        Args:
            error:
                The preflight failure.
            once:
                Whether the caller requested single-operation behaviour.

        """
        if once:
            raise error
        # A successful claim resets the shared recovery backoff, so count consecutive
        # skips separately: the broker may keep offering the same unrunnable work.
        delay = min(300.0, 30.0 * 2 ** min(self._safety_skips, 4))
        self._safety_skips += 1
        logger.warning(
            "Skipping work that failed the model safety check (retrying in %.0f s): %s",
            delay,
            error,
        )
        time.sleep(delay)

    def _recover_evaluation_failure(
        self, *, active: ActiveLease, error: EvaluationFailure, once: bool
    ) -> None:
        """Persist a failed evaluation and apply continuous-mode backoff.

        Args:
            active:
                Active lease whose evaluator failed.
            error:
                Evaluation failure, retaining the evaluator exception as its cause.
            once:
                Whether the caller requested single-operation behaviour.

        """
        if once:
            raise error
        updated = self.state.record_evaluation_failure(
            lease_id=active.lease.lease_id, max_failures=self._max_evaluation_failures
        )
        failures = updated.evaluation_failures
        logger.error(
            "Evaluation failed for lease %s (attempt %d/%d)",
            active.lease.lease_id,
            failures,
            self._max_evaluation_failures,
            exc_info=(
                type(error.__cause__),
                error.__cause__,
                error.__cause__.__traceback__,
            )
            if error.__cause__ is not None
            else None,
        )
        time.sleep(
            300
            if failures >= self._max_evaluation_failures
            else min(300.0, 30.0 * 2 ** (failures - 1))
        )

    def _release_exhausted_evaluation(self, *, active: ActiveLease, once: bool) -> bool:
        """Release an exhausted failed job, retaining intent on retryable failure.

        Args:
            active:
                Failed lease whose bounded evaluation retries are exhausted.
            once:
                Whether the caller requested single-operation behaviour.

        Returns:
            Whether the worker should return from once mode.

        Raises:
            BrokerError:
                If release fails permanently or in once mode.
            OSError:
                If release transport fails or times out in once mode.
        """
        if not _lease_is_valid(active.lease):
            self.state.archive_active()
            return True
        try:
            self.client.release(
                credential=self._credential,
                lease_id=active.lease.lease_id,
                reason=active.release_reason or "evaluation_failed",
            )
        except (BrokerError, OSError) as error:
            if once or not _recoverable_broker_error(error):
                raise
            logger.warning(
                "Failed to release exhausted evaluation lease", exc_info=True
            )
            self._sleep_recovery_backoff()
            return False
        self.state.archive_active()
        if not once:
            time.sleep(300)
        return once

    def _run_active_lease(
        self, *, active: ActiveLease, hardware: HardwareReport, once: bool
    ) -> bool:
        """Process a resumed lease and return whether once-mode is complete.

        Args:
            active:
                Persisted lease to resume.
            hardware:
                Newly discovered hardware.
            once:
                Whether to stop after this operation.

        Returns:
            Whether the worker should return from its run loop.

        Raises:
            BrokerError:
                If a non-recoverable broker operation fails.
            LeaseLost:
                If lease ownership is lost in once mode.
            OSError:
                If broker transport fails in once mode.
            TimeoutError:
                If an operation times out in once mode.
        """
        selected = _gpu_for_lease(hardware.gpus, active.lease)
        pinned = self._hardware_with_selected(hardware, selected)
        try:
            self._process_lease(
                credential=self._credential,
                lease=active.lease,
                hardware=pinned,
                active=active,
            )
        except EvaluationFailure as error:
            self._recover_evaluation_failure(active=active, error=error, once=once)
            return False
        except SafetyError as error:
            self._recover_safety_failure(error=error, once=once)
            return self._launcher_managed
        except (BrokerError, LeaseLost, OSError, TimeoutError) as error:
            if _lease_lost(error):
                self.state.archive_active()
                if not once:
                    time.sleep(30)
                    return False
            if not once and _recoverable_broker_error(error):
                logger.warning("Recoverable broker failure; retrying", exc_info=True)
                self._sleep_recovery_backoff()
                return False
            raise
        self._recovery_failures = 0
        self._safety_skips = 0
        return once or self._launcher_managed


class LeaseLost(RuntimeError):
    """Raised when the broker stops accepting heartbeats."""

    def __init__(
        self, message: str, *, broker_error: BrokerError | None = None
    ) -> None:
        """Preserve structured broker details when a heartbeat loses ownership.

        Args:
            message:
                Message.
            broker_error (optional):
                Broker error.
        """
        super().__init__(message)
        self.broker_error = broker_error
        self.code = broker_error.code if broker_error is not None else None
        self.status = broker_error.status if broker_error is not None else None


def _retry_delay(attempt: int, retry_after: float | None, maximum: float) -> float:
    """Calculate bounded exponential backoff, honouring Retry-After.

    Args:
            attempt:
                Attempt.
            retry_after:
                Retry after.
            maximum:
                Maximum.

    Returns:
            A non-negative delay no larger than ``maximum``.
    """
    requested = retry_after if retry_after is not None else 2**attempt
    return min(maximum, max(0.0, requested))


def _transient(error: BrokerError) -> bool:
    """Return whether a broker error is safe to retry.

    Args:
        error:
            Broker response error to classify.

    Returns:
        ``True`` when the status is absent, 429, or at least 500; otherwise ``False``.
    """
    return error.status is None or error.status == 429 or error.status >= 500


def _gpu_for_lease(gpus: c.Iterable[Gpu], lease: Lease) -> Gpu:
    """Find the leased GPU by UUID, never by its mutable index.

    Args:
            gpus:
                Gpus.
            lease:
                Lease.

    Returns:
            The UUID-matched GPU.

    Raises:
            NoGpuError:
                If the lease has no UUID or the UUID is not present.
    """
    if not lease.selected_gpu_uuid:
        raise NoGpuError("lease does not identify a GPU UUID")
    for gpu in gpus:
        if gpu.uuid == lease.selected_gpu_uuid:
            return gpu
    raise NoGpuError(
        f"leased GPU {lease.selected_gpu_uuid!r} is unavailable on this host"
    )


def _lease_for_gpu(lease: Lease, selected: Gpu) -> Lease:
    """Bind a new lease to the exact GPU advertised in the claim.

    Args:
            lease:
                Lease.
            selected:
                Selected.

    Returns:
            The lease with the selected GPU identity persisted.

    Raises:
            NoGpuError:
                If the broker selected a different GPU.
    """
    if lease.selected_gpu_uuid not in (None, selected.uuid):
        raise NoGpuError("broker lease selected a different GPU UUID")
    if lease.selected_gpu_index not in (None, selected.index):
        raise NoGpuError("broker lease selected a different GPU index")
    return dataclasses.replace(
        lease, selected_gpu_uuid=selected.uuid, selected_gpu_index=selected.index
    )


def _lease_is_valid(lease: Lease) -> bool:
    """Check a broker ISO-8601 expiry without accepting malformed state.

    Args:
            lease:
                Lease.

    Returns:
            Whether the expiry is a future timezone-aware timestamp.
    """
    try:
        expiry = datetime.datetime.fromisoformat(
            lease.expires_at.replace("Z", "+00:00")
        )
    except (TypeError, ValueError):
        return False
    if expiry.tzinfo is None:
        return False
    return expiry > datetime.datetime.now(datetime.UTC)


def _lease_lost(error: BaseException) -> bool:
    """Identify errors that make local work unsafe to resume.

    Args:
            error:
                Error.

    Returns:
            Whether broker ownership has definitely been lost.
    """
    return isinstance(error, LeaseLost) or (
        isinstance(error, BrokerError)
        and error.status == 409
        and error.code == "lease_assignment_lost"
    )


@contextlib.contextmanager
def _pin_environment(name: str, value: str | None) -> c.Iterator[None]:
    """Temporarily set an environment variable and restore its original state.

    Args:
        name:
            Environment variable to pin.
        value:
            Value to set, or ``None`` to leave it unchanged.

    Yields:
        Control while the environment is pinned.
    """
    original = os.environ.get(name)
    if value is not None and not (
        name == "CUDA_VISIBLE_DEVICES" and value == METAL_GPU_UUID
    ):
        os.environ[name] = value
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = original


def _recoverable_broker_error(error: BaseException) -> bool:
    """Identify broker failures safe for an unattended retry.

    Args:
        error:
            Failure returned by the broker or its transport.

    Returns:
        Whether the failure is a transient broker/network condition.
    """
    if isinstance(error, BrokerError):
        return (
            _submission_transient(error) or error.code == "ISSUE_BUSY"
        ) and not _lease_lost(error)
    return isinstance(error, (urllib.error.URLError, TimeoutError))


def _submission_transient(error: BrokerError) -> bool:
    """Return whether result upload may be retried.

    Args:
            error:
                Error.

    Returns:
            Whether the status is in the result retry set.
    """
    return (
        error.status is None or error.status in (408, 425, 429) or error.status >= 500
    )
