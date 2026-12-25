from __future__ import annotations

import multiprocessing
import queue as queue_module
import signal
import time
from dataclasses import dataclass
from typing import Any, Callable, ContextManager, cast

from .errors import DeadlineExceeded
from .models import OutboxItem, WorkerRun


class IndexWorker:
    """Single logical worker for projection outbox items.

    The callable seam represents embedding/vector writes. It is deliberately
    outside the API process in deployment; this class only owns lease/fencing
    and generation promotion logic.
    """

    def __init__(
        self,
        store: Any,
        projection: Any,
        *,
        worker_id: str,
        lease_seconds: float = 30.0,
        max_attempts: int | None = None,
        indexer: Callable[[OutboxItem], None] | None = None,
        projection_backend: Any | None = None,
        deadline_seconds: float = 30.0,
    ) -> None:
        self.store = store
        self.projection = projection
        self.worker_id = worker_id
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.indexer = indexer
        self.projection_backend = projection_backend
        self.deadline_seconds = deadline_seconds

    def run_once(self, *, limit: int = 10, now: float | None = None) -> WorkerRun:
        if getattr(self.projection_backend, "requires_durable_projection_state", False):
            projection_lock = getattr(self.store, "projection_lock", None)
            alias = getattr(self.projection_backend, "alias", None)
            if not callable(projection_lock) or not alias:
                raise RuntimeError("Qdrant worker lacks a durable projection lock")
            with cast(ContextManager[bool], projection_lock(alias)) as acquired:
                if not acquired:
                    return WorkerRun(claimed=0, indexed=0, failed=0, quarantined=0)
                backend_type = type(self.projection_backend)
                incremental_apply = getattr(self.projection_backend, "apply_outbox_items", None)
                uses_incremental_projection = (
                    "apply_outbox_items" in backend_type.__dict__
                    and callable(incremental_apply)
                )
                bind_serving_collection = getattr(
                    self.projection_backend,
                    "bind_serving_collection",
                    None,
                )
                if uses_incremental_projection and callable(bind_serving_collection):
                    serving_projection_state = getattr(
                        self.store,
                        "serving_projection_state",
                        None,
                    )
                    if not callable(serving_projection_state):
                        raise RuntimeError("Qdrant worker cannot read durable serving state")
                    state = serving_projection_state(alias)
                    collection_name = state.get("collection_name") if isinstance(state, dict) else None
                    if not isinstance(collection_name, str) or not collection_name:
                        raise RuntimeError("Qdrant serving projection state is missing")
                    # Checked before claiming so a configuration mismatch fails
                    # the batch without consuming outbox attempts.
                    verify_embedding = getattr(
                        self.projection_backend,
                        "verify_serving_embedding_version",
                        None,
                    )
                    if callable(verify_embedding):
                        verify_embedding(state)
                    bind_serving_collection(collection_name)
                return self._run_once(limit=limit, now=now)
        return self._run_once(limit=limit, now=now)

    def _run_once(self, *, limit: int, now: float | None) -> WorkerRun:
        if self.max_attempts is not None:
            self.store.quarantine_policy = self.store.quarantine_policy.__class__(
                max_attempts=self.max_attempts,
                max_age_seconds=self.store.quarantine_policy.max_age_seconds,
                max_records=self.store.quarantine_policy.max_records,
                max_bytes=self.store.quarantine_policy.max_bytes,
            )
        self.store.reclaim_expired_leases(now=now)
        claimed = self.store.claim_outbox(
            self.worker_id,
            lease_seconds=self.lease_seconds,
            limit=limit,
            now=now,
        )
        if not claimed:
            return WorkerRun(claimed=0, indexed=0, failed=0, quarantined=0)

        successful: list[OutboxItem] = []
        failed = 0
        quarantined = 0
        for item in claimed:
            try:
                if self.indexer is not None:
                    self.indexer(item)
                successful.append(item)
            except Exception as exc:
                failed += 1
                if self.store.fail_outbox(
                    item,
                    worker_id=self.worker_id,
                    error=f"{type(exc).__name__}: {exc}",
                    now=now,
                ):
                    quarantined += 1

        indexed = 0
        candidate: Any | None = None
        durable_cursor_completed = False
        if successful:
            try:
                backend_type = type(self.projection_backend)
                incremental_apply = getattr(self.projection_backend, "apply_outbox_items", None)
                if "apply_outbox_items" not in backend_type.__dict__:
                    incremental_apply = None
                if callable(incremental_apply):
                    collection_name = incremental_apply(
                        successful,
                        self.store,
                        deadline_seconds=self.deadline_seconds,
                    )
                    if getattr(self.projection_backend, "requires_durable_projection_state", False):
                        complete_batch = getattr(
                            self.store,
                            "complete_outbox_batch_and_advance",
                            None,
                        )
                        alias = getattr(self.projection_backend, "alias", None)
                        if not callable(complete_batch) or not alias or not collection_name:
                            raise RuntimeError(
                                "Qdrant incremental projection lacks durable cursor completion"
                            )
                        complete_batch(
                            successful,
                            worker_id=self.worker_id,
                            alias=alias,
                            collection_name=collection_name,
                            now=now,
                        )
                        durable_cursor_completed = True
                else:
                    candidate = self.projection.build_candidate(self.store)
                    # Validate the in-process manifest before allowing an optional
                    # external projection to change its alias. The old serving
                    # generation stays untouched on any failure.
                    self.projection.validate_candidate(candidate, self.store)
                if self.projection_backend is not None and candidate is not None:
                    self.projection_backend.write_candidate(
                        candidate,
                        deadline_seconds=self.deadline_seconds,
                    )
                    self.projection_backend.validate(
                        candidate,
                        deadline_seconds=self.deadline_seconds,
                    )
                    save_generation = getattr(self.store, "save_generation", None)
                    mark_generation_validated = getattr(
                        self.store,
                        "mark_generation_validated",
                        None,
                    )
                    mark_generation_serving = getattr(
                        self.store,
                        "mark_generation_serving",
                        None,
                    )
                    if callable(save_generation):
                        save_generation(candidate)
                    if callable(mark_generation_validated):
                        mark_generation_validated(candidate)
                    snapshot = getattr(self.projection_backend, "snapshot", None)
                    if callable(snapshot):
                        snapshot_metadata = snapshot(
                            candidate,
                            deadline_seconds=self.deadline_seconds,
                        )
                        if callable(save_generation):
                            save_generation(
                                candidate,
                                snapshot_metadata=snapshot_metadata,
                            )
                    self.projection_backend.promote(
                        candidate,
                        deadline_seconds=self.deadline_seconds,
                    )
                    if callable(mark_generation_serving):
                        mark_generation_serving(candidate)
                if candidate is not None:
                    self.projection.mark_validated_candidate(candidate)
                if durable_cursor_completed:
                    indexed += len(successful)
                else:
                    for item in successful:
                        self.store.complete_outbox(
                            item,
                            worker_id=self.worker_id,
                            now=now,
                        )
                        indexed += 1
            except Exception as exc:
                # The stable generation is untouched when validation or
                # promotion fails. Requeue every item that was not completed.
                for item in successful:
                    try:
                        if self.store.fail_outbox(
                            item,
                            worker_id=self.worker_id,
                            error=f"promotion failure: {type(exc).__name__}: {exc}",
                            now=now,
                        ):
                            quarantined += 1
                        failed += 1
                    except Exception:
                        # A hard lease expiry is already represented by the
                        # store's fencing rules; never turn it into visibility.
                        failed += 1
        return WorkerRun(
            claimed=len(claimed),
            indexed=indexed,
            failed=failed,
            quarantined=quarantined,
        )


def _run_callable(target: Callable[[], Any], result_queue: Any) -> None:
    try:
        result_queue.put(("ok", target()))
    except BaseException as exc:  # subprocess boundary must report all failures
        result_queue.put(("error", type(exc).__name__, str(exc)))


def run_isolated_with_deadline(
    target: Callable[[], Any],
    *,
    timeout_seconds: float,
) -> Any:
    """Run one worker action in a killable child process.

    `fork` is used on this local macOS spike so test callables need not be
    importable module globals. Production launchers should use a dedicated
    worker executable/container and apply the same hard deadline boundary.
    """
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    context = multiprocessing.get_context("fork")
    result_queue = context.Queue(maxsize=1)
    process = context.Process(target=_run_callable, args=(target, result_queue))
    process.daemon = True
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        # A worker deadline must bound the supervisor too.  Do not spend a
        # second waiting for a stuck native embedding or HTTP call to unwind.
        process.join(0.1)
        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
            process.join(0.1)
        result_queue.close()
        raise DeadlineExceeded(
            f"isolated indexing action exceeded {timeout_seconds:.3f}s deadline"
        )
    try:
        result = result_queue.get(timeout=0.2)
    except queue_module.Empty as exc:
        result_queue.close()
        raise RuntimeError(f"isolated worker exited with code {process.exitcode}") from exc
    finally:
        result_queue.close()
    if result[0] == "error":
        raise RuntimeError(f"isolated worker failed: {result[1]}: {result[2]}")
    return result[1]


def _persistent_child_loop(target: Callable[..., Any], conn: Any) -> None:
    # The parent owns shutdown: SIGTERM must kill this child even though the
    # forked copy inherited the parent's flag-setting handler, and Ctrl-C must
    # not interrupt a batch the parent has not yet cancelled.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    while True:
        try:
            request = conn.recv()
        except (EOFError, OSError):
            return
        if request is None:
            return
        try:
            reply: tuple[Any, ...] = ("ok", target(**request))
            conn.send(reply)
        except BaseException as exc:  # subprocess boundary must report all failures
            try:
                conn.send(("error", type(exc).__name__, str(exc)))
            except (OSError, ValueError):
                return


class PersistentIsolatedRunner:
    """Run `target(**request)` repeatedly in one long-lived, killable child.

    State the target keeps in module globals survives across `run` calls, so an
    expensive model load happens once per child. A deadline overrun kills the
    child exactly like `run_isolated_with_deadline`; the next `run` forks a
    fresh one. `fork` is safe because the parent never loads native runtimes.
    """

    def __init__(self, target: Callable[..., Any]) -> None:
        self._target = target
        self._process: Any | None = None
        self._conn: Any | None = None

    def _spawn(self) -> None:
        context = multiprocessing.get_context("fork")
        parent_conn, child_conn = context.Pipe(duplex=True)
        process = context.Process(
            target=_persistent_child_loop, args=(self._target, child_conn)
        )
        process.daemon = True
        process.start()
        child_conn.close()
        self._process = process
        self._conn = parent_conn

    def _discard(self, *, kill: bool) -> None:
        process, conn = self._process, self._conn
        self._process = None
        self._conn = None
        if process is not None and kill:
            process.terminate()
            # Do not spend a second waiting for a stuck native call to unwind.
            process.join(0.1)
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(0.1)
        elif process is not None:
            process.join(0.2)
        if conn is not None:
            conn.close()

    def run(self, request: dict[str, Any], *, timeout_seconds: float) -> Any:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self._process is None or not self._process.is_alive():
            self._discard(kill=False)
            self._spawn()
        process, conn = self._process, self._conn
        assert process is not None and conn is not None
        try:
            conn.send(request)
            ready = conn.poll(timeout_seconds)
        except (BrokenPipeError, OSError) as exc:
            self._discard(kill=True)
            raise RuntimeError(f"isolated worker exited with code {process.exitcode}") from exc
        if not ready:
            self._discard(kill=True)
            raise DeadlineExceeded(
                f"isolated indexing action exceeded {timeout_seconds:.3f}s deadline"
            )
        try:
            result = conn.recv()
        except (EOFError, OSError) as exc:
            self._discard(kill=False)
            raise RuntimeError(f"isolated worker exited with code {process.exitcode}") from exc
        if result[0] == "error":
            raise RuntimeError(f"isolated worker failed: {result[1]}: {result[2]}")
        return result[1]

    def close(self) -> None:
        process, conn = self._process, self._conn
        if process is None:
            return
        try:
            if conn is not None:
                conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        process.join(0.5)
        self._discard(kill=process.is_alive())
