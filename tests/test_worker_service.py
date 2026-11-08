from __future__ import annotations

import contextlib
import io
import os
import signal
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from unittest.mock import MagicMock, patch

import mempalace_atrium.worker_service
from mempalace_atrium.errors import DeadlineExceeded
from mempalace_atrium.worker import PersistentIsolatedRunner
from mempalace_atrium.models import QueueStatus, WorkerRun
from mempalace_atrium.worker_service import (
    _VECTORIZERS,
    _run_worker_batch,
    _sleep_unless_stopped,
    _wake_mtime,
    main,
    run_worker,
)


class _FakeRunner:
    """Stands in for PersistentIsolatedRunner; `handler(request, timeout_seconds)` is each batch."""

    instances: list["_FakeRunner"] = []

    def __init__(self, target, handler=None):
        self.target = target
        self.handler = handler
        self.closed = False
        self.requests: list[dict] = []
        _FakeRunner.instances.append(self)

    def run(self, request, *, timeout_seconds):
        self.requests.append(request)
        return self.handler(request, timeout_seconds)

    def close(self):
        self.closed = True


def _fake_runner_type(handler):
    _FakeRunner.instances = []
    return lambda target: _FakeRunner(target, handler)


def _run_one_batch_then_stop(run_result, **overrides):
    """Run one non-once loop iteration; the patched sleep raises SIGTERM to end it."""
    kwargs = {
        "qdrant_url": "http://127.0.0.1:6339",
        "qdrant_api_key": "test-token",
        "alias": "mempalace-atrium-stage--serving",
        "embedding_model": "deterministic",
        "embedding_device": "cpu",
        "worker_id": "test-worker",
        "interval_seconds": 5.0,
        "batch_limit": 32,
        "deadline_seconds": 12.5,
    }
    kwargs.update(overrides)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with (
            patch("mempalace_atrium.worker_service.PostgresStore"),
            patch(
                "mempalace_atrium.worker_service.PersistentIsolatedRunner",
                _fake_runner_type(lambda *_: run_result),
            ),
            patch(
                "mempalace_atrium.worker_service._sleep_unless_stopped",
                side_effect=lambda *_: signal.raise_signal(signal.SIGTERM),
            ) as sleep,
        ):
            run_worker("postgresql://test", **kwargs)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return sleep


_EMPTY_BATCH = WorkerRun(claimed=0, indexed=0, failed=0, quarantined=0)


def _set_mtime(path: Path, ns: int) -> None:
    os.utime(path, ns=(ns, ns))


def _run_with_wake_file(
    wake_file: Path,
    *,
    run_results,
    on_poll=None,
    queue_depth=None,
    sleep_effect=None,
    **overrides,
):
    """Drive run_worker through one poll per entry of run_results, then stop.

    `on_poll(index)` runs inside each poll; the last poll requests SIGTERM, so
    a test that expects a sleep must supply a following poll. `time.sleep` is
    recorded, never slept.
    """
    kwargs = {
        "qdrant_url": "http://127.0.0.1:6339",
        "qdrant_api_key": "test-token",
        "alias": "mempalace-atrium-stage--serving",
        "embedding_model": "deterministic",
        "embedding_device": "cpu",
        "worker_id": "test-worker",
        "interval_seconds": 5.0,
        "batch_limit": 32,
        "deadline_seconds": 12.5,
        "idle_interval_seconds": 60.0,
        "empty_idle_interval_seconds": 600.0,
        "wake_file": str(wake_file),
    }
    kwargs.update(overrides)
    polls = []
    sleeps: list[float] = []

    def poll(_request, timeout_seconds):
        index = len(polls)
        polls.append(index)
        if on_poll is not None:
            on_poll(index)
        if index + 1 >= len(run_results):
            signal.raise_signal(signal.SIGTERM)
        return run_results[index]

    def record_sleep(seconds):
        sleeps.append(seconds)
        if sleep_effect is not None:
            sleep_effect(len(sleeps))

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with (
            patch("mempalace_atrium.worker_service.PostgresStore") as store_type,
            patch(
                "mempalace_atrium.worker_service.PersistentIsolatedRunner",
                _fake_runner_type(poll),
            ),
            patch("mempalace_atrium.worker_service.time.sleep", side_effect=record_sleep),
        ):
            if queue_depth is not None:
                store_type.return_value.queue_depth = queue_depth
            run_worker("postgresql://test", **kwargs)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return sleeps, len(polls), store_type


class WorkerServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        _VECTORIZERS.clear()
        self.addCleanup(_VECTORIZERS.clear)

    def test_worker_runs_each_batch_inside_the_hard_deadline_boundary(self) -> None:
        observed: dict[str, object] = {}

        def run_inline(request, timeout_seconds):
            observed["timeout_seconds"] = timeout_seconds
            return mempalace_atrium.worker_service._run_worker_batch(**request)

        with (
            patch("mempalace_atrium.worker_service.PostgresStore") as store_type,
            patch("mempalace_atrium.worker_service._run_worker_batch") as batch,
            patch(
                "mempalace_atrium.worker_service.PersistentIsolatedRunner",
                _fake_runner_type(run_inline),
            ),
        ):
            batch.return_value = WorkerRun(claimed=0, indexed=0, failed=0, quarantined=0)
            result = run_worker(
                "postgresql://test",
                qdrant_url="http://127.0.0.1:6339",
                qdrant_api_key="test-token",
                alias="mempalace-atrium-stage--serving",
                collection_prefix="mempalace-atrium-stage--generation",
                embedding_model="deterministic",
                embedding_device="cpu",
                worker_id="test-worker",
                interval_seconds=0.0,
                batch_limit=32,
                deadline_seconds=12.5,
                once=True,
            )

        self.assertEqual(result, 0)
        store_type.return_value.apply_migrations.assert_called_once_with()
        self.assertEqual(len(_FakeRunner.instances), 1)
        self.assertTrue(_FakeRunner.instances[0].closed)
        self.assertEqual(observed["timeout_seconds"], 12.5)
        batch.assert_called_once_with(
            dsn="postgresql://test",
            qdrant_url="http://127.0.0.1:6339",
            qdrant_api_key="test-token",
            alias="mempalace-atrium-stage--serving",
            collection_prefix="mempalace-atrium-stage--generation",
            embedding_model="deterministic",
            embedding_device="cpu",
            embedding_model_dir=None,
            worker_id="test-worker",
            batch_limit=32,
            deadline_seconds=12.5,
        )

    def test_batch_lease_outlives_the_hard_batch_deadline(self) -> None:
        with (
            patch("mempalace_atrium.worker_service.PostgresStore"),
            patch("mempalace_atrium.worker_service.QdrantProjectionBackend"),
            patch("mempalace_atrium.worker_service.IndexWorker") as worker_type,
        ):
            _run_worker_batch(
                "postgresql://test",
                qdrant_url="http://127.0.0.1:6339",
                qdrant_api_key="test-token",
                alias="mempalace-atrium-stage--serving",
                collection_prefix="mempalace-atrium-stage--generation",
                embedding_model="deterministic",
                embedding_device="cpu",
                worker_id="test-worker",
                batch_limit=32,
                deadline_seconds=60.0,
            )

        worker_type.assert_called_once()
        self.assertGreater(worker_type.call_args.kwargs["lease_seconds"], 60.0)

    def test_empty_minilm_batch_does_not_load_embedding_model(self) -> None:
        with (
            patch("mempalace_atrium.worker_service.PostgresStore"),
            patch("mempalace_atrium.worker_service.IndexWorker") as worker_type,
            patch("mempalace_atrium.worker_service.load_embedding") as load_model,
        ):
            worker_type.return_value.run_once.return_value = WorkerRun(
                claimed=0, indexed=0, failed=0, quarantined=0
            )
            result = _run_worker_batch(
                "postgresql://test",
                qdrant_url="http://127.0.0.1:6339",
                qdrant_api_key="test-token",
                alias="mempalace-atrium-stage--serving",
                collection_prefix="mempalace-atrium-stage--generation",
                embedding_model="minilm",
                embedding_device="coreml",
                worker_id="test-worker",
                batch_limit=32,
                deadline_seconds=60.0,
            )

        self.assertEqual(result.claimed, 0)
        load_model.assert_not_called()

    def test_minilm_loads_once_on_actual_embedding_calls(self) -> None:
        provider = MagicMock()
        provider.embed_documents.side_effect = [
            [[1.0], [2.0]],
            [[3.0]],
        ]
        observed: dict[str, object] = {}

        def run_once(*, limit):
            load_model.assert_not_called()
            backend = observed["backend"]
            observed["first_vectors"] = backend._embed_texts(["first", "second"])
            observed["second_vectors"] = backend._embed_texts(["third"])
            return WorkerRun(claimed=3, indexed=3, failed=0, quarantined=0)

        def make_worker(*_args, **kwargs):
            observed["backend"] = kwargs["projection_backend"]
            worker = MagicMock()
            worker.run_once.side_effect = run_once
            return worker

        with (
            patch("mempalace_atrium.worker_service.PostgresStore"),
            patch("mempalace_atrium.worker_service.IndexWorker", side_effect=make_worker),
            patch(
                "mempalace_atrium.worker_service.load_embedding",
                return_value=provider,
            ) as load_model,
        ):
            result = _run_worker_batch(
                "postgresql://test",
                qdrant_url="http://127.0.0.1:6339",
                qdrant_api_key="test-token",
                alias="mempalace-atrium-stage--serving",
                collection_prefix="mempalace-atrium-stage--generation",
                embedding_model="minilm",
                embedding_device="coreml",
                worker_id="test-worker",
                batch_limit=32,
                deadline_seconds=60.0,
            )

        self.assertEqual(result.claimed, 3)
        load_model.assert_called_once_with("minilm", device="coreml", model_dir=None)
        self.assertEqual(
            provider.embed_documents.call_args_list,
            [unittest.mock.call(["first", "second"]), unittest.mock.call(["third"])],
        )
        self.assertEqual(observed["first_vectors"], [[1.0], [2.0]])
        self.assertEqual(observed["second_vectors"], [[3.0]])

    def test_run_worker_reuses_one_vectorizer_across_batches(self) -> None:
        provider = MagicMock()
        provider.embed_documents.return_value = [[1.0]]
        seen: list[object] = []

        def batch(request, _timeout):
            def run_once(*, limit):
                seen.append(kwargs["projection_backend"].vectorizer)
                kwargs["projection_backend"]._embed_texts(["x"])
                return WorkerRun(claimed=1, indexed=1, failed=0, quarantined=0)

            kwargs: dict = {}

            def make_worker(*_a, **kw):
                kwargs.update(kw)
                worker = MagicMock()
                worker.run_once.side_effect = run_once
                return worker

            with patch("mempalace_atrium.worker_service.IndexWorker", side_effect=make_worker):
                return _run_worker_batch(**request)

        kwargs = {
            "qdrant_url": "http://127.0.0.1:6339",
            "qdrant_api_key": "test-token",
            "alias": "a",
            "embedding_model": "minilm",
            "embedding_device": "cpu",
            "worker_id": "w",
            "interval_seconds": 0.0,
            "batch_limit": 1,
            "deadline_seconds": 5.0,
        }
        sigs = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        calls = []

        def counted(request, timeout):
            calls.append(1)
            if len(calls) >= 3:
                signal.raise_signal(signal.SIGTERM)
            return batch(request, timeout)

        try:
            with (
                patch("mempalace_atrium.worker_service.PostgresStore"),
                patch("mempalace_atrium.worker_service.PersistentIsolatedRunner", _fake_runner_type(counted)),
                patch("mempalace_atrium.worker_service.load_embedding", return_value=provider) as load_model,
                patch("mempalace_atrium.worker_service.time.sleep"),
            ):
                run_worker("postgresql://test", **kwargs)
        finally:
            for sig, handler in sigs.items():
                signal.signal(sig, handler)

        self.assertEqual(len(seen), 3)
        self.assertEqual(len({id(v) for v in seen}), 1)
        load_model.assert_called_once_with("minilm", device="cpu", model_dir=None)

    def test_idle_batch_sleeps_the_idle_interval(self) -> None:
        sleep = _run_one_batch_then_stop(
            WorkerRun(claimed=0, indexed=0, failed=0, quarantined=0),
            idle_interval_seconds=600.0,
        )

        sleep.assert_called_once()
        self.assertEqual(sleep.call_args.args[0], 600.0)

    def test_busy_batch_sleeps_the_normal_interval(self) -> None:
        sleep = _run_one_batch_then_stop(
            WorkerRun(claimed=3, indexed=3, failed=0, quarantined=0),
            idle_interval_seconds=600.0,
        )

        self.assertEqual(sleep.call_args.args[0], 5.0)

    def test_result_without_claimed_counts_as_busy(self) -> None:
        sleep = _run_one_batch_then_stop(object(), idle_interval_seconds=600.0)

        self.assertEqual(sleep.call_args.args[0], 5.0)

    def test_idle_batch_without_idle_interval_sleeps_the_normal_interval(self) -> None:
        sleep = _run_one_batch_then_stop(
            WorkerRun(claimed=0, indexed=0, failed=0, quarantined=0),
        )

        self.assertEqual(sleep.call_args.args[0], 5.0)

    def test_sleep_runs_in_one_second_slices(self) -> None:
        sleeps: list[float] = []
        with patch("mempalace_atrium.worker_service.time.sleep", side_effect=sleeps.append):
            _sleep_unless_stopped(2.5, lambda: False)

        self.assertEqual(sleeps, [1.0, 1.0, 0.5])

    def test_sleep_ends_within_one_slice_of_a_stop_request(self) -> None:
        sleeps: list[float] = []
        with patch("mempalace_atrium.worker_service.time.sleep", side_effect=sleeps.append):
            _sleep_unless_stopped(600.0, lambda: len(sleeps) >= 2)

        self.assertEqual(sleeps, [1.0, 1.0])

    def test_unconfigured_worker_never_queries_queue_depth(self) -> None:
        for overrides in ({}, {"idle_interval_seconds": 600.0}):
            with self.subTest(overrides=overrides):
                with patch("mempalace_atrium.worker_service.PostgresStore") as store_type:
                    sleep = _run_one_batch_then_stop(_EMPTY_BATCH, **overrides)
                store_type.return_value.queue_depth.assert_not_called()
                self.assertEqual(sleep.call_args.args[0], overrides.get("idle_interval_seconds", 5.0))

    def test_unconfigured_worker_does_not_watch_a_wake_file(self) -> None:
        with patch("mempalace_atrium.worker_service._wake_mtime") as wake_mtime:
            sleep = _run_one_batch_then_stop(_EMPTY_BATCH, idle_interval_seconds=600.0)

        wake_mtime.assert_not_called()
        self.assertEqual(sleep.call_args.args[0], 600.0)

    def test_wake_file_alone_keeps_the_idle_interval_without_a_queue_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            queue_depth = MagicMock()
            sleeps, polls, _ = _run_with_wake_file(
                wake_file,
                run_results=[_EMPTY_BATCH, _EMPTY_BATCH],
                idle_interval_seconds=3.0,
                empty_idle_interval_seconds=None,
                queue_depth=queue_depth,
            )

        queue_depth.assert_not_called()
        self.assertEqual(polls, 2)
        self.assertEqual(sleeps, [1.0, 1.0, 1.0])

    def test_empty_queue_sleeps_the_empty_idle_interval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            queue_depth = MagicMock(return_value=QueueStatus(records=0, bytes=0, oldest_age_seconds=None))
            with patch("mempalace_atrium.worker_service._sleep_unless_stopped") as sleep:
                sleep.side_effect = lambda *_: signal.raise_signal(signal.SIGTERM)
                _run_with_wake_file(
                    wake_file, run_results=[_EMPTY_BATCH], queue_depth=queue_depth
                )

        queue_depth.assert_called_once_with()
        self.assertEqual(sleep.call_args.args[0], 600.0)

    def test_pending_queue_keeps_the_idle_interval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            queue_depth = MagicMock(return_value=QueueStatus(records=2, bytes=0, oldest_age_seconds=None))
            with patch("mempalace_atrium.worker_service._sleep_unless_stopped") as sleep:
                sleep.side_effect = lambda *_: signal.raise_signal(signal.SIGTERM)
                _run_with_wake_file(
                    wake_file, run_results=[_EMPTY_BATCH], queue_depth=queue_depth
                )

        self.assertEqual(sleep.call_args.args[0], 60.0)

    def test_queue_depth_failure_falls_back_to_the_idle_interval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            queue_depth = MagicMock(side_effect=RuntimeError("database unavailable"))
            with patch("mempalace_atrium.worker_service._sleep_unless_stopped") as sleep:
                sleep.side_effect = lambda *_: signal.raise_signal(signal.SIGTERM)
                _run_with_wake_file(
                    wake_file, run_results=[_EMPTY_BATCH], queue_depth=queue_depth
                )

        self.assertEqual(sleep.call_args.args[0], 60.0)

    def test_busy_batch_sleeps_the_normal_interval_and_skips_the_queue_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            queue_depth = MagicMock()
            with patch("mempalace_atrium.worker_service._sleep_unless_stopped") as sleep:
                sleep.side_effect = lambda *_: signal.raise_signal(signal.SIGTERM)
                _run_with_wake_file(
                    wake_file,
                    run_results=[WorkerRun(claimed=3, indexed=3, failed=0, quarantined=0)],
                    queue_depth=queue_depth,
                )

        queue_depth.assert_not_called()
        self.assertEqual(sleep.call_args.args[0], 5.0)

    def test_empty_queue_sleep_ends_on_the_next_slice_after_a_wake_file_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            wake_file.touch()
            _set_mtime(wake_file, 1_000_000_000)

            def api_commits_a_write(count: int) -> None:
                if count == 2:
                    _set_mtime(wake_file, 2_000_000_000)

            sleeps, polls, _ = _run_with_wake_file(
                wake_file,
                run_results=[_EMPTY_BATCH, _EMPTY_BATCH],
                queue_depth=MagicMock(return_value=QueueStatus(records=0, bytes=0, oldest_age_seconds=None)),
                sleep_effect=api_commits_a_write,
            )

        # Two slices of the 600 s sleep, then the change ends it and the worker polls again.
        self.assertEqual(sleeps, [1.0, 1.0])
        self.assertEqual(polls, 2)

    def test_wake_file_created_during_the_sleep_wakes_the_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"

            def api_creates_the_file(count: int) -> None:
                if count == 1:
                    wake_file.touch()

            sleeps, polls, _ = _run_with_wake_file(
                wake_file,
                run_results=[_EMPTY_BATCH, _EMPTY_BATCH],
                queue_depth=MagicMock(return_value=QueueStatus(records=0, bytes=0, oldest_age_seconds=None)),
                sleep_effect=api_creates_the_file,
            )

        self.assertEqual(sleeps, [1.0])
        self.assertEqual(polls, 2)

    def test_write_committed_during_the_poll_ends_the_next_sleep_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            wake_file.touch()
            _set_mtime(wake_file, 1_000_000_000)

            def api_commits_during_poll(index: int) -> None:
                if index == 0:
                    _set_mtime(wake_file, 2_000_000_000)

            sleeps, polls, _ = _run_with_wake_file(
                wake_file,
                run_results=[_EMPTY_BATCH, _EMPTY_BATCH],
                on_poll=api_commits_during_poll,
                queue_depth=MagicMock(return_value=QueueStatus(records=0, bytes=0, oldest_age_seconds=None)),
            )

        self.assertEqual(sleeps, [])
        self.assertEqual(polls, 2)

    def test_unchanged_wake_file_sleeps_the_whole_interval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            wake_file.touch()
            sleeps, polls, _ = _run_with_wake_file(
                wake_file,
                run_results=[_EMPTY_BATCH, _EMPTY_BATCH],
                idle_interval_seconds=3.0,
                empty_idle_interval_seconds=3.0,
            )

        self.assertEqual(sleeps, [1.0, 1.0, 1.0])
        self.assertEqual(polls, 2)

    def test_missing_wake_file_neither_crashes_nor_wakes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            sleeps, polls, _ = _run_with_wake_file(
                wake_file,
                run_results=[_EMPTY_BATCH, _EMPTY_BATCH],
                idle_interval_seconds=2.0,
                empty_idle_interval_seconds=2.0,
            )

        self.assertEqual(sleeps, [1.0, 1.0])
        self.assertEqual(polls, 2)

    def test_wake_mtime_treats_any_os_error_as_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            self.assertIsNone(_wake_mtime(str(wake_file)))
            wake_file.touch()
            _set_mtime(wake_file, 1_234_567_890)
            self.assertEqual(_wake_mtime(str(wake_file)), 1_234_567_890)
            with patch("mempalace_atrium.worker_service.os.stat", side_effect=PermissionError):
                self.assertIsNone(_wake_mtime(str(wake_file)))

    def test_idle_interval_validation_rejects_bad_values(self) -> None:
        for flags in (
            ["--idle-interval-seconds", "0"],
            ["--idle-interval-seconds", "-1"],
            ["--idle-interval-seconds", "2", "--interval-seconds", "5"],
        ):
            with self.subTest(flags=flags):
                with (
                    patch("mempalace_atrium.worker_service.run_worker") as run,
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as raised,
                ):
                    main(
                        [
                            "--dsn",
                            "postgresql://test",
                            "--qdrant-url",
                            "http://127.0.0.1:6339",
                            "--qdrant-api-key-file",
                            "/nonexistent",
                            *flags,
                        ]
                    )
                self.assertEqual(raised.exception.code, 2)
                run.assert_not_called()

    def test_empty_idle_interval_validation_rejects_bad_values(self) -> None:
        for flags in (
            ["--empty-idle-interval-seconds", "0"],
            ["--empty-idle-interval-seconds", "-1"],
            ["--empty-idle-interval-seconds", "2", "--interval-seconds", "5"],
            ["--empty-idle-interval-seconds", "50", "--idle-interval-seconds", "60"],
        ):
            with self.subTest(flags=flags):
                with (
                    patch("mempalace_atrium.worker_service.run_worker") as run,
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as raised,
                ):
                    main(self._base_args(*flags))
                self.assertEqual(raised.exception.code, 2)
                run.assert_not_called()

    def test_wake_flags_reach_run_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "qdrant-key"
            key_file.write_text("token\n")
            key_file.chmod(0o600)
            wake_file = Path(tmp) / "wake"
            with patch("mempalace_atrium.worker_service.run_worker", return_value=0) as run:
                code = main(
                    [
                        "--dsn",
                        "postgresql://test",
                        "--qdrant-url",
                        "http://127.0.0.1:6339",
                        "--qdrant-api-key-file",
                        str(key_file),
                        "--idle-interval-seconds",
                        "60",
                        "--empty-idle-interval-seconds",
                        "60",
                        "--wake-file",
                        str(wake_file),
                    ]
                )
                self.assertEqual(code, 0)
                self.assertEqual(run.call_args.kwargs["empty_idle_interval_seconds"], 60.0)
                self.assertEqual(run.call_args.kwargs["wake_file"], str(wake_file))

                main(
                    [
                        "--dsn",
                        "postgresql://test",
                        "--qdrant-url",
                        "http://127.0.0.1:6339",
                        "--qdrant-api-key-file",
                        str(key_file),
                    ]
                )
                self.assertIsNone(run.call_args.kwargs["empty_idle_interval_seconds"])
                self.assertIsNone(run.call_args.kwargs["wake_file"])

    @staticmethod
    def _base_args(*flags: str) -> list[str]:
        return [
            "--dsn",
            "postgresql://test",
            "--qdrant-url",
            "http://127.0.0.1:6339",
            "--qdrant-api-key-file",
            "/nonexistent",
            *flags,
        ]


if __name__ == "__main__":
    unittest.main()


_STATE = {"calls": 0}


def _counting_target(*, action: str = "count", sleep: float = 0.0):
    import time

    _STATE["calls"] += 1
    if action == "die":
        os._exit(3)
    if action == "boom":
        raise ValueError("bad batch")
    time.sleep(sleep)
    return (os.getpid(), _STATE["calls"])


class PersistentIsolatedRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = PersistentIsolatedRunner(_counting_target)
        self.addCleanup(self.runner.close)

    def test_state_persists_across_runs_in_the_same_child(self) -> None:
        first = self.runner.run({}, timeout_seconds=5.0)
        second = self.runner.run({}, timeout_seconds=5.0)

        self.assertEqual(first[0], second[0])
        self.assertNotEqual(first[0], os.getpid())
        self.assertEqual((first[1], second[1]), (1, 2))

    def test_deadline_kills_the_child_and_the_next_run_uses_a_fresh_one(self) -> None:
        first = self.runner.run({}, timeout_seconds=5.0)

        with self.assertRaisesRegex(DeadlineExceeded, r"exceeded 0\.300s deadline"):
            self.runner.run({"sleep": 30.0}, timeout_seconds=0.3)
        after = self.runner.run({}, timeout_seconds=5.0)

        self.assertNotEqual(first[0], after[0])
        self.assertEqual(after[1], 1)

    def test_child_errors_surface_as_runtime_errors_and_keep_the_child(self) -> None:
        first = self.runner.run({}, timeout_seconds=5.0)

        with self.assertRaisesRegex(RuntimeError, "isolated worker failed: ValueError: bad batch"):
            self.runner.run({"action": "boom"}, timeout_seconds=5.0)
        after = self.runner.run({}, timeout_seconds=5.0)

        self.assertEqual(first[0], after[0])

    def test_a_child_dying_mid_run_reports_its_exit_code_and_respawns(self) -> None:
        first = self.runner.run({}, timeout_seconds=5.0)

        with self.assertRaisesRegex(RuntimeError, "isolated worker exited with code 3"):
            self.runner.run({"action": "die"}, timeout_seconds=5.0)
        after = self.runner.run({}, timeout_seconds=5.0)

        self.assertNotEqual(first[0], after[0])
