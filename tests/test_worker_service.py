from __future__ import annotations

import contextlib
import io
import signal
import unittest
from unittest.mock import MagicMock, patch

from mempalace_atrium.models import WorkerRun
from mempalace_atrium.worker_service import (
    _run_worker_batch,
    _sleep_unless_stopped,
    main,
    run_worker,
)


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
                "mempalace_atrium.worker_service.run_isolated_with_deadline",
                return_value=run_result,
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


class WorkerServiceTests(unittest.TestCase):
    def test_worker_runs_each_batch_inside_the_hard_deadline_boundary(self) -> None:
        observed: dict[str, object] = {}

        def run_inline(target, *, timeout_seconds):
            observed["timeout_seconds"] = timeout_seconds
            return target()

        with (
            patch("mempalace_atrium.worker_service.PostgresStore") as store_type,
            patch("mempalace_atrium.worker_service._run_worker_batch") as batch,
            patch(
                "mempalace_atrium.worker_service.run_isolated_with_deadline",
                side_effect=run_inline,
            ) as isolated,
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
        isolated.assert_called_once()
        self.assertEqual(observed["timeout_seconds"], 12.5)
        batch.assert_called_once_with(
            "postgresql://test",
            qdrant_url="http://127.0.0.1:6339",
            qdrant_api_key="test-token",
            alias="mempalace-atrium-stage--serving",
            collection_prefix="mempalace-atrium-stage--generation",
            embedding_model="deterministic",
            embedding_device="cpu",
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
            patch("mempalace_atrium.worker_service.load_chroma_minilm") as load_model,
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
                "mempalace_atrium.worker_service.load_chroma_minilm",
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
        load_model.assert_called_once_with(device="coreml")
        self.assertEqual(
            provider.embed_documents.call_args_list,
            [unittest.mock.call(["first", "second"]), unittest.mock.call(["third"])],
        )
        self.assertEqual(observed["first_vectors"], [[1.0], [2.0]])
        self.assertEqual(observed["second_vectors"], [[3.0]])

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


if __name__ == "__main__":
    unittest.main()
