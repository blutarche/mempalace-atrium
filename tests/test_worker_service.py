from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from mempalace_atrium.models import WorkerRun
from mempalace_atrium.worker_service import run_worker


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


if __name__ == "__main__":
    unittest.main()
