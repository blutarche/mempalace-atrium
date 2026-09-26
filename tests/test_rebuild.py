from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from mempalace_atrium import rebuild


class RebuildCommandTests(unittest.TestCase):
    def test_main_rebuilds_from_canonical_postgres_and_reports_metadata(self) -> None:
        store = SimpleNamespace(apply_migrations=lambda: None)
        candidate = SimpleNamespace(
            generation_id="generation-123",
            source_sequence=42,
            records={"memory": "record"},
            collection_name="mempalace-live-generation-123",
        )
        snapshot = SimpleNamespace(
            snapshot_name="generation-123.snapshot",
            snapshot_checksum="abc123",
            snapshot_size=1234,
        )
        backend = SimpleNamespace()
        def rebuild_from_postgres(received_store, projection, deadline_seconds):
            self.assertIs(received_store, store)
            self.assertIsInstance(projection, rebuild.ProjectionManager)
            self.assertEqual(deadline_seconds, 7.0)
            return candidate, snapshot

        backend.rebuild_from_postgres = rebuild_from_postgres
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary:
            token_file = Path(temporary) / "qdrant-token"
            token_file.write_text("synthetic-qdrant-api-key-for-tests")
            token_file.chmod(0o600)
            with (
                patch.object(rebuild, "PostgresStore", return_value=store),
                patch.object(rebuild, "QdrantProjectionBackend", return_value=backend) as backend_class,
                redirect_stdout(stdout),
            ):
                code = rebuild.main(
                    [
                        "--dsn",
                        "postgresql://example/stage",
                        "--qdrant-url",
                        "http://127.0.0.1:6337",
                        "--qdrant-api-key-file",
                        str(token_file),
                        "--collection-prefix",
                        "mempalace-atrium-stage--generation",
                        "--embedding-model",
                        "deterministic",
                        "--deadline-seconds",
                        "7",
                    ]
                )

        self.assertEqual(code, 0)
        backend_class.assert_called_once_with(
            "http://127.0.0.1:6337",
            alias="mempalace-atrium--serving",
            collection_prefix="mempalace-atrium-stage--generation",
            api_key="synthetic-qdrant-api-key-for-tests",
            timeout_seconds=7.0,
            vectorizer=None,
        )
        self.assertEqual(
            json.loads(stdout.getvalue()),
            {
                "collection_name": "mempalace-live-generation-123",
                "generation_id": "generation-123",
                "records": 1,
                "snapshot_checksum": "abc123",
                "snapshot_name": "generation-123.snapshot",
                "snapshot_size": 1234,
                "source_sequence": 42,
                "status": "serving",
            },
        )


if __name__ == "__main__":
    unittest.main()
