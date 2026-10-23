from __future__ import annotations

import json
import os
import secrets
import string
import subprocess
import sys
import time
import uuid

import pytest
psycopg = pytest.importorskip("psycopg")
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from mempalace_atrium.maintenance import run_maintenance
from mempalace_atrium.errors import OperationConflict
from mempalace_atrium.models import SubmitRequest
from mempalace_atrium.postgres import PostgresStore


_BASE_DSN = os.environ.get("ATRIUM_TEST_PG_DSN")


def _temporary_dsn(value: str) -> dict[str, str]:
    parts = conninfo_to_dict(value)
    host = parts.get("host", "")
    if not host.startswith("/tmp/atrium-opt-pg-") or parts.get("port") != "55438":
        raise ValueError("ATRIUM_TEST_PG_DSN must use the authorized temporary Unix socket")
    return parts


if _BASE_DSN:
    _temporary_dsn(_BASE_DSN)


@pytest.fixture
def pg_schema():
    if not _BASE_DSN:
        pytest.skip("ATRIUM_TEST_PG_DSN is unset")
    _temporary_dsn(_BASE_DSN)
    schema = f"maintenance_test_{uuid.uuid4().hex}"
    with psycopg.connect(_BASE_DSN, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
    scoped_dsn = make_conninfo(_BASE_DSN, options=f"-c search_path={schema}")
    try:
        PostgresStore(scoped_dsn).apply_migrations()
        yield scoped_dsn
    finally:
        with psycopg.connect(_BASE_DSN, autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def _insert_operation(conn, operation_id: str, payload: dict, *, sequence: int) -> None:
    conn.execute(
        """
        INSERT INTO operations (
            operation_id, principal, producer, operation_type, target_memory_id,
            payload_hash, payload_json, payload_bytes, canonical_sequence, state
        ) VALUES (%s, 'test', 'test', 'upsert', %s, %s, %s, %s, %s, 'visible')
        """,
        (operation_id, f"memory-{operation_id}", "a" * 64, json.dumps(payload), 123, sequence),
    )
    conn.execute(
        """
        INSERT INTO memory_revisions (
            memory_id, revision, operation_id, content, content_hash,
            extractor_version, canonical_sequence
        ) VALUES (%s, 1, %s, 'canonical content', %s, 'test', %s)
        """,
        (f"memory-{operation_id}", operation_id, "b" * 64, sequence),
    )


class TestStorageMaintenance:
    def test_cli_defaults_to_read_only_report(self, pg_schema):
        completed = subprocess.run(
            [sys.executable, "-m", "mempalace_atrium.maintenance", "--dsn", pg_schema],
            check=True,
            capture_output=True,
            text=True,
        )
        report = json.loads(completed.stdout)
        assert report["applied"] is False
        assert report["compacted"] is False
        assert report["cleared_payload_rows"] == 0

    def test_report_is_read_only_apply_clears_only_duplicate_payload_and_repeats_as_noop(self, pg_schema):
        with psycopg.connect(pg_schema) as conn:
            _insert_operation(conn, "history", {"large": "payload"}, sequence=1)
            conn.execute(
                "INSERT INTO operations (operation_id, principal, producer, operation_type, target_memory_id, payload_hash, payload_json, payload_bytes, canonical_sequence, state) VALUES ('uncommitted', 'test', 'test', 'upsert', 'missing-revision', %s, %s, 12, 2, 'accepted')",
                ("c" * 64, json.dumps({"keep": True})),
            )
            conn.execute(
                "INSERT INTO operation_receipts (operation_id, response_json) VALUES ('history', '{\"ok\":true}')"
            )
            before = conn.execute(
                "SELECT payload_hash, payload_bytes, payload_json, (SELECT count(*) FROM memory_revisions), (SELECT response_json FROM operation_receipts WHERE operation_id='history') FROM operations WHERE operation_id='history'"
            ).fetchone()

        report = run_maintenance(pg_schema)
        assert report["eligible_payload_rows"] == 1
        assert report["cleared_payload_rows"] == 0
        with psycopg.connect(pg_schema) as conn:
            unchanged = conn.execute(
                "SELECT payload_hash, payload_bytes, payload_json, (SELECT count(*) FROM memory_revisions), (SELECT response_json FROM operation_receipts WHERE operation_id='history') FROM operations WHERE operation_id='history'"
            ).fetchone()
        assert before == unchanged

        applied = run_maintenance(pg_schema, apply=True)
        assert applied["cleared_payload_rows"] == 1
        with psycopg.connect(pg_schema) as conn:
            cleaned = conn.execute(
                "SELECT payload_hash, payload_bytes, payload_json FROM operations WHERE operation_id='history'"
            ).fetchone()
            untouched = conn.execute(
                "SELECT payload_json FROM operations WHERE operation_id='uncommitted'"
            ).fetchone()[0]
            revision_count = conn.execute("SELECT count(*) FROM memory_revisions").fetchone()[0]
            receipt = conn.execute(
                "SELECT response_json FROM operation_receipts WHERE operation_id='history'"
            ).fetchone()[0]
        assert cleaned == (before[0], before[1], {})
        assert untouched == {"keep": True}
        assert revision_count == 1
        assert receipt == {"ok": True}
        repeated = run_maintenance(pg_schema, apply=True)
        assert repeated["cleared_payload_rows"] == 0
        assert repeated["pruned_generations"] == 0

    def test_cleared_payload_preserves_canonical_history_and_idempotency(self, pg_schema):
        store = PostgresStore(pg_schema)
        request = SubmitRequest(
            operation_id="replay-check",
            memory_id="canonical-memory",
            content="canonical body",
            metadata={"source": "test"},
            principal="test",
            producer="test",
            extractor_version="test",
        )
        store.submit(request)
        with psycopg.connect(pg_schema) as conn:
            conn.execute(
                "UPDATE operations SET payload_json = %s::jsonb WHERE operation_id = 'replay-check'",
                (json.dumps(request.payload()),),
            )
            before = conn.execute(
                "SELECT memory_id, revision, parent_revision, operation_id, content, metadata_json, content_hash, tombstone, canonical_sequence, extractor_version FROM memory_revisions"
            ).fetchall()
            operation_before = conn.execute(
                "SELECT payload_hash, payload_bytes FROM operations WHERE operation_id='replay-check'"
            ).fetchone()
            receipt_before = conn.execute(
                "SELECT response_json FROM operation_receipts WHERE operation_id='replay-check'"
            ).fetchone()

        assert run_maintenance(pg_schema, apply=True)["cleared_payload_rows"] == 1
        replay = store.submit(request)
        assert replay.replayed is True
        with pytest.raises(OperationConflict):
            store.submit(SubmitRequest(
                operation_id="replay-check",
                memory_id="canonical-memory",
                content="conflicting body",
                metadata={"source": "test"},
                principal="test",
                producer="test",
                extractor_version="test",
            ))

        with psycopg.connect(pg_schema) as conn:
            after = conn.execute(
                "SELECT memory_id, revision, parent_revision, operation_id, content, metadata_json, content_hash, tombstone, canonical_sequence, extractor_version FROM memory_revisions"
            ).fetchall()
            operation_after = conn.execute(
                "SELECT payload_hash, payload_bytes FROM operations WHERE operation_id='replay-check'"
            ).fetchone()
            receipt_after = conn.execute(
                "SELECT response_json FROM operation_receipts WHERE operation_id='replay-check'"
            ).fetchone()
        assert after == before
        assert operation_after == operation_before
        assert receipt_after == receipt_before

    def test_old_style_payload_insert_still_satisfies_not_null_column(self, pg_schema):
        with psycopg.connect(pg_schema) as conn:
            conn.execute(
                "INSERT INTO operations (operation_id, principal, producer, operation_type, target_memory_id, payload_hash, payload_json, payload_bytes, canonical_sequence, state) VALUES ('old-writer', 'test', 'test', 'upsert', 'old-memory', %s, '{\"legacy\":true}', 10, 1, 'accepted')",
                ("d" * 64,),
            )
            result = conn.execute(
                "SELECT payload_json, payload_json IS NOT NULL FROM operations WHERE operation_id='old-writer'"
            ).fetchone()
        assert result == ({"legacy": True}, True)

    def test_pruning_keeps_latest_rollback_checkpoint_references_and_live_statuses(self, pg_schema):
        with psycopg.connect(pg_schema) as conn:
            generations = [
                ("old-unreferenced", "superseded", "2025-01-01T00:00:00Z"),
                ("rollback", "superseded", "2025-01-02T00:00:00Z"),
                ("referenced", "superseded", "2024-12-31T00:00:00Z"),
                ("serving", "serving", None),
                ("candidate", "candidate", None),
                ("validated", "validated", None),
                ("promoting", "promoting", None),
                ("rejected", "rejected", None),
            ]
            for generation_id, status, promoted_at in generations:
                conn.execute(
                    "INSERT INTO index_generations (generation_id, source_sequence, manifest_json, validation_status, promoted_at, collection_name, snapshot_name) VALUES (%s, 1, '{}', %s, %s, %s, %s)",
                    (generation_id, status, promoted_at, f"collection-{generation_id}", f"snapshot-{generation_id}"),
                )
            conn.execute(
                "INSERT INTO qdrant_projection_state (alias, checkpoint_generation_id, collection_name, applied_through_sequence) VALUES ('test-alias', 'referenced', 'collection', 1)"
            )

        report = run_maintenance(pg_schema, apply=True)
        assert report["pruned_generations"] == 1
        assert report["pruned_qdrant_artifacts"] == [{
            "generation_id": "old-unreferenced",
            "collection_name": "collection-old-unreferenced",
            "snapshot_name": "snapshot-old-unreferenced",
        }]
        with psycopg.connect(pg_schema) as conn:
            remaining = dict(conn.execute("SELECT generation_id, validation_status FROM index_generations").fetchall())
        assert "old-unreferenced" not in remaining
        assert set(remaining) == {item[0] for item in generations} - {"old-unreferenced"}
        assert run_maintenance(pg_schema, apply=True)["pruned_generations"] == 0

    def test_maintenance_stops_waiting_for_a_busy_generation_table(self, pg_schema):
        # The server-side timeout also bounds a broken client-side implementation.
        with psycopg.connect(pg_schema) as blocker:
            blocker.execute("LOCK TABLE index_generations IN SHARE ROW EXCLUSIVE MODE")
            started = time.monotonic()
            dsn = make_conninfo(pg_schema, options=conninfo_to_dict(pg_schema)["options"] + " -c statement_timeout=7000")
            with pytest.raises(psycopg.errors.LockNotAvailable):
                run_maintenance(dsn, apply=True)
            assert time.monotonic() - started < 6.5

    def test_compact_reports_relation_bytes_and_shrinks_cleared_payload_storage(self, pg_schema):
        rng = secrets.SystemRandom()
        large_value = "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(1_000_000))
        with psycopg.connect(pg_schema) as conn:
            for sequence in range(1, 5):
                _insert_operation(conn, f"large-{sequence}", {"copy": large_value}, sequence=sequence)

        completed = subprocess.run(
            [sys.executable, "-m", "mempalace_atrium.maintenance", "--dsn", pg_schema, "--apply", "--compact"],
            check=True, capture_output=True, text=True,
        )
        report = json.loads(completed.stdout)
        assert report["cleared_payload_rows"] == 4
        assert report["compacted"] is True
        assert report["relation_bytes_after"]["operations"] < report["relation_bytes_before"]["operations"]
        with pytest.raises(ValueError):
            run_maintenance(pg_schema, compact=True)
