from __future__ import annotations

import hashlib
import http.client
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from mempalace_atrium.api import MemoryAPI
from mempalace_atrium.hashing import canonical_json
from mempalace_atrium.models import SearchHit, SubmitRequest
from mempalace_atrium.postgres import PostgresStore
from mempalace_atrium.projection import ProjectionManager
from mempalace_atrium.service import build_api, make_server
from mempalace_atrium.store import InMemoryPostgres


@pytest.fixture
def database():
    dsn = os.environ.get("ATRIUM_TEST_PG_DSN")
    if not dsn:
        pytest.skip("ATRIUM_TEST_PG_DSN must point to a disposable local PostgreSQL")
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    settings = conninfo_to_dict(dsn)
    assert settings.get("host", "").startswith("/tmp/atrium-opt-pg-")
    schema = "test_" + uuid.uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")

    def connect():
        return psycopg.connect(dsn, options=f"-c search_path={schema},pg_catalog")

    store = PostgresStore(connection_factory=connect)
    store.apply_migrations()
    try:
        yield store, connect
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def test_postgres_filters_and_counts_match_the_in_memory_contract(database):
    store, _connect = database
    fake = InMemoryPostgres()
    for index, metadata in enumerate((
        {"wing": "a", "room": "one", "filed_at": "2026-01-03T00:00:00"},
        {"wing": "a", "room": "two", "filed_at": "2026-01-03T00:00:00Z"},
        {"wing": "b", "room": "one", "filed_at": "invalid"},
        {"wing": "b", "room": "one", "filed_at": "yesterday"},
        {"wing": None, "room": ""},
        {"wing": False, "room": 0},
        {"wing": "a", "room": "one", "filed_at": "2026-W01-1"},
        {"wing": "a", "room": "one", "filed_at": "2026W011"},
        {"wing": "a", "room": "one", "filed_at": "2026-01-03X12:30:00"},
        {"wing": "a", "room": "one", "filed_at": "2026-01-03T24:00:00"},
        {"wing": "a", "room": "one", "filed_at": 20260103},
    )):
        request = SubmitRequest(operation_id=f"op-{index}", memory_id=f"id-{index}", content="memory", metadata=metadata)
        store.submit(request)
        fake.submit(request)
    assert store.compatibility_summary() == fake.compatibility_summary()
    for filters in ({}, {"wing": "a"}, {"wing": "b", "offset": 10},
                    {"since": datetime(2025, 12, 29, tzinfo=timezone.utc),
                     "before": datetime(2025, 12, 30, tzinfo=timezone.utc)},
                    {"since": datetime(2026, 1, 3, tzinfo=timezone.utc),
                     "before": datetime(2026, 1, 4, tzinfo=timezone.utc)}):
        actual, actual_count = store.compatibility_list_records(limit=2, **filters)
        expected, expected_count = fake.compatibility_list_records(limit=2, **filters)
        assert actual_count == expected_count
        assert [row.memory_id for row in actual] == [row.memory_id for row in expected]


def test_diary_unicode_agent_and_timestamp_order_match_python(database):
    store, _connect = database
    fake = InMemoryPostgres()
    for index, agent in enumerate(("İ", "Ä", "i\u0307")):
        request = SubmitRequest(operation_id=f"diary-{index}", content="diary", metadata={
            "room": "diary", "agent": agent, "filed_at": f"2026-01-0{index + 1}T00:00:00Z",
        })
        store.submit(request)
        fake.submit(request)
    actual, count = store.compatibility_list_records(room="diary", agent="i\u0307", diary_order=True, limit=1)
    expected, expected_count = fake.compatibility_list_records(room="diary", agent="i\u0307", diary_order=True, limit=1)
    assert count == expected_count
    assert [row.canonical_sequence for row in actual] == [row.canonical_sequence for row in expected]


def test_new_operations_do_not_keep_an_unused_request_copy(database):
    store, connect = database
    request = SubmitRequest(operation_id="write", memory_id="memory", content="durable text", metadata={"origin": "test"})
    result = store.submit(request)
    with connect() as conn:
        payload, size = conn.execute("SELECT payload_json, payload_bytes FROM operations").fetchone()
    assert payload == {}
    assert size > len(request.content)
    assert store.get_memory("memory").content == request.content
    assert store.get_memory("memory", revision=1).metadata == request.metadata
    assert store.submit(request).replayed
    assert store.get_operation("write").canonical_sequence == result.canonical_sequence


def test_health_handles_a_pending_postgres_timestamp(database):
    store, _connect = database
    store.submit(SubmitRequest(operation_id="pending", content="pending content"))
    health = MemoryAPI(store, ProjectionManager()).memory_health()
    assert health["queue"]["records"] == 1
    assert health["queue"]["oldest_age_seconds"] >= 0


def test_advisory_lock_does_not_hold_an_idle_transaction(database):
    store, connect = database
    with store.projection_lock("test-alias") as acquired:
        assert acquired
        with connect() as conn:
            state, = conn.execute("""
                SELECT a.state FROM pg_stat_activity AS a
                JOIN pg_locks AS l ON l.pid = a.pid
                WHERE l.locktype = 'advisory' AND l.granted
                  AND a.pid <> pg_backend_pid()
            """).fetchone()
        assert state == "idle"
        with store.projection_lock("test-alias") as second:
            assert not second
    with store.projection_lock("test-alias") as acquired_again:
        assert acquired_again


def test_http_mcp_hot_paths_use_bounded_database_results(database):
    store, _connect = database
    api = MemoryAPI(store, ProjectionManager())
    server = make_server(api, port=0, bearer_token="synthetic-local-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=3)
    try:
        with patch.object(store, "current_records", side_effect=AssertionError("full corpus read")):
            for name, arguments in (
                ("mempalace_add_drawer", {"wing": "test", "room": "verified", "content": "bounded local write"}),
                ("mempalace_status", {}),
                ("mempalace_list_drawers", {"limit": 1}),
            ):
                body = {"jsonrpc": "2.0", "id": name, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
                connection.request("POST", "/mcp", json.dumps(body), {"Authorization": "Bearer synthetic-local-token", "Content-Type": "application/json"})
                response = connection.getresponse()
                raw = response.read()
                result = json.loads(raw)
                assert response.status == 200
                assert not result["result"]["isError"], result
                assert len(raw) < 4000
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_semantic_candidates_are_checked_in_one_batch():
    store = InMemoryPostgres()
    for index in range(3):
        store.submit(SubmitRequest(operation_id=f"op-{index}", memory_id=f"id-{index}", content=f"content-{index}"))
    records = [store.get_memory(f"id-{index}") for index in range(3)]
    hits = [SearchHit(row.memory_id, row.revision, row.content, row.metadata, 1.0, row.canonical_sequence, "qdrant") for row in records]
    store.submit(SubmitRequest(operation_id="change", memory_id="id-1", content="new content", expected_revision=1))
    store.submit(SubmitRequest(operation_id="delete", memory_id="id-2", content="", tombstone=True, expected_revision=1))
    api = MemoryAPI(store, ProjectionManager())
    with patch.object(store, "get_memory", side_effect=AssertionError("per-hit database read")):
        assert api._current_semantic_hits(hits) == [hits[0]]


def test_qdrant_outage_finds_old_canonical_matches_beyond_the_scan_budget(database):
    store, _connect = database
    target = store.submit(SubmitRequest(operation_id="old-target", content="saffron fallback"))
    for index in range(105):
        store.submit(SubmitRequest(operation_id=f"newer-{index}", content="unrelated memory"))

    class UnavailableBackend:
        def search(self, *_args, **_kwargs):
            raise RuntimeError("synthetic outage")

    with (
        patch("mempalace_atrium.service.PostgresStore", return_value=store),
        patch.object(store, "serving_projection_state", return_value={"collection_name": "test-collection"}),
        patch.object(store, "current_records", side_effect=AssertionError("full corpus read")),
        patch.object(store, "serving_generation_candidate_metadata", side_effect=AssertionError("full manifest read")),
        patch("mempalace_atrium.service.QdrantProjectionBackend", return_value=UnavailableBackend()),
    ):
        api = build_api("synthetic", qdrant_url="http://synthetic", qdrant_api_key="synthetic")
        found = api.memory_search("saffron", canonical_scan_budget=100)
    assert [hit.memory_id for hit in found.hits] == [target.memory_id]
    assert found.error_code == "QDRANT_UNAVAILABLE"


def _manifest_hash(manifest):
    return hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()


def _serving_generation(store):
    store.submit(SubmitRequest(
        operation_id="generation-op",
        memory_id="generation-memory",
        content="generation content",
        metadata={"room": "verified"},
    ))
    candidate = ProjectionManager().build_candidate(store)
    candidate.collection_name = "generation-collection"
    store.save_generation(candidate)
    store.mark_generation_validated(candidate)
    store.mark_generation_serving(candidate)
    return candidate


def test_generation_row_stores_manifest_hash_without_a_manifest_copy(database):
    store, connect = database
    candidate = _serving_generation(store)
    with connect() as conn:
        row = conn.execute(
            "SELECT manifest_json, manifest_hash FROM index_generations WHERE generation_id = %s",
            (candidate.generation_id,),
        ).fetchone()
    assert row == (None, _manifest_hash(candidate.manifest))
    store.save_generation(candidate)
    candidate.manifest = {}
    with pytest.raises(ValueError, match="immutable"):
        store.save_generation(candidate)


def test_restart_restores_serving_generation_from_manifest_hash(database):
    store, _connect = database
    candidate = _serving_generation(store)
    metadata = store.serving_generation_candidate_metadata()
    assert "manifest" not in metadata
    with patch("mempalace_atrium.service.PostgresStore", return_value=store):
        api = build_api("synthetic")
    serving = api.projection.serving_generation()
    assert serving is not None
    assert serving.generation_id == candidate.generation_id
    assert serving.source_sequence == candidate.source_sequence
    assert serving.manifest == candidate.manifest
    assert serving.records == candidate.records


def test_restore_rejects_records_changed_under_the_same_watermark(database):
    store, connect = database
    _serving_generation(store)
    with connect() as conn:
        conn.execute(
            "UPDATE memory_revisions SET metadata_json = %s::jsonb WHERE memory_id = 'generation-memory'",
            (json.dumps({"room": "tampered"}),),
        )
    projection = ProjectionManager()
    assert projection.restore_serving_generation(store, store.serving_generation_candidate_metadata()) is None
    assert projection.serving_generation() is None


def test_legacy_generation_row_with_a_manifest_copy_still_restores(database):
    store, connect = database
    store.submit(SubmitRequest(operation_id="legacy-op", memory_id="legacy-memory", content="legacy content"))
    candidate = ProjectionManager().build_candidate(store)
    candidate.collection_name = "legacy-collection"
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO index_generations (
                generation_id, source_sequence, manifest_json, collection_name,
                manifest_hash, validation_status, promoted_at
            ) VALUES (%s, %s, %s::jsonb, %s, %s, 'serving', now())
            """,
            (
                candidate.generation_id,
                candidate.source_sequence,
                json.dumps(candidate.manifest),
                candidate.collection_name,
                _manifest_hash(candidate.manifest),
            ),
        )
    restored = ProjectionManager().restore_serving_generation(store, store.serving_generation_candidate_metadata())
    assert restored is not None
    assert restored.generation_id == candidate.generation_id
    assert restored.records == candidate.records
    store.save_generation(candidate)


def test_migration_008_clears_persisted_generation_manifests(database):
    store, connect = database
    with connect() as conn:
        conn.execute("DELETE FROM schema_migrations WHERE version = '008_drop_generation_manifest_copy.sql'")
        conn.execute("ALTER TABLE index_generations ALTER COLUMN manifest_json SET NOT NULL")
        conn.execute(
            "INSERT INTO index_generations (generation_id, source_sequence, manifest_json, manifest_hash, validation_status) VALUES ('pre-008', 1, %s::jsonb, %s, 'superseded')",
            (json.dumps({"memory\x1f1": {"memory_id": "memory", "revision": 1}}), "a" * 64),
        )
    store.apply_migrations()
    with connect() as conn:
        row = conn.execute(
            "SELECT manifest_json, manifest_hash FROM index_generations WHERE generation_id = 'pre-008'"
        ).fetchone()
        nullable, = conn.execute(
            """
            SELECT is_nullable FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'index_generations' AND column_name = 'manifest_json'
            """
        ).fetchone()
    assert row == (None, "a" * 64)
    assert nullable == "YES"
