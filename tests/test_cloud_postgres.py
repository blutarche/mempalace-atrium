from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from mempalace_atrium.api import MemoryAPI
from mempalace_atrium.errors import (
    AmbiguousResponse,
    ExpectedRevisionConflict,
    OperationConflict,
    QueueFull,
)
from mempalace_atrium.hashing import canonical_json, content_hash
from mempalace_atrium.models import QueueLimits, SearchHit, SubmitRequest
from mempalace_atrium.postgres import MIGRATION_DIR, PostgresStore
from mempalace_atrium.projection import ProjectionManager
from mempalace_atrium.service import build_api, make_server
from mempalace_atrium.store import InMemoryPostgres


@contextmanager
def _disposable_schema():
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

    try:
        yield PostgresStore(connection_factory=connect), connect
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture
def database():
    with _disposable_schema() as (store, connect):
        store.apply_migrations()
        yield store, connect


@pytest.fixture
def pre_pointer_database(tmp_path):
    """A schema migrated only through 008, before memory_current became a pointer."""
    legacy = tmp_path / "migrations"
    legacy.mkdir()
    for path in sorted(MIGRATION_DIR.glob("*.sql")):
        if path.name < "009":
            shutil.copy(path, legacy / path.name)
    with _disposable_schema() as (store, connect):
        with patch("mempalace_atrium.postgres.MIGRATION_DIR", legacy):
            store.apply_migrations()
        yield store, connect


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


def test_semantic_candidates_drop_stale_tombstoned_superseded_and_mismatched_hits():
    store = InMemoryPostgres()
    for name in ("ok", "super", "gone", "badhash", "badseq"):
        store.submit(SubmitRequest(operation_id=f"op-{name}", memory_id=name, content=f"content-{name}"))
    records = {n: store.get_memory(n) for n in ("ok", "super", "gone", "badhash", "badseq")}

    def hit(name, **over):
        r = records[name]
        fields = dict(content=r.content, revision=r.revision, sequence=r.canonical_sequence)
        fields.update(over)
        return SearchHit(r.memory_id, fields["revision"], fields["content"], r.metadata, 1.0, fields["sequence"], "qdrant")

    hits = [
        hit("ok"), hit("super"), hit("gone"), hit("badhash", content="other"),
        hit("badseq", sequence=records["badseq"].canonical_sequence + 99),
        SearchHit("unknown", 1, "x", {}, 1.0, 1, "qdrant"),
    ]
    store.submit(SubmitRequest(operation_id="change", memory_id="super", content="new", expected_revision=1))
    store.submit(SubmitRequest(operation_id="delete", memory_id="gone", content="", tombstone=True, expected_revision=1))
    api = MemoryAPI(store, ProjectionManager())
    with patch.object(store, "get_memories", side_effect=AssertionError("full row read")):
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


def _head_and_revision(conn, memory_id, revision):
    head = conn.execute(
        "SELECT canonical_sequence, tombstone, content_hash, search_vector::text FROM memory_current WHERE memory_id = %s",
        (memory_id,),
    ).fetchone()
    expected = conn.execute(
        """
        SELECT canonical_sequence, tombstone, content_hash, to_tsvector('simple', content)::text
        FROM memory_revisions WHERE memory_id = %s AND revision = %s
        """,
        (memory_id, revision),
    ).fetchone()
    return head, expected


def test_memory_current_cannot_point_at_a_missing_revision(database):
    import psycopg

    store, connect = database
    store.submit(SubmitRequest(operation_id="pointer-1", memory_id="pointer", content="pointer body"))
    for statement in (
        "UPDATE memory_current SET revision = 99 WHERE memory_id = 'pointer'",
        "INSERT INTO memory_current (memory_id, revision) VALUES ('ghost', 1)",
    ):
        with connect() as conn:
            with pytest.raises(psycopg.errors.ForeignKeyViolation):
                conn.execute(statement)
            conn.rollback()
    with connect() as conn:
        conn.execute("ALTER TABLE memory_current DISABLE TRIGGER memory_current_from_revision")
        with pytest.raises(psycopg.errors.ForeignKeyViolation) as raised:
            conn.execute("UPDATE memory_current SET revision = 99 WHERE memory_id = 'pointer'")
        assert raised.value.diag.constraint_name == "memory_current_revision_fkey"
        conn.rollback()
    with connect() as conn:
        heads = conn.execute(
            """
            SELECT c.memory_id, c.revision, count(r.revision)
            FROM memory_current AS c
            LEFT JOIN memory_revisions AS r USING (memory_id, revision)
            GROUP BY 1, 2
            """
        ).fetchall()
    assert heads == [("pointer", 1, 1)]
    assert store.get_memory("pointer").content == "pointer body"


def test_head_fields_follow_the_revision_it_points_to(database):
    store, connect = database
    first = store.submit(SubmitRequest(
        operation_id="sync-1", memory_id="sync", content="Original Lantern words", metadata={"room": "one"},
    ))
    second = store.submit(SubmitRequest(
        operation_id="sync-2", memory_id="sync", content="", tombstone=True, expected_revision=1,
    ))
    with connect() as conn:
        conn.execute("UPDATE memory_current SET revision = 1 WHERE memory_id = 'sync'")
        head, expected = _head_and_revision(conn, "sync", 1)
    assert head == expected
    assert head[:2] == (first.canonical_sequence, False)
    record = store.get_memory("sync")
    assert (record.revision, record.parent_revision, record.operation_id, record.content, record.metadata) == (
        1, None, "sync-1", "Original Lantern words", {"room": "one"},
    )
    assert [hit.memory_id for hit in store.search_canonical("lantern")] == ["sync"]

    with connect() as conn:
        conn.execute(
            """
            UPDATE memory_current
            SET revision = 2, canonical_sequence = 0, tombstone = false, content_hash = %s,
                search_vector = to_tsvector('simple', 'forged')
            WHERE memory_id = 'sync'
            """,
            ("f" * 64,),
        )
        head, expected = _head_and_revision(conn, "sync", 2)
    assert head == expected
    assert head[:2] == (second.canonical_sequence, True)
    assert store.search_canonical("forged") == []
    assert store.search_canonical("lantern") == []


class _HookedCursor:
    def __init__(self, cursor, hook):
        self._cursor = cursor
        self._hook = hook

    def __enter__(self):
        self._cursor.__enter__()
        return self

    def __exit__(self, *exc):
        return self._cursor.__exit__(*exc)

    def execute(self, query, params=None):
        self._hook(query)
        return self._cursor.execute(query, params)

    def __getattr__(self, name):
        return getattr(self._cursor, name)


class _HookedConnection:
    def __init__(self, connection, hook):
        self._connection = connection
        self._hook = hook

    def __enter__(self):
        self._connection.__enter__()
        return self

    def __exit__(self, *exc):
        return self._connection.__exit__(*exc)

    def cursor(self):
        return _HookedCursor(self._connection.cursor(), self._hook)

    def __getattr__(self, name):
        return getattr(self._connection, name)


def _race_first_writes(store, connect, first_request, second_request):
    """Pause the first writer after it read the missing head; run the second meanwhile."""
    paused, release = threading.Event(), threading.Event()

    def pause_before_sequence(query):
        if "nextval('memory_commit_seq')" in query and not paused.is_set():
            paused.set()
            assert release.wait(10)

    holder = PostgresStore(connection_factory=lambda: _HookedConnection(connect(), pause_before_sequence))
    results, errors = {}, {}

    def write(name, writer, request):
        try:
            results[name] = writer.submit(request)
        except Exception as exc:  # recorded for the assertion below
            errors[name] = exc

    first = threading.Thread(target=write, args=("first", holder, first_request))
    first.start()
    assert paused.wait(10)
    second = threading.Thread(target=write, args=("second", store, second_request))
    second.start()
    deadline = time.monotonic() + 10
    while second.is_alive() and time.monotonic() < deadline:
        with connect() as conn:
            if conn.execute("SELECT count(*) FROM pg_locks WHERE NOT granted").fetchone()[0]:
                break
        time.sleep(0.01)
    release.set()
    first.join(10)
    second.join(10)
    return results, errors


def test_concurrent_first_writes_of_a_new_memory_serialize(database):
    store, connect = database
    results, errors = _race_first_writes(
        store,
        connect,
        SubmitRequest(operation_id="race-first", memory_id="race", content="first body"),
        SubmitRequest(operation_id="race-second", memory_id="race", content="second body"),
    )
    assert errors == {}
    assert (results["first"].revision, results["second"].revision) == (1, 2)
    assert not results["second"].replayed
    head = store.get_memory("race")
    assert (head.revision, head.parent_revision, head.operation_id, head.content) == (
        2, 1, "race-second", "second body",
    )
    assert [record.operation_id for record in store.current_records(watermark=results["first"].canonical_sequence)] == ["race-first"]


def test_concurrent_first_writes_of_one_operation_replay(database):
    store, connect = database
    request = SubmitRequest(operation_id="race-same", memory_id="race-same", content="same body")
    results, errors = _race_first_writes(store, connect, request, request)
    assert errors == {}
    assert results["second"].replayed
    assert (results["second"].revision, results["second"].canonical_sequence) == (
        results["first"].revision, results["first"].canonical_sequence,
    )
    assert store.get_memory("race-same").revision == 1


def _record_view(record):
    return (
        record.memory_id, record.revision, record.parent_revision, record.content,
        dict(record.metadata), record.content_hash, record.tombstone, record.operation_id,
        record.canonical_sequence, record.extractor_version, record.embedding_model_version,
        record.preprocessing_version,
    )


_HEAD_WRITES = (
    SubmitRequest(operation_id="h-1", memory_id="alpha", content="first alpha text", metadata={
        "wing": "a", "room": "one", "source_file": "a.md", "filed_at": "2026-01-01T00:00:00Z"}),
    SubmitRequest(operation_id="h-2", memory_id="beta", content="beta harbor text", metadata={
        "wing": "b", "room": "one", "hall": "h", "agent": "Tester", "filed_at": "2026-01-02T00:00:00Z"}),
    SubmitRequest(operation_id="h-3", memory_id="alpha", content="second alpha text", expected_revision=1, metadata={
        "wing": "a", "room": "two", "source_file": "a.md", "filed_at": "2026-01-03T00:00:00Z"}),
    SubmitRequest(operation_id="h-4", memory_id="gamma", content="gamma \u00fcber caf\u00e9 alpha", metadata={
        "wing": "a", "room": "one", "agent": "tester", "filed_at": "2026-01-04T00:00:00Z"},
        embedding_model_version="embed-v1", preprocessing_version="prep-v1"),
    SubmitRequest(operation_id="h-5", memory_id="beta", content="", tombstone=True, expected_revision=1),
    SubmitRequest(operation_id="h-6", memory_id="delta", content="second alpha text", metadata={
        "wing": "b", "room": "two"}),
)

_LIST_FILTERS = (
    {}, {"wing": "a"}, {"room": "one"}, {"source_file": "a.md"}, {"wing": "b", "room": "two"},
    {"content_digest": content_hash("second alpha text")}, {"agent": "tester"},
    {"agent": "tester", "diary_order": True}, {"diary_order": True, "limit": 2},
    {"since": datetime(2026, 1, 2, tzinfo=timezone.utc)},
    {"before": datetime(2026, 1, 3, tzinfo=timezone.utc), "limit": 1},
    {"limit": 1, "offset": 1}, {"limit": 2}, {"wing": "a", "limit": 1, "offset": 5},
)


def test_head_reads_over_revisions_and_tombstones_match_the_in_memory_contract(database):
    store, _connect = database
    fake = InMemoryPostgres()
    for request in _HEAD_WRITES:
        store.submit(request)
        fake.submit(request)
    ids = ["alpha", "beta", "gamma", "delta", "missing"]
    assert [_record_view(r) for r in store.current_records()] == [_record_view(r) for r in fake.current_records()]
    assert [_record_view(r) for r in store.current_records(watermark=3)] == [
        _record_view(r) for r in fake.current_records(watermark=3)]
    assert {k: _record_view(v) for k, v in store.get_memories(ids).items()} == {
        k: _record_view(v) for k, v in fake.get_memories(ids).items()}
    assert store.current_versions(ids) == fake.current_versions(ids)
    assert store.current_versions([]) == fake.current_versions([]) == {}
    assert _record_view(store.get_memory("alpha", revision=1)) == _record_view(fake.get_memory("alpha", revision=1))
    assert _record_view(store.get_memory("beta")) == _record_view(fake.get_memory("beta"))
    assert store.compatibility_summary() == fake.compatibility_summary()
    assert store.compatibility_rooms() == fake.compatibility_rooms()
    assert store.compatibility_rooms("a") == fake.compatibility_rooms("a")
    for filters in _LIST_FILTERS:
        actual, actual_count = store.compatibility_list_records(**filters)
        expected, expected_count = fake.compatibility_list_records(**filters)
        assert actual_count == expected_count, filters
        assert [_record_view(r) for r in actual] == [_record_view(r) for r in expected], filters
    digest = content_hash("second alpha text")
    assert _record_view(store.compatibility_find_content_hash(digest)) == _record_view(
        fake.compatibility_find_content_hash(digest))
    assert store.compatibility_find_content_hash(content_hash("")) is None
    assert [(h.memory_id, h.revision) for h in store.search_canonical("")] == [
        (h.memory_id, h.revision) for h in fake.search_canonical("")]
    for query in ("alpha", "harbor", "\u00fcber"):
        assert {h.memory_id for h in store.search_canonical(query)} == {h.memory_id for h in fake.search_canonical(query)}


_LEGACY_SEARCH = (
    "SELECT memory_id, revision, content, metadata_json, canonical_sequence, "
    "ts_rank_cd(search_vector, plainto_tsquery('simple', %s)) AS score FROM memory_current "
    "WHERE NOT tombstone AND search_vector @@ plainto_tsquery('simple', %s) "
    "ORDER BY score DESC, canonical_sequence DESC LIMIT %s"
)
_SEARCH_QUERIES = ("lantern", "harbor lantern", "harbor", "\u00fcber caf\u00e9", "", "missing")


def _legacy_write(connect, request, revision, sequence):
    """Write one revision and head exactly as the pre-009 submit path did."""
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO operations (
                operation_id, principal, producer, operation_type, target_memory_id,
                payload_hash, payload_json, payload_bytes, canonical_sequence, state
            ) VALUES (%s, 'local', 'legacy', %s, %s, %s, '{}', 10, %s, 'accepted')
            """,
            (request.operation_id, request.operation_type, request.memory_id, "a" * 64, sequence),
        )
        values = (
            request.memory_id, revision, None if revision == 1 else revision - 1, request.operation_id,
            request.content, json.dumps(dict(request.metadata)), content_hash(request.content),
            request.tombstone, sequence, request.extractor_version,
            request.embedding_model_version, request.preprocessing_version,
        )
        conn.execute(
            """
            INSERT INTO memory_revisions (
                memory_id, revision, parent_revision, operation_id, content, metadata_json,
                content_hash, tombstone, canonical_sequence, extractor_version,
                embedding_model_version, preprocessing_version
            ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s)
            """,
            values,
        )
        conn.execute(
            """
            INSERT INTO memory_current (
                memory_id, revision, parent_revision, operation_id, content, metadata_json,
                content_hash, tombstone, canonical_sequence, created_at, extractor_version,
                embedding_model_version, preprocessing_version
            ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, now(), %s, %s, %s)
            ON CONFLICT (memory_id) DO UPDATE SET
                revision = EXCLUDED.revision, parent_revision = EXCLUDED.parent_revision,
                operation_id = EXCLUDED.operation_id, content = EXCLUDED.content,
                metadata_json = EXCLUDED.metadata_json, content_hash = EXCLUDED.content_hash,
                tombstone = EXCLUDED.tombstone, canonical_sequence = EXCLUDED.canonical_sequence,
                created_at = EXCLUDED.created_at, extractor_version = EXCLUDED.extractor_version,
                embedding_model_version = EXCLUDED.embedding_model_version,
                preprocessing_version = EXCLUDED.preprocessing_version
            """,
            values,
        )


def _populate_legacy(connect):
    writes = (
        SubmitRequest(operation_id="l-1", memory_id="m-alpha", content="Alpha lantern harbor", metadata={
            "wing": "a", "room": "one", "source_file": "a.md", "filed_at": "2026-01-01T00:00:00Z"}),
        SubmitRequest(operation_id="l-2", memory_id="m-beta", content="Beta harbor lights", metadata={
            "wing": "b", "room": "one", "hall": "h", "agent": "Tester", "filed_at": "2026-01-02T00:00:00Z"}),
        SubmitRequest(operation_id="l-3", memory_id="m-alpha", content="Alpha lantern lantern harbor revised", metadata={
            "wing": "a", "room": "two", "source_file": "a.md", "filed_at": "2026-01-03T00:00:00Z"}),
        SubmitRequest(operation_id="l-4", memory_id="m-gamma", content="Gamma lantern \u00fcber caf\u00e9 \u6f22\u5b57", metadata={
            "wing": "a", "room": "one", "agent": "tester"},
            embedding_model_version="embed-v1", preprocessing_version="prep-v1"),
        SubmitRequest(operation_id="l-5", memory_id="m-beta", content="", tombstone=True),
        SubmitRequest(operation_id="l-6", memory_id="m-delta", content="harbor harbor harbor lantern", metadata={
            "wing": "b", "room": "two"}),
        SubmitRequest(operation_id="l-7", memory_id="m-eps", content="Alpha lantern lantern harbor revised", metadata={
            "wing": "c"}),
    )
    revisions: dict[str, int] = {}
    for sequence, request in enumerate(writes, start=1):
        revisions[request.memory_id] = revisions.get(request.memory_id, 0) + 1
        _legacy_write(connect, request, revisions[request.memory_id], sequence)
    with connect() as conn:
        conn.execute("SELECT setval('memory_commit_seq', %s)", (len(writes),))


def _read_snapshot(store):
    ids = ["m-alpha", "m-beta", "m-gamma", "m-delta", "m-eps", "missing"]
    fingerprint = store.recovery_fingerprint()
    fingerprint.pop("migration_versions")
    return {
        "current": store.current_records(),
        "as_of": store.current_records(watermark=4),
        "get": [store.get_memory(memory_id) for memory_id in ids[:-1]],
        "get_revision": store.get_memory("m-alpha", revision=1),
        "get_many": store.get_memories(ids),
        "summary": store.compatibility_summary(),
        "rooms": (store.compatibility_rooms(), store.compatibility_rooms("a")),
        "lists": [store.compatibility_list_records(**filters) for filters in _LIST_FILTERS],
        "graph": sorted(store.compatibility_graph_counts(), key=repr),
        "hash": store.compatibility_find_content_hash(content_hash("Alpha lantern lantern harbor revised")),
        "search": [store.search_canonical(query) for query in _SEARCH_QUERIES],
        "fingerprint": fingerprint,
    }


def test_migration_009_preserves_heads_vectors_and_reads(pre_pointer_database):
    store, connect = pre_pointer_database
    _populate_legacy(connect)
    with connect() as conn:
        legacy_search = [
            conn.execute(_LEGACY_SEARCH, (query, query, 10)).fetchall() for query in _SEARCH_QUERIES if query
        ]
        vectors = conn.execute("SELECT memory_id, search_vector::text FROM memory_current ORDER BY memory_id").fetchall()
        revisions = conn.execute("SELECT * FROM memory_revisions ORDER BY memory_id, revision").fetchall()
        # The pre-009 reads were these same queries against the full head table.
        conn.execute("CREATE VIEW memory_current_full AS SELECT * FROM memory_current")
    before = _read_snapshot(store)
    with connect() as conn:
        conn.execute("DROP VIEW memory_current_full")
    assert len(before["current"]) == 5 and all(legacy_search[:4])
    assert [hit.memory_id for hit in before["search"][0]] == [row[0] for row in legacy_search[0]]

    store.apply_migrations()

    assert _read_snapshot(store) == before
    assert [
        [(h.memory_id, h.revision, h.content, dict(h.metadata), h.canonical_sequence, h.score) for h in hits]
        for hits in (store.search_canonical(query) for query in _SEARCH_QUERIES if query)
    ] == [
        [(row[0], row[1], row[2], row[3], row[4], float(row[5])) for row in rows] for rows in legacy_search
    ]
    with connect() as conn:
        assert conn.execute(
            "SELECT memory_id, search_vector::text FROM memory_current ORDER BY memory_id"
        ).fetchall() == vectors
        assert conn.execute("SELECT * FROM memory_revisions ORDER BY memory_id, revision").fetchall() == revisions
        columns = conn.execute(
            """
            SELECT column_name, is_generated FROM information_schema.columns
            WHERE table_schema = current_schema() AND table_name = 'memory_current'
            ORDER BY ordinal_position
            """
        ).fetchall()
        indexes = {row[0] for row in conn.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() AND tablename = 'memory_current'"
        ).fetchall()}
        constraints = {row[0] for row in conn.execute(
            "SELECT conname FROM pg_constraint WHERE conrelid = 'memory_current'::regclass AND contype IN ('p', 'u', 'f')"
        ).fetchall()}
    assert columns == [
        ("memory_id", "NEVER"), ("revision", "NEVER"), ("content_hash", "NEVER"),
        ("tombstone", "NEVER"), ("canonical_sequence", "NEVER"), ("search_vector", "NEVER"),
    ]
    assert indexes == {
        "memory_current_pkey", "memory_current_search_idx", "memory_current_sequence_idx",
        "memory_current_content_hash_idx",
    }
    assert constraints == {"memory_current_pkey", "memory_current_revision_fkey"}
    assert "009_memory_current_pointer.sql" in store.recovery_fingerprint()["migration_versions"]

    updated = store.submit(SubmitRequest(
        operation_id="post-009", memory_id="m-gamma", content="Gamma beacon", expected_revision=1,
    ))
    assert updated.revision == 2
    with connect() as conn:
        head, expected = _head_and_revision(conn, "m-gamma", 2)
    assert head == expected
    assert [hit.memory_id for hit in store.search_canonical("beacon")] == ["m-gamma"]
    assert "m-gamma" not in {hit.memory_id for hit in store.search_canonical("lantern")}


def test_migration_009_refuses_to_drop_a_head_that_differs_from_its_revision(pre_pointer_database):
    import psycopg

    store, connect = pre_pointer_database
    _populate_legacy(connect)
    with connect() as conn:
        conn.execute("UPDATE memory_current SET content = 'diverged' WHERE memory_id = 'm-delta'")
    with pytest.raises(psycopg.errors.RaiseException, match="1 head rows"):
        store.apply_migrations()
    with connect() as conn:
        applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
        content, = conn.execute("SELECT content FROM memory_current WHERE memory_id = 'm-delta'").fetchone()
    assert "009_memory_current_pointer.sql" not in applied
    assert content == "diverged"


def _watched_store(connect, calls, **kwargs):
    return PostgresStore(connection_factory=connect, after_commit=lambda: calls.append(1), **kwargs)


def test_after_commit_runs_once_after_a_new_submit_is_visible(database):
    _, connect = database
    seen = []

    def hook():
        with connect() as conn:
            seen.append(
                conn.execute(
                    "SELECT count(*) FROM operations WHERE operation_id = 'ac-new'"
                ).fetchone()[0]
            )

    store = PostgresStore(connection_factory=connect, after_commit=hook)
    result = store.submit(SubmitRequest(operation_id="ac-new", content="first write"))
    assert not result.replayed
    assert seen == [1]


def test_after_commit_does_not_run_on_an_idempotent_replay(database):
    _, connect = database
    calls = []
    store = _watched_store(connect, calls)
    request = SubmitRequest(operation_id="ac-replay", content="same body")
    assert not store.submit(request).replayed
    assert store.submit(request).replayed
    assert calls == [1]


def test_after_commit_does_not_run_on_a_concurrent_replay(database):
    _, connect = database
    calls = []
    request = SubmitRequest(operation_id="ac-race", memory_id="ac-race", content="same body")
    fast = _watched_store(connect, calls)
    paused, release = threading.Event(), threading.Event()

    def pause_before_sequence(query):
        if "nextval('memory_commit_seq')" in query and not paused.is_set():
            paused.set()
            assert release.wait(10)

    slow = PostgresStore(
        connection_factory=lambda: _HookedConnection(connect(), pause_before_sequence),
        after_commit=lambda: calls.append(1),
    )
    results = {}
    first = threading.Thread(target=lambda: results.update(first=slow.submit(request)))
    first.start()
    assert paused.wait(10)
    second = threading.Thread(target=lambda: results.update(second=fast.submit(request)))
    second.start()
    deadline = time.monotonic() + 10
    while second.is_alive() and time.monotonic() < deadline:
        with connect() as conn:
            if conn.execute("SELECT count(*) FROM pg_locks WHERE NOT granted").fetchone()[0]:
                break
        time.sleep(0.01)
    release.set()
    first.join(10)
    second.join(10)
    assert results["second"].replayed and not results["first"].replayed
    assert calls == [1]


def test_after_commit_does_not_run_when_the_submit_is_rejected(database):
    _, connect = database
    calls = []
    store = _watched_store(connect, calls)
    store.submit(SubmitRequest(operation_id="ac-base", memory_id="ac-memory", content="base"))
    assert calls == [1]

    with pytest.raises(ExpectedRevisionConflict):
        store.submit(
            SubmitRequest(
                operation_id="ac-stale", memory_id="ac-memory", content="stale", expected_revision=7
            )
        )
    with pytest.raises(OperationConflict):
        store.submit(SubmitRequest(operation_id="ac-base", content="different body"))
    with pytest.raises(RuntimeError, match="injected failure"):
        store.submit(
            SubmitRequest(operation_id="ac-fail", content="never committed"),
            simulate_commit_failure=True,
        )
    assert calls == [1]
    with connect() as conn:
        assert conn.execute(
            "SELECT count(*) FROM operations WHERE operation_id = 'ac-fail'"
        ).fetchone()[0] == 0


def test_after_commit_does_not_run_when_the_queue_is_full(database):
    _, connect = database
    calls = []
    store = _watched_store(connect, calls, queue_limits=QueueLimits(max_records=1))
    store.submit(SubmitRequest(operation_id="ac-q1", content="fills the queue"))
    with pytest.raises(QueueFull):
        store.submit(SubmitRequest(operation_id="ac-q2", content="rejected"))
    assert calls == [1]


def test_after_commit_runs_for_tombstones_and_each_batch_item(database):
    _, connect = database
    calls = []
    store = _watched_store(connect, calls)
    api = MemoryAPI(store, ProjectionManager())
    store.submit(SubmitRequest(operation_id="ac-live", memory_id="ac-gone", content="body"))
    store.submit(
        SubmitRequest(operation_id="ac-gone", memory_id="ac-gone", content="", tombstone=True)
    )
    assert calls == [1, 1]

    batch = [
        {"operation_id": "ac-b1", "content": "one"},
        {"operation_id": "ac-b2", "content": "two"},
        {"operation_id": "ac-b1", "content": "one"},
    ]
    outcome = api.memory_submit_batch(batch)
    assert (outcome["accepted"], outcome["replayed"]) == (2, 1)
    assert calls == [1, 1, 1, 1]


def test_after_commit_runs_when_the_response_is_lost_after_the_commit(database):
    _, connect = database
    calls = []
    store = _watched_store(connect, calls)
    with pytest.raises(AmbiguousResponse):
        store.submit(
            SubmitRequest(operation_id="ac-ambiguous", content="committed"),
            simulate_ambiguous_response=True,
        )
    assert calls == [1]


def test_a_failing_after_commit_never_changes_the_submit_result(database, caplog):
    _, connect = database

    def broken():
        raise OSError("wake file directory is missing")

    store = PostgresStore(connection_factory=connect, after_commit=broken)
    with caplog.at_level(logging.WARNING, logger="mempalace_atrium.postgres"):
        result = store.submit(SubmitRequest(operation_id="ac-broken", content="still committed"))
    assert (result.state, result.replayed) == ("accepted", False)
    assert store.get_memory(result.memory_id).content == "still committed"
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "still committed" not in warnings[0].getMessage()


def test_a_store_without_after_commit_submits_as_before(database):
    store, _ = database
    assert store.submit(SubmitRequest(operation_id="ac-none", content="plain")).state == "accepted"


def _promote_for_alias(store, alias, label):
    store.submit(SubmitRequest(
        operation_id=f"alias-op-{label}",
        memory_id=f"alias-memory-{label}",
        content=f"alias content {label}",
        metadata={"room": "verified"},
    ))
    candidate = ProjectionManager().build_candidate(store)
    candidate.collection_name = f"collection-{label}"
    store.save_generation(candidate)
    store.mark_generation_validated(candidate)
    store.mark_generation_promoting(candidate)
    store.activate_generation_and_projection_state(candidate, alias=alias)
    return candidate


def _statuses(connect):
    with connect() as conn:
        return dict(conn.execute("SELECT generation_id, validation_status FROM index_generations").fetchall())


def test_promoting_a_second_alias_keeps_the_first_alias_serving(database):
    store, connect = database
    live = _promote_for_alias(store, "live-alias", "live")
    new = _promote_for_alias(store, "new-alias", "new")
    assert _statuses(connect) == {live.generation_id: "serving", new.generation_id: "serving"}
    state = store.serving_projection_state("live-alias")
    assert state is not None and state["checkpoint_generation_id"] == live.generation_id
    assert store.serving_projection_state("new-alias")["checkpoint_generation_id"] == new.generation_id


def test_repromoting_an_alias_supersedes_only_its_own_previous_generation(database):
    store, connect = database
    live = _promote_for_alias(store, "live-alias", "live")
    new = _promote_for_alias(store, "new-alias", "new")
    live2 = _promote_for_alias(store, "live-alias", "live2")
    assert _statuses(connect) == {
        live.generation_id: "superseded",
        new.generation_id: "serving",
        live2.generation_id: "serving",
    }
    assert store.serving_projection_state("new-alias")["checkpoint_generation_id"] == new.generation_id


def test_serving_generation_metadata_follows_the_alias_checkpoint(database):
    store, _connect = database
    live = _promote_for_alias(store, "live-alias", "live")
    new = _promote_for_alias(store, "new-alias", "new")
    assert store.serving_generation_metadata("live-alias")["generation_id"] == live.generation_id
    assert store.serving_generation_metadata("new-alias")["generation_id"] == new.generation_id
    assert store.serving_generation_metadata("unknown-alias") is None
    assert store.serving_generation_metadata()["generation_id"] == new.generation_id


def test_cleanup_keeps_a_generation_checkpointed_by_any_alias(database):
    from mempalace_atrium.maintenance import run_maintenance

    store, connect = database
    first = _promote_for_alias(store, "live-alias", "one")
    second = _promote_for_alias(store, "live-alias", "two")
    third = _promote_for_alias(store, "live-alias", "three")
    with connect() as conn:
        # Point a second alias at the oldest superseded generation.
        conn.execute(
            "INSERT INTO qdrant_projection_state (alias, checkpoint_generation_id, collection_name, applied_through_sequence)"
            " VALUES ('other-alias', %s, 'collection-one', 1)",
            (first.generation_id,),
        )
    dsn = os.environ["ATRIUM_TEST_PG_DSN"]
    with connect() as conn:
        schema = conn.execute("SHOW search_path").fetchone()[0].split(",")[0]
    from psycopg.conninfo import make_conninfo

    run_maintenance(make_conninfo(dsn, options=f"-c search_path={schema}"), apply=True)
    remaining = _statuses(connect)
    assert first.generation_id in remaining
    assert third.generation_id in remaining
    assert remaining[third.generation_id] == "serving"


def _memory_candidate(label, sequence):
    return type("C", (), {
        "generation_id": f"gen-{label}",
        "source_sequence": sequence,
        "collection_name": f"collection-{label}",
    })()


def test_in_memory_store_keeps_independent_alias_states():
    store = InMemoryPostgres()
    store.activate_generation_and_projection_state(_memory_candidate("live", 1), alias="live-alias")
    store.activate_generation_and_projection_state(_memory_candidate("new", 2), alias="new-alias")
    assert store.serving_projection_state("live-alias")["checkpoint_generation_id"] == "gen-live"
    assert store.serving_projection_state("new-alias")["checkpoint_generation_id"] == "gen-new"
    store.activate_generation_and_projection_state(_memory_candidate("live2", 3), alias="live-alias")
    assert store.serving_projection_state("live-alias")["checkpoint_generation_id"] == "gen-live2"
    assert store.serving_projection_state("new-alias")["checkpoint_generation_id"] == "gen-new"
