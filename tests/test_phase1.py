from __future__ import annotations

import threading
import hashlib
import json
import tempfile
import time
import unittest
from decimal import Decimal
from urllib.error import HTTPError, URLError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mempalace_atrium.backup as backup_module
from mempalace_atrium.api import MemoryAPI
from mempalace_atrium.backup import BackupError, create_backup
from mempalace_atrium.errors import (
    AmbiguousResponse,
    FencingError,
    OperationConflict,
    QueueFull,
    ProjectionValidationError,
)
from mempalace_atrium.models import OutboxItem, QueueLimits
from mempalace_atrium.projection import ProjectionManager
from mempalace_atrium.qdrant import (
    DEFAULT_ATRIUM_QDRANT_ALIAS,
    DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
    QdrantProjectionBackend,
    QdrantSnapshotMetadata,
)
from mempalace_atrium.postgres import PostgresStore
from mempalace_atrium.store import InMemoryPostgres
from mempalace_atrium.worker import DeadlineExceeded, IndexWorker, run_isolated_with_deadline


class Phase1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryPostgres()
        self.projection = ProjectionManager()
        self.api = MemoryAPI(
            self.store,
            self.projection,
            canonical_scan_budget=8,
        )

    def test_submit_commits_before_success_and_same_retry_is_idempotent(self) -> None:
        first = self.api.memory_submit(
            operation_id="op-commit-1",
            content="durable canonical text",
            producer="test",
        )
        second = self.api.memory_submit(
            operation_id="op-commit-1",
            content="durable canonical text",
            producer="test",
        )

        self.assertEqual(first.operation_id, second.operation_id)
        self.assertEqual(first.canonical_sequence, second.canonical_sequence)
        self.assertTrue(second.replayed)
        self.assertEqual(self.store.logical_memory_count(), 1)
        self.assertEqual(self.api.memory_operation("op-commit-1").state, "accepted")

    def test_altered_payload_with_same_operation_id_conflicts(self) -> None:
        self.api.memory_submit(operation_id="op-conflict", content="one")

        with self.assertRaises(OperationConflict):
            self.api.memory_submit(operation_id="op-conflict", content="two")

    def test_ambiguous_response_is_reopened_by_operation_id(self) -> None:
        with self.assertRaises(AmbiguousResponse):
            self.api.memory_submit(
                operation_id="op-ambiguous",
                content="committed before the response disappeared",
                simulate_ambiguous_response=True,
            )

        status = self.api.memory_operation("op-ambiguous")
        retry = self.api.memory_submit(
            operation_id="op-ambiguous",
            content="committed before the response disappeared",
        )
        self.assertEqual(status.canonical_sequence, retry.canonical_sequence)
        self.assertTrue(retry.replayed)

    def test_rollback_leaves_a_sequence_gap_without_claiming_zero_gaps(self) -> None:
        first = self.api.memory_submit(operation_id="op-seq-1", content="first")
        with self.assertRaises(RuntimeError):
            self.api.memory_submit(
                operation_id="op-seq-rollback",
                content="this transaction rolls back",
                simulate_commit_failure=True,
            )
        third = self.api.memory_submit(operation_id="op-seq-3", content="third")

        self.assertEqual(first.canonical_sequence, 1)
        self.assertGreater(third.canonical_sequence, first.canonical_sequence + 1)
        self.assertEqual(self.store.committed_sequences(), [1, third.canonical_sequence])
        self.assertNotIn("op-seq-rollback", self.store.operation_ids())

    def test_current_records_at_watermark_returns_historical_revision(self) -> None:
        first = self.api.memory_submit(
            operation_id="op-history-1",
            memory_id="history-memory",
            content="revision one",
        )
        self.api.memory_submit(
            operation_id="op-history-2",
            memory_id="history-memory",
            content="revision two",
            expected_revision=first.revision,
        )

        historical = self.store.current_records(first.canonical_sequence)

        self.assertEqual(len(historical), 1)
        self.assertEqual(historical[0].revision, first.revision)
        self.assertEqual(historical[0].content, "revision one")

    def test_concurrent_retries_create_one_logical_effect(self) -> None:
        results = []
        errors = []
        barrier = threading.Barrier(24)

        def submit() -> None:
            try:
                barrier.wait()
                results.append(
                    self.api.memory_submit(
                        operation_id="op-concurrent",
                        content="one logical memory",
                    )
                )
            except Exception as exc:  # pragma: no cover - assertion reports it
                errors.append(exc)

        threads = [threading.Thread(target=submit) for _ in range(24)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertFalse(errors)
        self.assertEqual(len(results), 24)
        self.assertEqual({result.canonical_sequence for result in results}, {1})
        self.assertEqual(self.store.logical_memory_count(), 1)
        self.assertEqual(len(self.store.revisions()), 1)

    def test_queue_bounds_reject_before_acknowledgement(self) -> None:
        bounded = MemoryAPI(
            InMemoryPostgres(
                queue_limits=QueueLimits(max_records=1, max_bytes=1000),
            ),
            ProjectionManager(),
        )
        bounded.memory_submit(operation_id="op-queue-1", content="small")

        with self.assertRaises(QueueFull):
            bounded.memory_submit(operation_id="op-queue-2", content="another")

        self.assertNotIn("op-queue-2", bounded.store.operation_ids())
        self.assertEqual(bounded.store.queue_depth().records, 1)

    def test_permanent_index_failure_is_quarantined_after_bounded_attempts(self) -> None:
        self.api.memory_submit(operation_id="op-fail", content="will be quarantined")
        worker = IndexWorker(
            self.store,
            self.projection,
            worker_id="worker-fail",
            max_attempts=2,
            indexer=lambda _item: (_ for _ in ()).throw(RuntimeError("bad index")),
        )

        first = worker.run_once()
        second = worker.run_once()

        self.assertEqual(first.failed, 1)
        self.assertEqual(second.quarantined, 1)
        self.assertEqual(self.api.memory_operation("op-fail").state, "quarantined")
        self.assertLessEqual(self.store.quarantine_depth().records, 1)

    def test_last_good_projection_and_canonical_fallback_survive_worker_failure(self) -> None:
        first = self.api.memory_submit(operation_id="op-visible", content="stable serving result")
        worker = IndexWorker(self.store, self.projection, worker_id="worker-good")
        worker.run_once()
        self.assertEqual(self.api.memory_operation(first.operation_id).state, "visible")

        self.api.memory_submit(
            operation_id="op-pending",
            content="new canonical fallback result",
        )
        self.api.set_worker_available(False)
        result = self.api.memory_search("result", limit=5)

        self.assertTrue(result.degraded)
        self.assertEqual(result.indexed_through_seq, first.canonical_sequence)
        self.assertTrue(any(hit.content == "new canonical fallback result" for hit in result.hits))
        self.assertTrue(any(hit.content == "stable serving result" for hit in result.hits))

    def test_projection_corruption_is_refused_and_old_generation_remains_serving(self) -> None:
        first = self.api.memory_submit(operation_id="op-generation-1", content="old generation")
        worker = IndexWorker(self.store, self.projection, worker_id="worker-generation")
        worker.run_once()
        old_generation = self.projection.serving_generation()
        self.assertIsNotNone(old_generation)

        self.api.memory_submit(operation_id="op-generation-2", content="new generation")
        candidate = self.projection.build_candidate(self.store)
        candidate.records.pop(next(iter(candidate.records)))

        with self.assertRaises(ProjectionValidationError):
            self.projection.promote_candidate(candidate, self.store)

        self.assertEqual(self.projection.serving_generation().generation_id, old_generation.generation_id)
        self.assertEqual(self.projection.serving_generation().source_sequence, first.canonical_sequence)

    def test_tombstone_is_immutable_and_excluded_from_search(self) -> None:
        created = self.api.memory_submit(
            operation_id="op-create-delete",
            memory_id="memory-1",
            content="secret content",
        )
        deleted = self.api.memory_submit(
            operation_id="op-delete",
            memory_id="memory-1",
            content="",
            tombstone=True,
        )
        record = self.api.memory_get("memory-1")
        worker = IndexWorker(self.store, self.projection, worker_id="worker-delete")
        worker.run_once()

        self.assertEqual(created.revision, 1)
        self.assertEqual(deleted.revision, 2)
        self.assertTrue(record.tombstone)
        self.assertEqual(record.content, "")
        self.assertEqual(self.api.memory_search("secret").hits, [])
        self.assertEqual(len(self.store.revisions_for("memory-1")), 2)

    def test_lease_fencing_rejects_stale_worker_completion(self) -> None:
        self.api.memory_submit(operation_id="op-fence", content="fenced")
        claimed = self.store.claim_outbox("worker-a", lease_seconds=0.01, limit=1)
        self.assertEqual(len(claimed), 1)
        time.sleep(0.03)
        self.store.reclaim_expired_leases()
        reclaimed = self.store.claim_outbox("worker-b", lease_seconds=10, limit=1)
        self.assertEqual(len(reclaimed), 1)

        with self.assertRaises(FencingError):
            self.store.complete_outbox(claimed[0], worker_id="worker-a")

        self.store.complete_outbox(reclaimed[0], worker_id="worker-b")
        self.assertEqual(self.api.memory_operation("op-fence").state, "visible")

    def test_minimum_sequence_is_explicitly_not_caught_up(self) -> None:
        submitted = self.api.memory_submit(operation_id="op-min-seq", content="await indexing")
        result = self.api.memory_search("await", minimum_sequence=submitted.canonical_sequence)

        self.assertTrue(result.index_not_caught_up)
        self.assertEqual(result.error_code, "INDEX_NOT_CAUGHT_UP")
        self.assertTrue(result.degraded)

    def test_worker_deadline_is_killable_and_does_not_run_in_api_process(self) -> None:
        def blocked_job() -> None:
            time.sleep(2)

        started = time.monotonic()
        with self.assertRaises(DeadlineExceeded):
            run_isolated_with_deadline(blocked_job, timeout_seconds=0.1)
        self.assertLess(time.monotonic() - started, 1.0)

    def test_mcp_adapter_shape_is_transport_neutral(self) -> None:
        response = self.api.call_tool(
            "memory_submit",
            {"operation_id": "op-tool", "content": "tool payload"},
        )
        self.assertEqual(response["state"], "accepted")
        status = self.api.call_tool("memory_operation", {"operation_id": "op-tool"})
        self.assertEqual(status["operation_id"], "op-tool")


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            return self.body
        result, self.body = self.body[:size], self.body[size:]
        return result


class _RecordingConnection:
    def __init__(self) -> None:
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self):
        connection = self

        class Cursor:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def execute(self, sql, args=None):
                connection.calls.append((sql, args))

            def fetchone(self):
                return None

        return Cursor()

    def close(self):
        pass


class _FailOutboxConnection:
    def __init__(self) -> None:
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self):
        connection = self

        class Cursor:
            def __init__(self):
                self.fetchone_calls = 0
                self.rowcount = 1

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def execute(self, sql, args=None):
                connection.calls.append((sql, args))

            def fetchone(self):
                self.fetchone_calls += 1
                if self.fetchone_calls == 1:
                    return (
                        "leased",
                        "worker-1",
                        1,
                        Decimal("999.0"),
                        1,
                        Decimal("0.0"),
                        Decimal("10"),
                    )
                return (0, 0)

        return Cursor()

    def close(self):
        pass


class StackSliceTests(unittest.TestCase):
    def test_qdrant_defaults_are_atrium_scoped_and_scoped_tokens_are_forwarded(self) -> None:
        requests: list[tuple[str, str | None]] = []

        class Response:
            def __init__(self, body: bytes) -> None:
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback) -> None:
                return None

            def read(self, _size: int | None = None) -> bytes:
                if _size is None:
                    return self.body
                chunk, self.body = self.body[:_size], self.body[_size:]
                return chunk

        def opener(request, timeout):
            del timeout
            requests.append((request.full_url, request.get_header("Api-key")))
            return Response(b'{"status":"ok"}')

        backend = QdrantProjectionBackend(
            "http://127.0.0.1:6333",
            api_key="synthetic-qdrant-api-key-for-tests",
            opener=opener,
        )
        self.assertEqual(backend.alias, DEFAULT_ATRIUM_QDRANT_ALIAS)
        self.assertEqual(backend.collection_prefix, DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX)
        backend._request("GET", "/collections")
        with tempfile.TemporaryDirectory() as temp_dir:
            backend._download_bytes("/snapshots/test", Path(temp_dir) / "snapshot", timeout_seconds=1)

        self.assertEqual(
            requests,
            [
                ("http://127.0.0.1:6333/collections", "synthetic-qdrant-api-key-for-tests"),
                ("http://127.0.0.1:6333/snapshots/test", "synthetic-qdrant-api-key-for-tests"),
            ],
        )

    def test_qdrant_rebuild_binds_snapshot_before_alias_promotion(self) -> None:
        store = InMemoryPostgres()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="rebuild-order-op",
                memory_id="rebuild-order-memory",
                content="rebuild order",
            )
        )
        projection = ProjectionManager()
        events = []

        class OrderedBackend(QdrantProjectionBackend):
            def write_candidate(self, candidate, *, deadline_seconds):
                events.append("write")
                candidate.collection_name = self.collection_name(candidate.generation_id)

            def validate(self, candidate, *, deadline_seconds):
                events.append("validate")

            def snapshot(self, candidate, *, deadline_seconds):
                events.append("snapshot")
                return QdrantSnapshotMetadata(
                    generation_id=candidate.generation_id,
                    source_sequence=candidate.source_sequence,
                    collection_name=candidate.collection_name,
                    manifest_hash=hashlib.sha256(
                        json.dumps(candidate.manifest, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest(),
                    snapshot_name="rebuild-order.snapshot",
                )

            def promote(self, candidate, *, deadline_seconds):
                events.append("promote")

        candidate, metadata = OrderedBackend("http://qdrant.local").rebuild_from_postgres(
            store,
            projection,
        )

        self.assertEqual(events, ["write", "validate", "snapshot", "promote"])
        self.assertEqual(metadata.generation_id, candidate.generation_id)
        self.assertEqual(store.queue_depth().records, 0)
        serving = projection.serving_generation()
        if serving is None:
            self.fail("rebuild did not produce a serving generation")
        self.assertEqual(serving.generation_id, candidate.generation_id)

    def test_qdrant_promote_uses_atomic_alias_switch_for_existing_serving_alias(self) -> None:
        requests = []

        class AliasBackend(QdrantProjectionBackend):
            def _request(self, method, path, *, body=None, timeout_seconds=None):
                requests.append((method, path, body))
                if method == "GET" and path == "/aliases":
                    return {
                        "result": {
                            "aliases": [
                                {
                                    "alias_name": "serving",
                                    "collection_name": "atomic-alias-collection",
                                }
                            ]
                        }
                    }
                if method == "GET":
                    return {"result": {"status": "ok"}}
                return {"result": True}

        candidate = __import__(
            "mempalace_atrium.projection",
            fromlist=["CandidateGeneration"],
        ).CandidateGeneration(
            generation_id="atomic-alias-candidate",
            source_sequence=1,
            records={},
            manifest={},
            collection_name="atomic-alias-collection",
        )
        AliasBackend("http://qdrant.local", alias="serving").promote(
            candidate,
            deadline_seconds=5,
        )

        self.assertEqual(requests[1][2], {
            "actions": [
                {"delete_alias": {"alias_name": "serving"}},
                {
                    "create_alias": {
                        "collection_name": "atomic-alias-collection",
                        "alias_name": "serving",
                    }
                },
            ]
        })

    def test_rebuild_reconciliation_leaves_leased_outbox_work_for_worker(self) -> None:
        store = InMemoryPostgres(clock=lambda: 100.0)
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="leased-reconcile-op",
                memory_id="leased-reconcile-memory",
                content="leased reconcile",
            )
        )
        store.claim_outbox("worker-1", lease_seconds=30.0)

        self.assertEqual(store.reconcile_outbox_through(store.head_seq()), 0)
        self.assertEqual(store.queue_depth().records, 1)

    def test_index_worker_persists_generation_before_qdrant_activation(self) -> None:
        events = []

        class DurableStore(InMemoryPostgres):
            def save_generation(self, candidate, *, snapshot_metadata=None):
                events.append("save_snapshot" if snapshot_metadata is not None else "save")

            def mark_generation_validated(self, candidate):
                events.append("validated")

            def mark_generation_serving(self, candidate):
                events.append("serving")

        class DurableBackend(QdrantProjectionBackend):
            def write_candidate(self, candidate, *, deadline_seconds):
                events.append("write")
                candidate.collection_name = self.collection_name(candidate.generation_id)

            def validate(self, candidate, *, deadline_seconds):
                events.append("validate")

            def snapshot(self, candidate, *, deadline_seconds):
                events.append("snapshot")
                return QdrantSnapshotMetadata(
                    generation_id=candidate.generation_id,
                    source_sequence=candidate.source_sequence,
                    collection_name=candidate.collection_name,
                    manifest_hash=hashlib.sha256(
                        json.dumps(candidate.manifest, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest(),
                    snapshot_name="worker.snapshot",
                )

            def promote(self, candidate, *, deadline_seconds):
                events.append("promote")

        store = DurableStore()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="worker-generation-op",
                memory_id="worker-generation-memory",
                content="worker generation",
            )
        )
        projection = ProjectionManager()
        result = IndexWorker(
            store,
            projection,
            worker_id="worker-generation",
            projection_backend=DurableBackend("http://qdrant.local"),
        ).run_once()

        self.assertEqual(result.indexed, 1)
        self.assertEqual(
            events,
            ["write", "validate", "save", "validated", "snapshot", "save_snapshot", "promote", "serving"],
        )

    def test_index_worker_uses_incremental_backend_for_outbox_items(self) -> None:
        store = InMemoryPostgres()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="incremental-op",
                memory_id="incremental-memory",
                content="incremental content",
            )
        )
        events = []

        class IncrementalBackend:
            def apply_outbox_items(self, items, source_store, *, deadline_seconds):
                events.append((len(items), source_store is store, deadline_seconds))

            def write_candidate(self, *_args, **_kwargs):
                raise AssertionError("a single outbox item must not rebuild the full corpus")

        result = IndexWorker(
            store,
            ProjectionManager(),
            worker_id="incremental-worker",
            projection_backend=IncrementalBackend(),
        ).run_once()

        self.assertEqual(result.indexed, 1)
        self.assertEqual(events, [(1, True, 30.0)])
        self.assertEqual(store.queue_depth().records, 0)

    def test_projection_cursor_advances_only_with_fenced_outbox_completion(self) -> None:
        store = InMemoryPostgres()
        projection = ProjectionManager()
        submitted = store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="projection-cursor-op",
                memory_id="projection-cursor-memory",
                content="projection cursor content",
            )
        )
        candidate = projection.build_candidate(store, source_sequence=0)
        candidate.collection_name = "atrium-generation-cursor"
        store.activate_generation_and_projection_state(candidate, alias="atrium-serving")
        item = store.claim_outbox("projection-cursor-worker", lease_seconds=30.0)[0]

        with self.assertRaisesRegex(RuntimeError, "collection"):
            store.complete_outbox_batch_and_advance(
                [item],
                worker_id="projection-cursor-worker",
                alias="atrium-serving",
                collection_name="wrong-collection",
            )
        self.assertEqual(store.get_operation(submitted.operation_id).state, "indexing")
        self.assertEqual(
            store.serving_projection_state("atrium-serving")["applied_through_sequence"],
            0,
        )

        store.complete_outbox_batch_and_advance(
            [item],
            worker_id="projection-cursor-worker",
            alias="atrium-serving",
            collection_name="atrium-generation-cursor",
        )

        self.assertEqual(store.get_operation(submitted.operation_id).state, "visible")
        self.assertEqual(
            store.serving_projection_state("atrium-serving")["applied_through_sequence"],
            submitted.canonical_sequence,
        )

    def test_index_worker_advances_the_durable_cursor_after_qdrant_incremental_write(self) -> None:
        store = InMemoryPostgres()
        projection = ProjectionManager()
        submitted = store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="worker-cursor-op",
                memory_id="worker-cursor-memory",
                content="worker cursor content",
            )
        )
        checkpoint = projection.build_candidate(store, source_sequence=0)
        checkpoint.collection_name = "worker-cursor-collection"
        store.activate_generation_and_projection_state(checkpoint, alias="worker-cursor-alias")
        events = []

        class CursorBackend:
            requires_durable_projection_state = True
            alias = "worker-cursor-alias"

            def bind_serving_collection(self, collection_name):
                events.append(("bind", collection_name))

            def apply_outbox_items(self, items, source_store, *, deadline_seconds):
                events.append((len(items), source_store is store, deadline_seconds))
                return "worker-cursor-collection"

        result = IndexWorker(
            store,
            projection,
            worker_id="worker-cursor",
            projection_backend=CursorBackend(),
        ).run_once()

        self.assertEqual(result.indexed, 1)
        self.assertEqual(events, [("bind", "worker-cursor-collection"), (1, True, 30.0)])
        self.assertEqual(store.get_operation(submitted.operation_id).state, "visible")
        self.assertEqual(
            store.serving_projection_state("worker-cursor-alias")["applied_through_sequence"],
            submitted.canonical_sequence,
        )

    def test_qdrant_worker_does_not_claim_when_its_alias_lock_is_busy(self) -> None:
        store = InMemoryPostgres()
        submitted = store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="busy-lock-op",
                memory_id="busy-lock-memory",
                content="busy lock content",
            )
        )

        class LockedBackend:
            requires_durable_projection_state = True
            alias = "busy-lock-alias"

            def apply_outbox_items(self, *_args, **_kwargs):
                raise AssertionError("a busy worker must not apply Qdrant changes")

        worker = IndexWorker(
            store,
            ProjectionManager(),
            worker_id="busy-lock-worker",
            projection_backend=LockedBackend(),
        )
        with store.projection_lock("busy-lock-alias") as acquired:
            self.assertTrue(acquired)
            result = worker.run_once()

        self.assertEqual(result.claimed, 0)
        self.assertEqual(result.indexed, 0)
        self.assertEqual(store.get_operation(submitted.operation_id).state, "accepted")
        self.assertEqual(store.queue_depth().records, 1)

    def test_api_uses_the_durable_qdrant_cursor_after_an_in_memory_restart(self) -> None:
        store = InMemoryPostgres()
        submitted = store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="api-cursor-op",
                memory_id="api-cursor-memory",
                content="api cursor content",
            )
        )
        checkpoint_projection = ProjectionManager()
        checkpoint = checkpoint_projection.build_candidate(store, source_sequence=0)
        checkpoint.collection_name = "api-cursor-collection"
        store.activate_generation_and_projection_state(checkpoint, alias="api-cursor-alias")
        item = store.claim_outbox("api-cursor-worker", lease_seconds=30.0)[0]
        store.complete_outbox_batch_and_advance(
            [item],
            worker_id="api-cursor-worker",
            alias="api-cursor-alias",
            collection_name="api-cursor-collection",
        )

        class DurableSemanticBackend:
            requires_durable_projection_state = True
            alias = "api-cursor-alias"
            name = "qdrant-rest"

            def search(self, _query, *, limit):
                return []

        restarted_api = MemoryAPI(
            store,
            ProjectionManager(),
            semantic_backend=DurableSemanticBackend(),
        )
        result = restarted_api.memory_search("api", limit=5)
        health = restarted_api.memory_health()

        self.assertEqual(result.indexed_through_seq, submitted.canonical_sequence)
        self.assertEqual(result.serving_generation_id, checkpoint.generation_id)
        self.assertEqual(result.freshness_status, "current")
        self.assertEqual(health["indexed_through_seq"], submitted.canonical_sequence)
        self.assertEqual(health["serving_generation_id"], checkpoint.generation_id)

    def test_index_worker_reclaims_expired_leases_before_claiming(self) -> None:
        store = InMemoryPostgres(clock=lambda: 100.0)
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="expired-lease-op",
                content="expired lease content",
            )
        )
        store.claim_outbox("dead-worker", lease_seconds=1.0, now=100.0)

        result = IndexWorker(store, ProjectionManager(), worker_id="live-worker").run_once(now=102.0)

        self.assertEqual(result.claimed, 1)
        self.assertEqual(result.indexed, 1)
        self.assertEqual(store.queue_depth().records, 0)

    def test_postgres_fail_outbox_binds_state_before_error_json(self) -> None:
        connection = _FailOutboxConnection()
        store = PostgresStore(connection_factory=lambda: connection)
        item = OutboxItem(
            operation_id="outbox-op",
            memory_id="memory",
            revision=1,
            canonical_sequence=1,
            payload_hash="a" * 64,
            payload_bytes=10,
            attempt_count=1,
            fencing_epoch=1,
            lease_owner="worker-1",
            lease_until=999.0,
            created_at=0.0,
        )

        self.assertFalse(
            store.fail_outbox(
                item,
                worker_id="worker-1",
                error="index failed",
                now=100.0,
            )
        )

        update_args = connection.calls[-2][1]
        self.assertEqual(update_args[0], "pending")
        self.assertEqual(json.loads(update_args[1]), {"error": "index failed"})

    def test_memory_api_uses_configured_semantic_backend_and_reports_it(self) -> None:
        store = InMemoryPostgres()
        projection = ProjectionManager()
        submitted = store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="semantic-op",
                content="canonical semantic text",
            )
        )
        IndexWorker(store, projection, worker_id="semantic-worker").run_once()
        calls = []

        class SemanticBackend:
            name = "qdrant-rest"

            def search(self, query, *, limit, deadline_seconds=None):
                calls.append((query, limit, deadline_seconds))
                return [{
                    "id": "qdrant-point",
                    "score": 0.91,
                    "payload": {
                        "memory_id": submitted.memory_id,
                        "revision": submitted.revision,
                        "content": "canonical semantic text",
                        "metadata": {},
                        "canonical_sequence": submitted.canonical_sequence,
                        "tombstone": False,
                    },
                }]

        api = MemoryAPI(store, projection, semantic_backend=SemanticBackend())
        result = api.memory_search("semantic", limit=3)

        self.assertEqual(result.hits[0].source, "qdrant")
        self.assertEqual(result.semantic_backend, "qdrant-rest")
        self.assertTrue(result.semantic_available)
        self.assertEqual(result.error_code, None)
        self.assertEqual(calls, [("semantic", 3, None)])

    def test_fresh_canonical_hit_is_not_hidden_by_stale_qdrant_result_limit(self) -> None:
        store = InMemoryPostgres()
        projection = ProjectionManager()
        submitted = store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="fresh-canonical-op",
                content="fresh canonical acceptance marker",
            )
        )

        class StaleSemanticBackend:
            name = "qdrant-rest"

            def search(self, query, *, limit, deadline_seconds=None):
                return [{
                    "id": "stale-point",
                    "score": 0.99,
                    "payload": {
                        "memory_id": "stale-memory",
                        "revision": 1,
                        "content": "older projected result",
                        "metadata": {},
                        "canonical_sequence": 0,
                        "tombstone": False,
                    },
                }]

        api = MemoryAPI(
            store,
            projection,
            semantic_backend=StaleSemanticBackend(),
        )

        result = api.memory_search("fresh canonical acceptance marker", limit=1)

        self.assertEqual(result.hits[0].memory_id, submitted.memory_id)
        self.assertEqual(result.hits[0].source, "canonical")
        self.assertTrue(result.degraded)

    def test_qdrant_search_excludes_a_superseded_canonical_revision(self) -> None:
        store = InMemoryPostgres()
        projection = ProjectionManager()
        first = store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="stale-update-first",
                memory_id="stale-update-memory",
                content="stale update marker",
            )
        )
        IndexWorker(store, projection, worker_id="stale-update-worker").run_once()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="stale-update-second",
                memory_id=first.memory_id,
                content="replacement canonical content",
                expected_revision=first.revision,
            )
        )

        class StaleSemanticBackend:
            name = "qdrant-rest"

            def search(self, query, *, limit, deadline_seconds=None):
                return [{
                    "id": "stale-update-point",
                    "score": 0.99,
                    "payload": {
                        "memory_id": first.memory_id,
                        "revision": first.revision,
                        "content": "stale update marker",
                        "metadata": {},
                        "canonical_sequence": first.canonical_sequence,
                        "tombstone": False,
                    },
                }]

        result = MemoryAPI(store, projection, semantic_backend=StaleSemanticBackend()).memory_search(
            "stale update marker", limit=10
        )

        self.assertEqual(result.hits, [])
        self.assertTrue(result.degraded)
        self.assertEqual(result.freshness_status, "stale")

    def test_qdrant_search_excludes_a_canonical_tombstone(self) -> None:
        store = InMemoryPostgres()
        projection = ProjectionManager()
        first = store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="stale-tombstone-first",
                memory_id="stale-tombstone-memory",
                content="stale tombstone marker",
            )
        )
        IndexWorker(store, projection, worker_id="stale-tombstone-worker").run_once()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="stale-tombstone-second",
                memory_id=first.memory_id,
                content="",
                tombstone=True,
                expected_revision=first.revision,
            )
        )

        class StaleSemanticBackend:
            name = "qdrant-rest"

            def search(self, query, *, limit, deadline_seconds=None):
                return [{
                    "id": "stale-tombstone-point",
                    "score": 0.99,
                    "payload": {
                        "memory_id": first.memory_id,
                        "revision": first.revision,
                        "content": "stale tombstone marker",
                        "metadata": {},
                        "canonical_sequence": first.canonical_sequence,
                        "tombstone": False,
                    },
                }]

        result = MemoryAPI(store, projection, semantic_backend=StaleSemanticBackend()).memory_search(
            "stale tombstone marker", limit=10
        )

        self.assertEqual(result.hits, [])
        self.assertTrue(result.degraded)
        self.assertEqual(result.freshness_status, "stale")

    def test_snapshot_download_publishes_real_binary_artifact_atomically(self) -> None:
        snapshot_bytes = b"qdrant snapshot bytes"
        requests = []

        def opener(request, timeout):
            requests.append((request.method, request.full_url, timeout))
            if request.method == "POST":
                body = {
                    "result": {
                        "name": "collection-123.snapshot",
                        "size": len(snapshot_bytes),
                        "checksum": hashlib.sha256(snapshot_bytes).hexdigest(),
                    },
                    "status": "ok",
                }
                return _FakeHTTPResponse(json.dumps(body).encode())
            return _FakeHTTPResponse(snapshot_bytes)

        backend = QdrantProjectionBackend(
            "http://qdrant.local",
            opener=opener,
        )
        candidate = SimpleNamespace(
            generation_id="generation-123",
            source_sequence=17,
            collection_name="collection-123",
            manifest={"memory\x1f1": {"memory_id": "memory", "revision": 1, "content_hash": "a" * 64, "tombstone": False}},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "nested" / "collection-123.snapshot"
            metadata = backend.snapshot(candidate, deadline_seconds=1.0)
            artifact = backend.download_snapshot(metadata, destination, deadline_seconds=1.0)

            self.assertEqual(artifact, destination)
            self.assertEqual(destination.read_bytes(), snapshot_bytes)
            self.assertEqual(metadata.snapshot_name, "collection-123.snapshot")
            self.assertEqual(len(metadata.snapshot_checksum), 64)
            self.assertEqual(requests[1][0], "GET")
            self.assertIn("/collections/collection-123/snapshots/", requests[1][1])
            self.assertFalse(list(destination.parent.glob("*.part")))

    def test_qdrant_transport_failure_does_not_trigger_collection_create(self) -> None:
        store = InMemoryPostgres()
        submitted = store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="qdrant-outage-op",
                content="qdrant outage",
            )
        )
        candidate = ProjectionManager().build_candidate(store)
        requests = []

        def opener(request, timeout):
            requests.append(request.method)
            raise URLError("offline")

        backend = QdrantProjectionBackend(
            "http://127.0.0.1:6335",
            opener=opener,
        )
        with self.assertRaises(RuntimeError):
            backend.write_candidate(candidate, deadline_seconds=1.0)
        self.assertEqual(requests, ["GET"])

    def test_qdrant_upserts_are_bounded_for_large_candidates(self) -> None:
        store = InMemoryPostgres()
        for index in range(129):
            store.submit(
                __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                    operation_id=f"qdrant-batch-{index}",
                    memory_id=f"qdrant-batch-memory-{index}",
                    content=f"batch content {index}",
                )
            )
        candidate = ProjectionManager().build_candidate(store)
        batch_sizes = []

        def opener(request, timeout):
            if request.method == "PUT" and "/points?" in request.full_url:
                batch_sizes.append(len(json.loads(request.data.decode("utf-8"))["points"]))
            return _FakeHTTPResponse(b"{}")

        backend = QdrantProjectionBackend(
            "http://qdrant.local",
            opener=opener,
            vectorizer=lambda _content: [1.0, 0.0],
        )
        backend.write_candidate(candidate, deadline_seconds=1.0)
        self.assertEqual(sum(batch_sizes), 129)
        self.assertGreater(len(batch_sizes), 1)
        self.assertLessEqual(max(batch_sizes), 128)

    def test_qdrant_uses_batch_embedding_interface_when_available(self) -> None:
        store = InMemoryPostgres()
        for index in range(65):
            store.submit(
                __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                    operation_id=f"qdrant-embed-batch-{index}",
                    memory_id=f"qdrant-embed-memory-{index}",
                    content=f"embed batch content {index}",
                )
            )
        candidate = ProjectionManager().build_candidate(store)
        batches = []

        class BatchVectorizer:
            def __call__(self, _content):
                raise AssertionError("single-document embedding path was used")

            def embed_documents(self, contents):
                batches.append(list(contents))
                return [[1.0, 0.0] for _ in contents]

        def opener(request, timeout):
            return _FakeHTTPResponse(b"{}")

        backend = QdrantProjectionBackend(
            "http://qdrant.local",
            opener=opener,
            vectorizer=BatchVectorizer(),
        )
        backend.write_candidate(candidate, deadline_seconds=1.0)
        self.assertEqual([len(batch) for batch in batches], [32, 32, 1])

    def test_qdrant_incremental_apply_upserts_one_stable_point_without_rebuild(self) -> None:
        store = InMemoryPostgres()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="qdrant-incremental-op",
                memory_id="qdrant-incremental-memory",
                content="incremental qdrant content",
            )
        )
        item = store.claim_outbox("qdrant-incremental-worker", lease_seconds=30.0)[0]
        requests = []

        def opener(request, timeout):
            body = None if request.data is None else json.loads(request.data.decode("utf-8"))
            requests.append((request.method, request.full_url, body))
            if request.method == "GET" and request.full_url.endswith("/aliases"):
                return _FakeHTTPResponse(
                    b'{"result":{"aliases":[{"alias_name":"serving","collection_name":"live"}]}}'
                )
            return _FakeHTTPResponse(b"{}")

        backend = QdrantProjectionBackend(
            "http://qdrant.local",
            alias="serving",
            opener=opener,
            vectorizer=lambda _content: [1.0, 0.0],
        )
        backend.apply_outbox_items([item], store, deadline_seconds=1.0)

        self.assertEqual([method for method, _url, _body in requests], ["GET", "PUT"])
        self.assertIn("/collections/live/points?wait=true", requests[1][1])
        point = requests[1][2]["points"][0]
        self.assertEqual(point["id"], backend.point_id("qdrant-incremental-memory"))
        self.assertFalse(point["payload"]["tombstone"])

    def test_qdrant_scoped_data_plane_uses_a_bound_collection_without_alias_lookup(self) -> None:
        store = InMemoryPostgres()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="qdrant-scoped-op",
                memory_id="qdrant-scoped-memory",
                content="scoped qdrant content",
            )
        )
        item = store.claim_outbox("qdrant-scoped-worker", lease_seconds=30.0)[0]
        requests = []

        def opener(request, timeout):
            requests.append((request.method, request.full_url))
            if request.full_url.endswith("/aliases"):
                raise AssertionError("scoped data-plane backend resolved an alias")
            if request.full_url.endswith("/points/search"):
                return _FakeHTTPResponse(b'{"result": []}')
            return _FakeHTTPResponse(b"{}")

        backend = QdrantProjectionBackend(
            "http://qdrant.local",
            alias="mempalace-atrium-stage--serving",
            serving_collection="mempalace-atrium--generation-scoped",
            opener=opener,
            vectorizer=lambda _content: [1.0, 0.0],
        )

        self.assertEqual(
            backend.apply_outbox_items([item], store, deadline_seconds=1.0),
            "mempalace-atrium--generation-scoped",
        )
        self.assertEqual(backend.search("scoped qdrant content"), [])
        self.assertEqual(
            requests,
            [
                ("PUT", "http://qdrant.local/collections/mempalace-atrium--generation-scoped/points?wait=true"),
                ("POST", "http://qdrant.local/collections/mempalace-atrium--generation-scoped/points/search"),
            ],
        )

    def test_qdrant_incremental_apply_upserts_tombstone_with_the_same_stable_point_id(self) -> None:
        store = InMemoryPostgres()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="qdrant-tombstone-create",
                memory_id="qdrant-tombstone-memory",
                content="private content",
            )
        )
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="qdrant-tombstone-delete",
                memory_id="qdrant-tombstone-memory",
                content="",
                tombstone=True,
            )
        )
        items = store.claim_outbox("qdrant-tombstone-worker", lease_seconds=30.0)
        points = []
        puts = 0

        def opener(request, timeout):
            body = None if request.data is None else json.loads(request.data.decode("utf-8"))
            if request.method == "GET" and request.full_url.endswith("/aliases"):
                return _FakeHTTPResponse(
                    b'{"result":{"aliases":[{"alias_name":"serving","collection_name":"live"}]}}'
                )
            if request.method == "PUT" and "/points?" in request.full_url:
                nonlocal puts
                puts += 1
                points.extend(body["points"])
            return _FakeHTTPResponse(b"{}")

        backend = QdrantProjectionBackend(
            "http://qdrant.local",
            alias="serving",
            opener=opener,
            vectorizer=lambda _content: [1.0, 0.0],
        )
        backend.apply_outbox_items(items, store, deadline_seconds=1.0)

        self.assertEqual(puts, 1)
        self.assertEqual(len(points), 1)
        self.assertTrue(points[0]["payload"]["tombstone"])

    def test_qdrant_payload_preserves_metadata_and_projection_identity(self) -> None:
        store = InMemoryPostgres()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="qdrant-payload-op",
                memory_id="qdrant-payload-memory",
                content="payload content",
                metadata={"source": "canonical"},
                extractor_version="extract-v2",
                embedding_model_version="embed-v2",
                preprocessing_version="prep-v2",
            )
        )
        candidate = ProjectionManager().build_candidate(store)
        requests = []

        def opener(request, timeout):
            if request.method == "PUT" and "/points?" in request.full_url:
                requests.append(json.loads(request.data.decode("utf-8")))
            return _FakeHTTPResponse(b"{}")

        backend = QdrantProjectionBackend(
            "http://qdrant.local",
            opener=opener,
            vectorizer=lambda _content: [1.0, 0.0],
        )
        backend.write_candidate(candidate, deadline_seconds=1.0)

        payload = requests[0]["points"][0]["payload"]
        entry = next(iter(candidate.manifest.values()))
        self.assertEqual(payload["metadata"], {"source": "canonical"})
        self.assertEqual(payload["extractor_version"], "extract-v2")
        self.assertEqual(payload["embedding_model_version"], "embed-v2")
        self.assertEqual(payload["preprocessing_version"], "prep-v2")
        self.assertEqual(entry["metadata"], {"source": "canonical"})
        self.assertEqual(entry["canonical_sequence"], payload["canonical_sequence"])

    def test_qdrant_search_sends_metadata_filter(self) -> None:
        bodies = []

        def opener(request, timeout):
            bodies.append(json.loads(request.data.decode()))
            return _FakeHTTPResponse(b'{"result": []}')

        backend = QdrantProjectionBackend(
            "http://qdrant.local",
            serving_collection="mempalace-atrium--generation-filtered",
            opener=opener,
            vectorizer=lambda _content: [1.0, 0.0],
        )
        backend.search("q", filters={"room": "decisions", "wing": "w"})
        backend.search("q")
        self.assertEqual(
            bodies[0]["filter"],
            {
                "must": [
                    {"key": "metadata.wing", "match": {"value": "w"}},
                    {"key": "metadata.room", "match": {"value": "decisions"}},
                ]
            },
        )
        self.assertNotIn("filter", bodies[1])

    def test_new_qdrant_collection_indexes_filter_keys(self) -> None:
        calls = []

        def opener(request, timeout):
            calls.append((request.get_method(), request.full_url, request.data))
            if request.get_method() == "GET":
                raise HTTPError(request.full_url, 404, "missing", {}, None)
            return _FakeHTTPResponse(b'{"result": true}')

        backend = QdrantProjectionBackend(
            "http://qdrant.local",
            serving_collection="mempalace-atrium--generation-new",
            opener=opener,
            vectorizer=lambda _content: [1.0, 0.0],
        )
        backend._ensure_collection("c", vector_size=2, deadline_seconds=1.0)
        indexed = [
            json.loads(data)["field_name"]
            for method, url, data in calls
            if method == "PUT" and "/index" in url
        ]
        self.assertEqual(indexed, ["metadata.wing", "metadata.room", "metadata.source_file"])

    def test_postgres_search_canonical_binds_filter_parameters(self) -> None:
        connection = _RecordingConnection()
        store = PostgresStore(connection_factory=lambda: connection)
        original = _RecordingConnection.cursor

        def cursor(self_):
            cur = original(self_)
            cur.fetchall = lambda: []
            return cur

        with patch.object(_RecordingConnection, "cursor", cursor):
            store.search_canonical("q", limit=5, filters={"room": "decisions"})
            store.search_canonical("", limit=5, filters={"room": "decisions", "wing": "w"})
        sql, args = connection.calls[0]
        self.assertIn("AND metadata_json->>%s = %s", sql)
        self.assertEqual(args, ("q", "q", "room", "decisions", 5))
        self.assertNotIn("decisions", sql)
        sql, args = connection.calls[1]
        self.assertEqual(sql.count("metadata_json->>%s = %s"), 2)
        self.assertEqual(args, ("wing", "w", "room", "decisions", 5))

    def test_save_generation_persists_snapshot_binding_fields(self) -> None:
        connection = _RecordingConnection()
        store = PostgresStore(connection_factory=lambda: connection)
        candidate = SimpleNamespace(
            generation_id="generation-123",
            source_sequence=17,
            manifest={"memory\x1f1": {"memory_id": "memory", "revision": 1, "content_hash": "a" * 64, "tombstone": False}},
            embedding_model_version="embed-v1",
            preprocessing_version="prep-v1",
            collection_name="collection-123",
        )
        metadata = SimpleNamespace(
            generation_id="generation-123",
            source_sequence=17,
            collection_name="collection-123",
            manifest_hash=hashlib.sha256(
                json.dumps(candidate.manifest, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            snapshot_name="collection-123.snapshot",
        )

        store.save_generation(candidate, snapshot_metadata=metadata)

        sql, args = connection.calls[-1]
        self.assertIn("manifest_hash", sql)
        self.assertIn("snapshot_name", sql)
        self.assertIn("collection-123.snapshot", args)
        self.assertIn(metadata.manifest_hash, args)
        self.assertNotIn("source_sequence = EXCLUDED", sql)
        self.assertNotIn("manifest_json = EXCLUDED", sql)

    def test_backup_publishes_dump_and_manifest_only_after_all_artifacts_verify(self) -> None:
        class BackupStore:
            dsn = "postgresql://local-only.example/atrium"

            def head_seq(self):
                return 42

            def serving_generation_metadata(self, alias=None):
                return {
                    "generation_id": "generation-123",
                    "source_sequence": 42,
                    "collection_name": "collection-123",
                    "manifest_hash": "a" * 64,
                    "snapshot_name": "collection-123.snapshot",
                    "snapshot_checksum": None,
                    "snapshot_size": None,
                }

            def recovery_fingerprint(self):
                return {
                    "version": 1,
                    "canonical_head_seq": 42,
                    "memory_current_total": 3,
                    "memory_current_active": 2,
                    "memory_current_tombstones": 1,
                    "memory_revision_count": 4,
                    "operation_count": 4,
                    "operations_by_state": {"visible": 4},
                    "outbox_by_state": {"processed": 4},
                    "migration_versions": ["001_initial.sql"],
                    "migration_disposition_count": 0,
                }

        class SnapshotBackend:
            name = "qdrant-rest"

            def download_snapshot(self, metadata, destination):
                self.metadata = metadata
                destination.write_bytes(b"qdrant artifact")
                return destination

        def dump_runner(command, destination):
            self.assertIn("--format=custom", command)
            destination.write_bytes(b"postgres custom dump")

        with tempfile.TemporaryDirectory() as temp_dir:
            result = create_backup(
                BackupStore(),
                temp_dir,
                qdrant_backend=SnapshotBackend(),
                dump_runner=dump_runner,
            )

            self.assertTrue(result.dump_path.exists())
            self.assertTrue(result.manifest_path.exists())
            manifest = json.loads(result.manifest_path.read_text())
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(manifest["canonical_head_seq"], 42)
            self.assertEqual(manifest["postgresql_recovery_fingerprint"]["memory_current_active"], 2)
            self.assertEqual(manifest["qdrant_generation_id"], "generation-123")
            self.assertEqual(manifest["qdrant_collection_name"], "collection-123")
            self.assertEqual(manifest["qdrant_manifest_hash"], "a" * 64)
            self.assertEqual(manifest["qdrant_snapshot_name"], "collection-123.snapshot")
            self.assertEqual(len(manifest["dump_sha256"]), 64)

    def test_backup_uses_an_injected_core_snapshot_downloader_not_data_plane_backend(self) -> None:
        class BackupStore:
            dsn = "postgresql://local-only.example/atrium"

            def head_seq(self):
                return 42

            def serving_generation_metadata(self, alias=None):
                return {
                    "generation_id": "generation-123",
                    "source_sequence": 42,
                    "collection_name": "collection-123",
                    "manifest_hash": "a" * 64,
                    "snapshot_name": "collection-123.snapshot",
                    "snapshot_checksum": None,
                    "snapshot_size": None,
                }

        class DataPlaneBackend:
            alias = "mempalace-atrium-stage--serving"

            def download_snapshot(self, _metadata, _destination):
                raise AssertionError("the data-plane token must not download snapshots")

        downloaded: list[QdrantSnapshotMetadata] = []

        def core_snapshot_downloader(metadata, destination):
            downloaded.append(metadata)
            destination.write_bytes(b"core-managed qdrant artifact")
            return destination

        def dump_runner(_command, destination):
            destination.write_bytes(b"postgres custom dump")

        with tempfile.TemporaryDirectory() as temp_dir:
            result = create_backup(
                BackupStore(),
                temp_dir,
                qdrant_backend=DataPlaneBackend(),
                snapshot_downloader=core_snapshot_downloader,
                dump_runner=dump_runner,
            )
            self.assertTrue(result.dump_path.exists())

        self.assertEqual(len(downloaded), 1)
        self.assertEqual(downloaded[0].collection_name, "collection-123")

    def test_backup_rejects_a_qdrant_snapshot_behind_the_canonical_head(self) -> None:
        class BackupStore:
            dsn = "postgresql://local-only.example/atrium"

            def head_seq(self):
                return 42

            def serving_generation_metadata(self, alias=None):
                return {
                    "generation_id": "generation-older",
                    "source_sequence": 41,
                    "collection_name": "collection-older",
                    "manifest_hash": "a" * 64,
                    "snapshot_name": "collection-older.snapshot",
                    "snapshot_checksum": None,
                    "snapshot_size": None,
                }

        class SnapshotBackend:
            def download_snapshot(self, _metadata, _destination):
                raise AssertionError("a stale Qdrant snapshot must not be downloaded")

        def dump_runner(_command, destination):
            destination.write_bytes(b"postgres custom dump")

        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(BackupError, "does not match canonical head"):
                create_backup(
                    BackupStore(),
                    temp_dir,
                    qdrant_backend=SnapshotBackend(),
                    dump_runner=dump_runner,
                )
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

    def test_backup_with_optional_qdrant_publishes_a_postgresql_only_bundle_when_qdrant_is_stale(self) -> None:
        class BackupStore:
            dsn = "postgresql://local-only.example/atrium"

            def head_seq(self):
                return 42

            def serving_generation_metadata(self, alias=None):
                return {
                    "generation_id": "generation-older",
                    "source_sequence": 41,
                    "collection_name": "collection-older",
                    "manifest_hash": "a" * 64,
                    "snapshot_name": "collection-older.snapshot",
                    "snapshot_checksum": None,
                    "snapshot_size": None,
                }

        class SnapshotBackend:
            def download_snapshot(self, _metadata, _destination):
                raise AssertionError("a stale Qdrant snapshot must not be downloaded")

        def dump_runner(_command, destination):
            destination.write_bytes(b"postgres custom dump")

        with tempfile.TemporaryDirectory() as temp_dir:
            result = create_backup(
                BackupStore(),
                temp_dir,
                qdrant_backend=SnapshotBackend(),
                qdrant_snapshot_policy="optional",
                dump_runner=dump_runner,
            )

            manifest = json.loads(result.manifest_path.read_text())
            self.assertIsNone(result.snapshot_path)
            self.assertEqual(manifest["qdrant_snapshot_policy"], "optional")
            self.assertEqual(manifest["qdrant_snapshot_status"], "unavailable")
            self.assertIsNone(manifest["qdrant_generation_id"])

    def test_backup_rejects_a_snapshot_when_the_durable_cursor_exceeds_its_checkpoint(self) -> None:
        class BackupStore:
            dsn = "postgresql://local-only.example/atrium"

            def head_seq(self):
                return 42

            def serving_generation_metadata(self, alias=None):
                return {
                    "generation_id": "generation-123",
                    "source_sequence": 42,
                    "collection_name": "collection-123",
                    "manifest_hash": "a" * 64,
                    "snapshot_name": "collection-123.snapshot",
                    "snapshot_checksum": None,
                    "snapshot_size": None,
                }

            def serving_projection_state(self, alias):
                if alias != "serving":
                    raise AssertionError("backup requested the wrong serving alias")
                return {
                    "checkpoint_generation_id": "generation-123",
                    "collection_name": "collection-123",
                    "applied_through_sequence": 43,
                }

        class SnapshotBackend:
            alias = "serving"

            def download_snapshot(self, _metadata, _destination):
                raise AssertionError("an ineligible Qdrant snapshot must not be downloaded")

        def dump_runner(_command, destination):
            destination.write_bytes(b"postgres custom dump")

        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(BackupError, "cursor"):
                create_backup(
                    BackupStore(),
                    temp_dir,
                    qdrant_backend=SnapshotBackend(),
                    dump_runner=dump_runner,
                )
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

    def test_backup_rejects_writes_during_dump_or_snapshot(self) -> None:
        class BackupStore:
            dsn = "postgresql://local-only.example/atrium"

            def __init__(self):
                self.heads = iter((42, 43))

            def head_seq(self):
                return next(self.heads)

            def serving_generation_metadata(self, alias=None):
                return {
                    "generation_id": "generation-123",
                    "source_sequence": 42,
                    "collection_name": "collection-123",
                    "manifest_hash": "a" * 64,
                    "snapshot_name": "collection-123.snapshot",
                    "snapshot_checksum": None,
                    "snapshot_size": None,
                }

        class SnapshotBackend:
            def download_snapshot(self, _metadata, destination):
                destination.write_bytes(b"qdrant artifact")

        def dump_runner(_command, destination):
            destination.write_bytes(b"postgres custom dump")

        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(BackupError, "changed during backup"):
                create_backup(
                    BackupStore(),
                    temp_dir,
                    qdrant_backend=SnapshotBackend(),
                    dump_runner=dump_runner,
                )
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

    def test_backup_refuses_partial_publication_when_dump_fails(self) -> None:
        class BackupStore:
            dsn = "postgresql://local-only.example/atrium"

            def head_seq(self):
                return 42

            def serving_generation_metadata(self, alias=None):
                return None

        def failing_dump(_command, _destination):
            raise RuntimeError("pg_dump failed")

        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(BackupError):
                create_backup(BackupStore(), temp_dir, dump_runner=failing_dump)
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

    def test_backup_uses_configured_pg_restore_for_final_archive_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dump_path = Path(temp_dir) / "postgres.dump"
            dump_path.write_bytes(b"postgres custom dump")
            result = SimpleNamespace(dump_path=dump_path, manifest_path=Path(temp_dir) / "manifest.json")
            with patch.object(backup_module, "create_backup", return_value=result) as create, patch.object(
                backup_module, "verify_dump"
            ) as verify:
                self.assertEqual(
                    backup_module._main(
                        [
                            "create",
                            "--dsn",
                            "postgresql://local-only.example/atrium",
                            "--output-dir",
                            temp_dir,
                            "--pg-dump-bin",
                            "core-pg-dump",
                            "--pg-restore-bin",
                            "core-pg-restore",
                        ]
                    ),
                    0,
                )

            self.assertEqual(create.call_args.kwargs["pg_dump_bin"], "core-pg-dump")
            verify.assert_called_once_with(
                dump_path,
                pg_restore_bin="core-pg-restore",
            )

    def test_backup_cli_uses_a_core_snapshot_manager_without_reading_its_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temporary = Path(temp_dir)
            data_plane_token = temporary / "data-plane-token"
            data_plane_token.write_text("data-plane-token")
            data_plane_token.chmod(0o600)
            core_key_file = temporary / "core-key"
            core_key_file.write_text("core-secret-must-not-reach-backup")
            core_key_file.chmod(0o600)
            destination = temporary / "snapshot"
            metadata = QdrantSnapshotMetadata(
                generation_id="generation-123",
                source_sequence=42,
                collection_name="collection-123",
                manifest_hash="a" * 64,
                snapshot_name="collection-123.snapshot",
                snapshot_checksum=None,
                snapshot_size=None,
            )
            result = SimpleNamespace(
                dump_path=temporary / "postgres.dump",
                manifest_path=temporary / "manifest.json",
            )
            result.dump_path.write_bytes(b"postgres custom dump")
            with (
                patch.object(backup_module, "PostgresStore"),
                patch.object(backup_module, "QdrantProjectionBackend") as backend_class,
                patch.object(backup_module, "create_backup", return_value=result) as create,
                patch.object(backup_module, "verify_dump"),
                patch.object(backup_module.subprocess, "run") as run,
            ):
                self.assertEqual(
                    backup_module._main(
                        [
                            "create",
                            "--dsn",
                            "postgresql://local-only.example/atrium",
                            "--output-dir",
                            temp_dir,
                            "--qdrant-url",
                            "http://127.0.0.1:6339",
                            "--qdrant-api-key-file",
                            str(data_plane_token),
                            "--qdrant-snapshot-manager",
                            "/core/manager",
                            "--qdrant-control-key-file",
                            str(core_key_file),
                        ]
                    ),
                    0,
                )
                snapshot_downloader = create.call_args.kwargs["snapshot_downloader"]
                run.return_value.returncode = 0
                snapshot_downloader(metadata, destination)

        self.assertEqual(backend_class.call_args.kwargs["api_key"], "data-plane-token")
        command = run.call_args.args[0]
        self.assertIn(str(core_key_file), command)
        self.assertNotIn("core-secret-must-not-reach-backup", command)


if __name__ == "__main__":
    unittest.main()
