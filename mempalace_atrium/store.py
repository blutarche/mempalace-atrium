from __future__ import annotations

import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping

from .errors import (
    AmbiguousResponse,
    ExpectedRevisionConflict,
    FencingError,
    MemoryNotFound,
    OperationConflict,
    QueueFull,
)
from .filters import filed_at_matches
from .hashing import canonical_json, content_hash, payload_hash
from .models import (
    MemoryRecord,
    OperationStatus,
    OutboxItem,
    QueueLimits,
    QueueStatus,
    QuarantinePolicy,
    SubmitRequest,
    SubmitResult,
)


@dataclass
class _StoredOperation:
    operation_id: str
    payload_hash: str
    payload_bytes: int
    memory_id: str
    revision: int
    canonical_sequence: int
    state: str
    created_at: float
    updated_at: float
    attempt_count: int = 0
    error: str | None = None

    def status(self) -> OperationStatus:
        return OperationStatus(
            operation_id=self.operation_id,
            state=self.state,
            canonical_sequence=self.canonical_sequence,
            memory_id=self.memory_id,
            revision=self.revision,
            payload_hash=self.payload_hash,
            attempt_count=self.attempt_count,
            created_at=self.created_at,
            updated_at=self.updated_at,
            error=self.error,
        )


@dataclass
class _StoredOutbox:
    operation_id: str
    memory_id: str
    revision: int
    canonical_sequence: int
    payload_hash: str
    payload_bytes: int
    created_at: float
    state: str = "pending"
    attempt_count: int = 0
    fencing_epoch: int = 0
    lease_owner: str | None = None
    lease_until: float | None = None
    last_error: str | None = None

    def item(self) -> OutboxItem:
        if self.lease_owner is None or self.lease_until is None:
            raise RuntimeError("outbox item is not leased")
        return OutboxItem(
            operation_id=self.operation_id,
            memory_id=self.memory_id,
            revision=self.revision,
            canonical_sequence=self.canonical_sequence,
            payload_hash=self.payload_hash,
            payload_bytes=self.payload_bytes,
            attempt_count=self.attempt_count,
            fencing_epoch=self.fencing_epoch,
            lease_owner=self.lease_owner,
            lease_until=self.lease_until,
            created_at=self.created_at,
        )


class InMemoryPostgres:
    """Thread-safe PostgreSQL-shaped fake used only by isolated tests.

    It models transactional operation admission, PostgreSQL sequence gaps on
    rollback, current-state projection, leases, fencing, and bounded queues.
    It never writes a file and is deliberately not used as a production
    fallback or canonical deployment store.
    """

    def __init__(
        self,
        *,
        queue_limits: QueueLimits | None = None,
        quarantine_policy: QuarantinePolicy | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.queue_limits = queue_limits or QueueLimits()
        self.quarantine_policy = quarantine_policy or QuarantinePolicy()
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._allocated_sequence = 0
        self._operations: dict[str, _StoredOperation] = {}
        self._revisions: dict[tuple[str, int], MemoryRecord] = {}
        self._current: dict[str, MemoryRecord] = {}
        self._outbox: dict[str, _StoredOutbox] = {}
        self._projection_state: dict[str, dict[str, Any]] = {}
        self._projection_locks: dict[str, threading.Lock] = {}
        self._source_dedupe: dict[str, str] = {}
        self._migration_dispositions: dict[tuple[str, str], dict[str, object]] = {}
        self._last_scan_count = 0

    def _now(self, now: float | None) -> float:
        return self._clock() if now is None else now

    def connection_identity(self) -> dict[str, str]:
        """Return the deterministic test equivalent of PostgreSQL session identity."""
        return {"database": "in-memory", "user": "in-memory"}

    @contextmanager
    def projection_lock(self, alias: str):
        """Test-only non-blocking equivalent of PostgreSQL alias locking."""
        if not alias:
            raise ValueError("projection alias is required")
        with self._lock:
            lock = self._projection_locks.setdefault(alias, threading.Lock())
        acquired = lock.acquire(blocking=False)
        try:
            yield acquired
        finally:
            if acquired:
                lock.release()

    @staticmethod
    def _dedupe_key(request: SubmitRequest, request_payload_hash: str) -> str | None:
        if request.source_event_id is None:
            return None
        return "\0".join(
            [
                request.producer,
                request.source_event_id,
                request.extractor_version,
                request_payload_hash,
            ]
        )

    def _queue_status_locked(self, now: float) -> QueueStatus:
        active = [
            item
            for item in self._outbox.values()
            if item.state in {"pending", "leased"}
        ]
        oldest = min((item.created_at for item in active), default=None)
        return QueueStatus(
            records=len(active),
            bytes=sum(item.payload_bytes for item in active),
            oldest_age_seconds=None if oldest is None else max(0.0, now - oldest),
        )

    def _quarantine_status_locked(self) -> QueueStatus:
        items = [item for item in self._outbox.values() if item.state == "quarantined"]
        oldest = min((item.created_at for item in items), default=None)
        now = self._clock()
        return QueueStatus(
            records=len(items),
            bytes=sum(item.payload_bytes for item in items),
            oldest_age_seconds=None if oldest is None else max(0.0, now - oldest),
        )

    def _check_admission_locked(self, payload_bytes: int, now: float) -> None:
        status = self._queue_status_locked(now)
        limits = self.queue_limits
        if status.records + 1 > limits.max_records:
            raise QueueFull("projection outbox record limit reached")
        if status.bytes + payload_bytes > limits.max_bytes:
            raise QueueFull("projection outbox byte limit reached")
        if (
            status.oldest_age_seconds is not None
            and status.oldest_age_seconds > limits.max_age_seconds
        ):
            raise QueueFull("projection outbox age limit reached")

    def submit(
        self,
        request: SubmitRequest,
        *,
        now: float | None = None,
        simulate_commit_failure: bool = False,
        simulate_ambiguous_response: bool = False,
    ) -> SubmitResult:
        if not request.operation_id:
            raise ValueError("operation_id is required and must be caller-stable")
        if not isinstance(request.content, str):
            raise TypeError("content must be a string")
        if request.tombstone and request.content:
            raise ValueError("tombstones cannot carry content")

        payload = request.payload()
        request_payload_hash = payload_hash(payload)
        payload_bytes = len(canonical_json(payload).encode("utf-8"))
        timestamp = self._now(now)
        ambiguous_result: SubmitResult | None = None

        with self._lock:
            existing = self._operations.get(request.operation_id)
            if existing is not None:
                if existing.payload_hash != request_payload_hash:
                    raise OperationConflict(
                        f"operation_id {request.operation_id!r} has a different payload hash"
                    )
                return existing.status().result(replayed=True)

            dedupe_key = self._dedupe_key(request, request_payload_hash)
            if dedupe_key is not None and dedupe_key in self._source_dedupe:
                existing = self._operations[self._source_dedupe[dedupe_key]]
                return existing.status().result(replayed=True)

            self._check_admission_locked(payload_bytes, timestamp)
            self._allocated_sequence += 1
            sequence = self._allocated_sequence

            # This simulates a PostgreSQL transaction failure after nextval().
            # Sequence values are not rolled back by PostgreSQL, so the next
            # committed operation may have a gap.
            if simulate_commit_failure:
                raise RuntimeError("injected failure before canonical commit")

            memory_id = request.memory_id or f"memory-{uuid.uuid4()}"
            current = self._current.get(memory_id)
            if request.expected_revision is not None:
                actual = None if current is None else current.revision
                if actual != request.expected_revision:
                    raise ExpectedRevisionConflict(
                        f"expected revision {request.expected_revision}, got {actual}"
                    )
            revision = 1 if current is None else current.revision + 1
            parent_revision = None if current is None else current.revision
            record = MemoryRecord(
                memory_id=memory_id,
                revision=revision,
                parent_revision=parent_revision,
                content=request.content,
                metadata=dict(request.metadata),
                content_hash=content_hash(request.content),
                tombstone=request.tombstone,
                operation_id=request.operation_id,
                canonical_sequence=sequence,
                created_at=timestamp,
                extractor_version=request.extractor_version,
                embedding_model_version=request.embedding_model_version,
                preprocessing_version=request.preprocessing_version,
            )
            operation = _StoredOperation(
                operation_id=request.operation_id,
                payload_hash=request_payload_hash,
                payload_bytes=payload_bytes,
                memory_id=memory_id,
                revision=revision,
                canonical_sequence=sequence,
                state="accepted",
                created_at=timestamp,
                updated_at=timestamp,
            )
            outbox = _StoredOutbox(
                operation_id=request.operation_id,
                memory_id=memory_id,
                revision=revision,
                canonical_sequence=sequence,
                payload_hash=request_payload_hash,
                payload_bytes=payload_bytes,
                created_at=timestamp,
            )
            # All canonical structures are made visible together, matching the
            # operation/revision/outbox transaction boundary in PostgreSQL.
            self._operations[request.operation_id] = operation
            self._revisions[(memory_id, revision)] = record
            self._current[memory_id] = record
            self._outbox[request.operation_id] = outbox
            if dedupe_key is not None:
                self._source_dedupe[dedupe_key] = request.operation_id

            ambiguous_result = operation.status().result()

        if simulate_ambiguous_response:
            raise AmbiguousResponse(
                "canonical commit completed but response delivery was interrupted"
            )
        assert ambiguous_result is not None
        return ambiguous_result

    def get_operation(self, operation_id: str) -> OperationStatus:
        with self._lock:
            try:
                return self._operations[operation_id].status()
            except KeyError as exc:
                raise MemoryNotFound(f"operation {operation_id!r} not found") from exc

    def existing_operation_payload_hashes(self, operation_ids: list[str]) -> dict[str, str]:
        with self._lock:
            return {
                operation_id: self._operations[operation_id].payload_hash
                for operation_id in operation_ids
                if operation_id in self._operations
            }

    def get_memory(self, memory_id: str, revision: int | None = None) -> MemoryRecord:
        with self._lock:
            if revision is None:
                record = self._current.get(memory_id)
            else:
                record = self._revisions.get((memory_id, revision))
            if record is None:
                raise MemoryNotFound(f"memory {memory_id!r} not found")
            return record

    def current_records(self, watermark: int | None = None) -> list[MemoryRecord]:
        with self._lock:
            if watermark is None:
                records = list(self._current.values())
            else:
                as_of: dict[str, MemoryRecord] = {}
                for record in self._revisions.values():
                    if record.canonical_sequence > watermark:
                        continue
                    previous = as_of.get(record.memory_id)
                    if previous is None or (
                        record.canonical_sequence,
                        record.revision,
                    ) > (
                        previous.canonical_sequence,
                        previous.revision,
                    ):
                        as_of[record.memory_id] = record
                records = list(as_of.values())
            return sorted(
                records,
                key=lambda record: (record.canonical_sequence, record.memory_id),
            )

    def get_memories(self, memory_ids: list[str]) -> dict[str, MemoryRecord]:
        with self._lock:
            return {key: self._current[key] for key in memory_ids if key in self._current}

    def current_versions(self, memory_ids: list[str]) -> dict[str, tuple[int, int, bool, str]]:
        with self._lock:
            return {
                key: (r.revision, r.canonical_sequence, r.tombstone, r.content_hash)
                for key in memory_ids
                if (r := self._current.get(key)) is not None
            }

    def compatibility_summary(self) -> tuple[int, dict[str, int], dict[str, dict[str, int]]]:
        with self._lock:
            wings: dict[str, int] = {}
            taxonomy: dict[str, dict[str, int]] = {}
            total = 0
            for record in self._current.values():
                if record.tombstone:
                    continue
                metadata = dict(record.metadata)
                wing = str(metadata.get("wing") or "unknown")
                room = str(metadata.get("room") or "unknown")
                total += 1
                wings[wing] = wings.get(wing, 0) + 1
                rooms = taxonomy.setdefault(wing, {})
                rooms[room] = rooms.get(room, 0) + 1
            return total, dict(sorted(wings.items())), {
                wing: dict(sorted(rooms.items())) for wing, rooms in sorted(taxonomy.items())
            }

    def compatibility_rooms(self, wing: str | None = None) -> dict[str, int]:
        with self._lock:
            rooms: dict[str, int] = {}
            for record in self._current.values():
                if record.tombstone:
                    continue
                metadata = dict(record.metadata)
                if wing and metadata.get("wing") != wing:
                    continue
                room = str(metadata.get("room") or "unknown")
                rooms[room] = rooms.get(room, 0) + 1
            return dict(sorted(rooms.items()))

    def compatibility_list_records(
        self,
        *,
        wing: str | None = None,
        room: str | None = None,
        source_file: str | None = None,
        since: datetime | None = None,
        before: datetime | None = None,
        content_digest: str | None = None,
        agent: str | None = None,
        diary_order: bool = False,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[list[MemoryRecord], int]:
        with self._lock:
            matches = []
            for record in self._current.values():
                if record.tombstone:
                    continue
                metadata = dict(record.metadata)
                if wing and metadata.get("wing") != wing:
                    continue
                if room and metadata.get("room") != room:
                    continue
                if source_file and metadata.get("source_file") != source_file:
                    continue
                if content_digest is not None and record.content_hash != content_digest:
                    continue
                if agent is not None and str(metadata.get("agent", "")).lower() != agent:
                    continue
                if not filed_at_matches(metadata.get("filed_at"), since, before):
                    continue
                matches.append(record)
            order = (lambda item: (dict(item.metadata).get("filed_at", ""), item.canonical_sequence)) if diary_order else (lambda item: (item.canonical_sequence, item.memory_id))
            matches.sort(key=order, reverse=True)
            total = len(matches)
            if limit is not None:
                matches = matches[offset : offset + limit]
            return matches, total

    def compatibility_graph_counts(self) -> list[tuple[Any, Any, Any, int]]:
        with self._lock:
            groups: dict[tuple[str, str, str], int] = {}
            for record in self._current.values():
                metadata = dict(record.metadata)
                if record.tombstone or not metadata.get("wing") or not metadata.get("room"):
                    continue
                key = (str(metadata["wing"]), str(metadata["room"]), str(metadata.get("hall") or ""))
                groups[key] = groups.get(key, 0) + 1
            return [(wing, room, hall, count) for (wing, room, hall), count in groups.items()]

    def compatibility_find_content_hash(self, digest: str) -> MemoryRecord | None:
        with self._lock:
            matches = [
                record for record in self._current.values()
                if not record.tombstone and record.content_hash == digest
            ]
            return min(matches, key=lambda record: (record.canonical_sequence, record.memory_id), default=None)

    def search_canonical(
        self,
        query: str,
        *,
        limit: int = 10,
        scan_budget: int = 100,
        filters: Mapping[str, str] | None = None,
    ) -> list:
        """Bounded lexical fallback over current canonical heads.

        The budget is an explicit hard cap on examined records.  Production
        PostgreSQL uses its indexed `memory_current.search_vector` path with a
        bounded LIMIT; this fake keeps the same bounded contract visible in
        tests.
        """
        if limit <= 0 or scan_budget <= 0:
            self._last_scan_count = 0
            return []
        from .models import metadata_matches, normalize_search_filters

        active_filters = normalize_search_filters(filters)
        terms = [term for term in query.casefold().split() if term]
        with self._lock:
            records = sorted(
                (
                    record
                    for record in self._current.values()
                    if metadata_matches(record.metadata, active_filters)
                ),
                key=lambda record: (record.canonical_sequence, record.memory_id),
                reverse=True,
            )
            examined = records[:scan_budget]
            self._last_scan_count = len(examined)
        from .models import SearchHit

        hits = []
        for record in examined:
            if record.tombstone:
                continue
            folded = record.content.casefold()
            if terms and not all(term in folded for term in terms):
                continue
            score = float(sum(folded.count(term) for term in terms)) if terms else 0.0
            hits.append(
                SearchHit(
                    memory_id=record.memory_id,
                    revision=record.revision,
                    content=record.content,
                    metadata=record.metadata,
                    score=score,
                    canonical_sequence=record.canonical_sequence,
                    source="canonical",
                )
            )
        return sorted(
            hits,
            key=lambda hit: (hit.score, hit.canonical_sequence, hit.memory_id),
            reverse=True,
        )[:limit]

    def claim_outbox(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 30.0,
        limit: int = 10,
        now: float | None = None,
    ) -> list[OutboxItem]:
        if not worker_id:
            raise ValueError("worker_id is required")
        timestamp = self._now(now)
        with self._lock:
            self.reclaim_expired_leases(now=timestamp)
            pending = sorted(
                (
                    item
                    for item in self._outbox.values()
                    if item.state == "pending"
                    and item.created_at <= timestamp
                ),
                key=lambda item: (item.created_at, item.canonical_sequence),
            )[: max(0, limit)]
            claimed = []
            for item in pending:
                item.state = "leased"
                item.attempt_count += 1
                item.fencing_epoch += 1
                item.lease_owner = worker_id
                item.lease_until = timestamp + lease_seconds
                op = self._operations[item.operation_id]
                op.attempt_count = item.attempt_count
                op.state = "indexing"
                op.updated_at = timestamp
                claimed.append(item.item())
            return claimed

    def reclaim_expired_leases(self, *, now: float | None = None) -> int:
        timestamp = self._now(now)
        reclaimed = 0
        with self._lock:
            for item in self._outbox.values():
                if (
                    item.state == "leased"
                    and item.lease_until is not None
                    and item.lease_until <= timestamp
                ):
                    item.state = "pending"
                    item.lease_owner = None
                    item.lease_until = None
                    reclaimed += 1
        return reclaimed

    def _assert_lease_locked(
        self,
        item: OutboxItem,
        worker_id: str,
        *,
        now: float | None = None,
    ) -> _StoredOutbox:
        stored = self._outbox.get(item.operation_id)
        timestamp = self._now(now)
        if stored is None:
            raise FencingError("outbox item no longer exists")
        if (
            stored.state != "leased"
            or stored.lease_owner != worker_id
            or stored.fencing_epoch != item.fencing_epoch
            or stored.lease_until is None
            or stored.lease_until <= timestamp
        ):
            raise FencingError("worker lease is stale, expired, or fenced")
        return stored

    def complete_outbox(
        self,
        item: OutboxItem,
        *,
        worker_id: str,
        now: float | None = None,
    ) -> None:
        timestamp = self._now(now)
        with self._lock:
            stored = self._assert_lease_locked(item, worker_id, now=timestamp)
            stored.state = "processed"
            stored.lease_owner = None
            stored.lease_until = None
            op = self._operations[item.operation_id]
            op.state = "visible"
            op.updated_at = timestamp

    def activate_generation_and_projection_state(self, candidate: Any, *, alias: str) -> None:
        """Install the mutable serving cursor at an immutable checkpoint.

        This fake mirrors the PostgreSQL state boundary for worker tests. It is
        not a durable production store.
        """
        collection_name = getattr(candidate, "collection_name", None)
        if not alias or not collection_name:
            raise ValueError("projection alias and collection name are required")
        with self._lock:
            self._projection_state[alias] = {
                "alias": alias,
                "checkpoint_generation_id": candidate.generation_id,
                "checkpoint_source_sequence": candidate.source_sequence,
                "collection_name": collection_name,
                "applied_through_sequence": candidate.source_sequence,
                "embedding_model_version": getattr(candidate, "embedding_model_version", None),
            }

    def serving_projection_state(self, alias: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._projection_state.get(alias)
            return None if state is None else dict(state)

    def complete_outbox_batch_and_advance(
        self,
        items: list[OutboxItem],
        *,
        worker_id: str,
        alias: str,
        collection_name: str,
        now: float | None = None,
    ) -> int:
        """Fence one incremental batch and advance its serving cursor.

        Qdrant writes happen before this call. A failure here leaves the cursor
        behind, so a retry can idempotently re-upsert derived points without
        falsely exposing canonical operations as indexed.
        """
        if not items:
            raise ValueError("an incremental projection batch cannot be empty")
        timestamp = self._now(now)
        with self._lock:
            state = self._projection_state.get(alias)
            if state is None:
                raise RuntimeError("Qdrant serving projection state is missing")
            if state["collection_name"] != collection_name:
                raise RuntimeError("Qdrant serving projection collection changed")
            cursor = int(state["applied_through_sequence"])
            ordered = sorted(items, key=lambda item: item.canonical_sequence)
            if any(item.canonical_sequence <= cursor for item in ordered):
                raise RuntimeError("incremental projection batch is behind its serving cursor")
            operation_ids = {item.operation_id for item in ordered}
            applied_through = ordered[-1].canonical_sequence
            for stored in self._outbox.values():
                sequence = self._operations[stored.operation_id].canonical_sequence
                if (
                    cursor < sequence <= applied_through
                    and stored.operation_id not in operation_ids
                    and stored.state != "processed"
                ):
                    raise RuntimeError("incremental projection batch has an unprocessed predecessor")
            for item in ordered:
                stored = self._assert_lease_locked(item, worker_id, now=timestamp)
                stored.state = "processed"
                stored.lease_owner = None
                stored.lease_until = None
                operation = self._operations[item.operation_id]
                operation.state = "visible"
                operation.updated_at = timestamp
            state["applied_through_sequence"] = applied_through
            return applied_through

    def reconcile_outbox_through(self, source_sequence: int) -> int:
        """Mark pending work covered by a validated rebuild as visible.

        Leased items are deliberately left alone so an in-flight worker keeps
        its fencing contract; a later idempotent replay can safely observe the
        already-built projection.
        """
        if source_sequence < 0:
            raise ValueError("source_sequence cannot be negative")
        timestamp = self._clock()
        reconciled = 0
        with self._lock:
            for item in self._outbox.values():
                operation = self._operations[item.operation_id]
                if item.state == "pending" and operation.canonical_sequence <= source_sequence:
                    item.state = "processed"
                    operation.state = "visible"
                    operation.updated_at = timestamp
                    reconciled += 1
        return reconciled

    def requeue_outbox_after(self, after_sequence: int) -> dict[str, int]:
        """Return processed outbox rows after a sequence to pending for replay."""
        if after_sequence < 0:
            raise ValueError("after_sequence cannot be negative")
        requeued = 0
        quarantined = 0
        with self._lock:
            for item in self._outbox.values():
                if self._operations[item.operation_id].canonical_sequence <= after_sequence:
                    continue
                if item.state == "processed":
                    item.state = "pending"
                    item.lease_owner = None
                    item.lease_until = None
                    requeued += 1
                elif item.state == "quarantined":
                    quarantined += 1
        return {"requeued": requeued, "quarantined_untouched": quarantined}

    def fail_outbox(
        self,
        item: OutboxItem,
        *,
        worker_id: str,
        error: str,
        now: float | None = None,
    ) -> bool:
        """Record failure; return True when the item entered quarantine."""
        timestamp = self._now(now)
        with self._lock:
            stored = self._assert_lease_locked(item, worker_id, now=timestamp)
            op = self._operations[item.operation_id]
            age = max(0.0, timestamp - stored.created_at)
            policy = self.quarantine_policy
            quarantine = (
                stored.attempt_count >= policy.max_attempts
                or age >= policy.max_age_seconds
            )
            quarantine_status = self._quarantine_status_locked()
            fits_quarantine = (
                quarantine_status.records + 1 <= policy.max_records
                and quarantine_status.bytes + stored.payload_bytes <= policy.max_bytes
            )
            stored.last_error = error
            stored.lease_owner = None
            stored.lease_until = None
            if quarantine and fits_quarantine:
                stored.state = "quarantined"
                op.state = "quarantined"
            else:
                stored.state = "pending"
                op.state = "accepted"
            op.error = error
            op.updated_at = timestamp
            return stored.state == "quarantined"

    def queue_depth(self, *, now: float | None = None) -> QueueStatus:
        with self._lock:
            return self._queue_status_locked(self._now(now))

    def quarantine_depth(self) -> QueueStatus:
        with self._lock:
            return self._quarantine_status_locked()

    def head_seq(self) -> int:
        with self._lock:
            return max(
                (operation.canonical_sequence for operation in self._operations.values()),
                default=0,
            )

    def committed_sequences(self) -> list[int]:
        with self._lock:
            return sorted(operation.canonical_sequence for operation in self._operations.values())

    def operation_ids(self) -> set[str]:
        with self._lock:
            return set(self._operations)

    def logical_memory_count(self) -> int:
        with self._lock:
            return len(self._current)

    def revisions(self) -> list[MemoryRecord]:
        with self._lock:
            return list(self._revisions.values())

    def revisions_for(self, memory_id: str) -> list[MemoryRecord]:
        with self._lock:
            return sorted(
                (
                    record
                    for (record_memory_id, _), record in self._revisions.items()
                    if record_memory_id == memory_id
                ),
                key=lambda record: record.revision,
            )

    def record_migration_disposition(
        self,
        *,
        export_sha256: str,
        report_sha256: str,
        policy_version: int,
        source_row_id: str,
        memory_id: str | None,
        disposition: str,
        reasons: list[str],
        evidence: dict[str, object],
        record: dict[str, object],
    ) -> None:
        self.record_migration_dispositions(
            [
                {
                    "export_sha256": export_sha256,
                    "report_sha256": report_sha256,
                    "policy_version": policy_version,
                    "source_row_id": source_row_id,
                    "memory_id": memory_id,
                    "disposition": disposition,
                    "reasons": reasons,
                    "evidence": evidence,
                    "record": record,
                }
            ]
        )

    def _import_proven_locked(self, export_sha256: str, source_row_id: str, memory_id: Any) -> bool:
        from .migration import import_operation_id

        if memory_id is None:
            return False
        operation_id = import_operation_id(export_sha256, source_row_id, memory_id)
        operation = self._operations.get(operation_id)
        if operation is None or operation.memory_id != memory_id:
            return False
        revision = self._revisions.get((operation.memory_id, operation.revision))
        return revision is not None and revision.operation_id == operation_id

    def record_migration_dispositions(self, entries: list[dict[str, Any]]) -> None:
        with self._lock:
            for entry in entries:
                export_sha256 = str(entry["export_sha256"])
                source_row_id = str(entry["source_row_id"])
                disposition = str(entry["disposition"])
                record = dict(entry.get("record") or {})
                if disposition == "accept" and self._import_proven_locked(
                    export_sha256, source_row_id, entry.get("memory_id")
                ):
                    record = {}
                self._migration_dispositions[(export_sha256, source_row_id)] = {
                    "export_sha256": export_sha256,
                    "report_sha256": str(entry["report_sha256"]),
                    "policy_version": int(entry["policy_version"]),
                    "source_row_id": source_row_id,
                    "memory_id": entry.get("memory_id"),
                    "disposition": disposition,
                    "reasons": list(entry.get("reasons") or []),
                    "evidence": dict(entry.get("evidence") or {}),
                    "record": record,
                }

    def migration_dispositions(self, export_sha256: str) -> list[dict[str, object]]:
        with self._lock:
            return [
                dict(item)
                for (stored_export_sha256, _), item in self._migration_dispositions.items()
                if stored_export_sha256 == export_sha256
            ]

    def migration_disposition_count(self, export_sha256: str | None = None) -> int:
        with self._lock:
            if export_sha256 is None:
                return len(self._migration_dispositions)
            return sum(
                stored_export_sha256 == export_sha256
                for stored_export_sha256, _ in self._migration_dispositions
            )

    @property
    def last_scan_count(self) -> int:
        return self._last_scan_count
