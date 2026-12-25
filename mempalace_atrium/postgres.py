from __future__ import annotations

import hashlib
import json
import logging
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from .errors import (
    ExpectedRevisionConflict,
    FencingError,
    MemoryNotFound,
    OperationConflict,
    QueueFull,
)
from .filters import filed_at_matches
from .hashing import canonical_json, content_hash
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


logger = logging.getLogger(__name__)

MIGRATION_DIR = Path(__file__).with_name("migrations")


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _timestamp(value: Any) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    return float(value)


def proven_accepted_import_sql(alias: str) -> str:
    """SQL predicate: `alias` is an accepted disposition whose import committed.

    Proof is the revision written by the row's deterministic import operation
    (`migration.import_operation_id`) for the same memory. A revision of that
    memory written by any other operation is not proof.
    """
    return f"""(
        {alias}.disposition = 'accept'
        AND EXISTS (
            SELECT 1 FROM memory_revisions AS import_revision
            WHERE import_revision.memory_id = {alias}.memory_id
              AND import_revision.operation_id = 'chroma-import-' || left(encode(sha256(convert_to(
                  {alias}.export_sha256 || '|' || {alias}.source_row_id || '|' || {alias}.memory_id,
                  'UTF8')), 'hex'), 40)
        )
    )"""


# Accepted rows whose import is already proven keep only '{}': the sealed
# export remains the source for parity, and re-imports must not restore the copy.
_RECORD_MIGRATION_DISPOSITION_SQL = """
    INSERT INTO migration_dispositions (
        export_sha256, report_sha256, policy_version,
        source_row_id, memory_id, disposition,
        reasons_json, evidence_json, record_json
    )
    SELECT entry.export_sha256, entry.report_sha256, entry.policy_version,
           entry.source_row_id, entry.memory_id, entry.disposition,
           entry.reasons_json, entry.evidence_json,
           CASE WHEN """ + proven_accepted_import_sql("entry") + """
                THEN '{}'::jsonb ELSE entry.record_json END
    FROM (VALUES (%s::text, %s::text, %s::integer, %s::text, %s::text, %s::text,
                  %s::jsonb, %s::jsonb, %s::jsonb))
        AS entry(export_sha256, report_sha256, policy_version,
                 source_row_id, memory_id, disposition,
                 reasons_json, evidence_json, record_json)
    ON CONFLICT (export_sha256, source_row_id) DO UPDATE SET
        report_sha256 = EXCLUDED.report_sha256,
        policy_version = EXCLUDED.policy_version,
        memory_id = EXCLUDED.memory_id,
        disposition = EXCLUDED.disposition,
        reasons_json = EXCLUDED.reasons_json,
        evidence_json = EXCLUDED.evidence_json,
        record_json = EXCLUDED.record_json,
        recorded_at = now()
"""


class PostgresStore:
    """Canonical PostgreSQL implementation.

    `connection_factory` is injectable for integration tests.  The default
    path imports psycopg lazily, so installing this package does not imply a
    running cluster.  No SQLite implementation exists in this package.

    `after_commit` runs once after each newly committed canonical write, never
    for a replay or a rejected submit. A failing callback is logged and ignored.
    """

    def __init__(
        self,
        dsn: str | None = None,
        *,
        connection_factory: Callable[[], Any] | None = None,
        queue_limits: QueueLimits | None = None,
        quarantine_policy: QuarantinePolicy | None = None,
        after_commit: Callable[[], None] | None = None,
    ) -> None:
        self.dsn = dsn
        self.after_commit = after_commit
        self.connection_factory = connection_factory
        self.queue_limits = queue_limits or QueueLimits()
        self.quarantine_policy = quarantine_policy or QuarantinePolicy()

    def _connect(self) -> Any:
        if self.connection_factory is not None:
            return self.connection_factory()
        if not self.dsn:
            raise ValueError("a PostgreSQL DSN or connection_factory is required")
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL integration requires the optional 'postgres' extra"
            ) from exc
        return psycopg.connect(self.dsn)

    @contextmanager
    def projection_lock(self, alias: str):
        """Hold a non-blocking PostgreSQL session advisory lock for one alias."""
        if not alias:
            raise ValueError("projection alias is required")
        conn = self._connect()
        acquired = False
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (alias,))
                acquired = bool(cur.fetchone()[0])
            # Session locks survive commit; network indexing must not hold an idle transaction.
            conn.commit()
            yield acquired
        finally:
            if acquired:
                try:
                    with conn.cursor() as cur:
                        cur.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (alias,))
                finally:
                    conn.close()
            else:
                conn.close()

    def apply_migrations(self) -> None:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
                    )
                    for path in sorted(MIGRATION_DIR.glob("*.sql")):
                        version = path.name
                        cur.execute(
                            "SELECT 1 FROM schema_migrations WHERE version = %s",
                            (version,),
                        )
                        if cur.fetchone() is None:
                            cur.execute(path.read_text(encoding="utf-8"))
                            cur.execute(
                                "INSERT INTO schema_migrations(version) VALUES (%s)",
                                (version,),
                            )
        finally:
            conn.close()

    def connection_identity(self) -> dict[str, str]:
        """Read the database and role observed by this PostgreSQL session."""
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT current_database(), current_user")
                    row = cur.fetchone()
                    if row is None:
                        raise RuntimeError("PostgreSQL identity query returned no row")
                    return {"database": str(row[0]), "user": str(row[1])}
        finally:
            conn.close()

    def submit(
        self,
        request: SubmitRequest,
        *,
        simulate_commit_failure: bool = False,
        simulate_ambiguous_response: bool = False,
    ) -> SubmitResult:
        if not request.operation_id:
            raise ValueError("operation_id is required")
        if request.tombstone and request.content:
            raise ValueError("tombstones cannot carry content")
        payload = request.payload()
        payload_json = canonical_json(payload)
        encoded_payload = payload_json.encode("utf-8")
        request_hash = hashlib.sha256(encoded_payload).hexdigest()
        payload_bytes = len(encoded_payload)
        dedupe_key = None
        if request.source_event_id is not None:
            dedupe_key = "\0".join(
                [
                    request.producer,
                    request.source_event_id,
                    request.extractor_version,
                    request_hash,
                ]
            )

        conn = self._connect()
        result: SubmitResult | None = None
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT operation_id, payload_hash, canonical_sequence, state, target_memory_id FROM operations WHERE operation_id = %s FOR UPDATE",
                        (request.operation_id,),
                    )
                    existing = cur.fetchone()
                    if existing is not None:
                        if existing[1] != request_hash:
                            raise OperationConflict(
                                f"operation_id {request.operation_id!r} has a different payload hash"
                            )
                        result = SubmitResult(
                            operation_id=existing[0],
                            canonical_sequence=existing[2],
                            state=existing[3],
                            memory_id=existing[4],
                            revision=self._revision_for_operation(cur, existing[0]),
                            replayed=True,
                        )
                    else:
                        cur.execute(
                            "SELECT COUNT(*), COALESCE(SUM(payload_bytes), 0), MIN(created_at) FROM projection_outbox WHERE state IN ('pending', 'leased')"
                        )
                        count, byte_count, oldest = cur.fetchone()
                        if count + 1 > self.queue_limits.max_records:
                            raise QueueFull("projection outbox record limit reached")
                        if byte_count + payload_bytes > self.queue_limits.max_bytes:
                            raise QueueFull("projection outbox byte limit reached")
                        if oldest is not None:
                            age = time.time() - _timestamp(oldest)
                            if age > self.queue_limits.max_age_seconds:
                                raise QueueFull("projection outbox age limit reached")

                        target_memory_id = request.memory_id or f"memory-{request.operation_id}"
                        # FOR UPDATE cannot lock a head that does not exist yet;
                        # this also serializes first writes of the same memory.
                        cur.execute(
                            "SELECT pg_advisory_xact_lock(hashtextextended('memory:' || %s::text, 0))",
                            (target_memory_id,),
                        )
                        cur.execute(
                            "SELECT revision FROM memory_current WHERE memory_id = %s FOR UPDATE",
                            (target_memory_id,),
                        )
                        current_row = cur.fetchone()
                        actual_revision = None if current_row is None else current_row[0]
                        if (
                            request.expected_revision is not None
                            and actual_revision != request.expected_revision
                        ):
                            raise ExpectedRevisionConflict(
                                f"expected revision {request.expected_revision}, got {actual_revision}"
                            )
                        revision = 1 if actual_revision is None else actual_revision + 1
                        parent_revision = actual_revision
                        cur.execute("SELECT nextval('memory_commit_seq')")
                        sequence = cur.fetchone()[0]
                        if simulate_commit_failure:
                            raise RuntimeError("injected failure before canonical commit")

                        cur.execute(
                            """
                            INSERT INTO operations (
                                operation_id, principal, producer, operation_type,
                                target_memory_id, expected_revision, source_dedupe_key,
                                payload_hash, payload_json, payload_bytes,
                                canonical_sequence, state
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb->>'_hash', %s::jsonb, %s, %s, 'accepted')
                            ON CONFLICT DO NOTHING
                            RETURNING operation_id
                            """,
                            (
                                request.operation_id,
                                request.principal,
                                request.producer,
                                request.operation_type,
                                target_memory_id,
                                request.expected_revision,
                                dedupe_key,
                                json.dumps({"_hash": request_hash}),
                                "{}",
                                payload_bytes,
                                sequence,
                            ),
                        )
                        inserted = cur.fetchone()
                        if inserted is None:
                            cur.execute(
                                "SELECT operation_id, payload_hash, canonical_sequence, state, target_memory_id FROM operations WHERE operation_id = %s OR source_dedupe_key = %s FOR UPDATE",
                                (request.operation_id, dedupe_key),
                            )
                            existing = cur.fetchone()
                            if existing is None:
                                raise RuntimeError("operation conflict could not be resolved")
                            if existing[1] != request_hash:
                                raise OperationConflict(
                                    f"operation_id {request.operation_id!r} has a different payload hash"
                                )
                            result = SubmitResult(
                                operation_id=existing[0],
                                canonical_sequence=existing[2],
                                state=existing[3],
                                memory_id=existing[4],
                                revision=self._revision_for_operation(cur, existing[0]),
                                replayed=True,
                            )
                        else:
                            record_values = (
                                target_memory_id,
                                revision,
                                parent_revision,
                                request.operation_id,
                                request.content,
                                json.dumps(dict(request.metadata)),
                                content_hash(request.content),
                                request.tombstone,
                                json.dumps(
                                    {
                                        "source_event_id": request.source_event_id,
                                        "producer": request.producer,
                                    }
                                ),
                                request.extractor_version,
                                request.embedding_model_version,
                                request.preprocessing_version,
                                sequence,
                            )
                            cur.execute(
                                """
                                INSERT INTO memory_revisions (
                                    memory_id, revision, parent_revision, operation_id,
                                    content, metadata_json, content_hash, tombstone,
                                    source_json, extractor_version, embedding_model_version,
                                    preprocessing_version, canonical_sequence
                                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s, %s, %s, %s)
                                """,
                                record_values,
                            )
                            # The memory_current trigger copies sequence, tombstone,
                            # content hash, and search vector from the revision.
                            cur.execute(
                                """
                                INSERT INTO memory_current (memory_id, revision)
                                VALUES (%s, %s)
                                ON CONFLICT (memory_id) DO UPDATE SET
                                    revision = EXCLUDED.revision
                                """,
                                (target_memory_id, revision),
                            )
                            cur.execute(
                                "INSERT INTO projection_outbox(operation_id, state, payload_bytes) VALUES (%s, 'pending', %s)",
                                (request.operation_id, payload_bytes),
                            )
                            result = SubmitResult(
                                operation_id=request.operation_id,
                                canonical_sequence=sequence,
                                state="accepted",
                                memory_id=target_memory_id,
                                revision=revision,
                            )
                            cur.execute(
                                "INSERT INTO operation_receipts(operation_id, response_json) VALUES (%s, %s::jsonb)",
                                (request.operation_id, json.dumps(_result_dict(result))),
                            )
        finally:
            conn.close()
        assert result is not None
        if not result.replayed:
            self._notify_committed()
        if simulate_ambiguous_response:
            from .errors import AmbiguousResponse

            raise AmbiguousResponse(
                "canonical commit completed but response delivery was interrupted"
            )
        return result

    def _notify_committed(self) -> None:
        if self.after_commit is None:
            return
        try:
            self.after_commit()
        except Exception:
            logger.warning("after-commit callback failed", exc_info=True)

    @staticmethod
    def _revision_for_operation(cur: Any, operation_id: str) -> int:
        cur.execute(
            "SELECT revision FROM memory_revisions WHERE operation_id = %s",
            (operation_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise RuntimeError(f"missing revision for operation {operation_id!r}")
        return row[0]

    def get_operation(self, operation_id: str) -> OperationStatus:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT o.operation_id, o.state, o.canonical_sequence, o.target_memory_id, r.revision, o.payload_hash, o.attempt_count, EXTRACT(EPOCH FROM o.created_at), EXTRACT(EPOCH FROM o.updated_at), o.error_json FROM operations o JOIN memory_revisions r ON r.operation_id = o.operation_id WHERE o.operation_id = %s",
                        (operation_id,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        raise MemoryNotFound(f"operation {operation_id!r} not found")
                    return OperationStatus(
                        operation_id=row[0],
                        state=row[1],
                        canonical_sequence=row[2],
                        memory_id=row[3],
                        revision=row[4],
                        payload_hash=row[5],
                        attempt_count=row[6],
                        created_at=row[7],
                        updated_at=row[8],
                        error=None if row[9] is None else str(_json_value(row[9])),
                    )
        finally:
            conn.close()

    def existing_operation_payload_hashes(self, operation_ids: list[str]) -> dict[str, str]:
        if not operation_ids:
            return {}
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT operation_id, payload_hash FROM operations WHERE operation_id = ANY(%s)",
                        (operation_ids,),
                    )
                    return {str(row[0]): str(row[1]) for row in cur.fetchall()}
        finally:
            conn.close()

    def get_memory(self, memory_id: str, revision: int | None = None) -> MemoryRecord:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    if revision is None:
                        query = "SELECT memory_id, revision, parent_revision, content, metadata_json, content_hash, tombstone, operation_id, canonical_sequence, EXTRACT(EPOCH FROM created_at), extractor_version, embedding_model_version, preprocessing_version FROM memory_current_full WHERE memory_id = %s"
                        args = (memory_id,)
                    else:
                        query = "SELECT memory_id, revision, parent_revision, content, metadata_json, content_hash, tombstone, operation_id, canonical_sequence, EXTRACT(EPOCH FROM created_at), extractor_version, embedding_model_version, preprocessing_version FROM memory_revisions WHERE memory_id = %s AND revision = %s"
                        args = (memory_id, revision)
                    cur.execute(query, args)
                    row = cur.fetchone()
                    if row is None:
                        raise MemoryNotFound(f"memory {memory_id!r} not found")
                    return _memory_record(row)
        finally:
            conn.close()

    def get_memories(self, memory_ids: list[str]) -> dict[str, MemoryRecord]:
        if not memory_ids:
            return {}
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT memory_id, revision, parent_revision, content, metadata_json,
                               content_hash, tombstone, operation_id, canonical_sequence,
                               EXTRACT(EPOCH FROM created_at), extractor_version,
                               embedding_model_version, preprocessing_version
                        FROM memory_current_full WHERE memory_id = ANY(%s)
                        """,
                        (list(dict.fromkeys(memory_ids)),),
                    )
                    return {row[0]: _memory_record(row) for row in cur.fetchall()}
        finally:
            conn.close()

    def current_versions(self, memory_ids: list[str]) -> dict[str, tuple[int, int, bool, str]]:
        if not memory_ids:
            return {}
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT memory_id, revision, canonical_sequence, tombstone, content_hash
                        FROM memory_current_full WHERE memory_id = ANY(%s)
                        """,
                        (list(dict.fromkeys(memory_ids)),),
                    )
                    return {row[0]: (row[1], row[2], row[3], row[4]) for row in cur.fetchall()}
        finally:
            conn.close()

    def current_records(self, watermark: int | None = None) -> list[MemoryRecord]:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    if watermark is None:
                        cur.execute(
                            "SELECT memory_id, revision, parent_revision, content, metadata_json, content_hash, tombstone, operation_id, canonical_sequence, EXTRACT(EPOCH FROM created_at), extractor_version, embedding_model_version, preprocessing_version FROM memory_current_full ORDER BY canonical_sequence, memory_id"
                        )
                    else:
                        cur.execute(
                            """
                            WITH as_of AS (
                                SELECT memory_id, revision, parent_revision, content,
                                       metadata_json, content_hash, tombstone,
                                       operation_id, canonical_sequence, created_at,
                                       extractor_version, embedding_model_version,
                                       preprocessing_version,
                                       ROW_NUMBER() OVER (
                                           PARTITION BY memory_id
                                           ORDER BY canonical_sequence DESC, revision DESC
                                       ) AS row_number
                                FROM memory_revisions
                                WHERE canonical_sequence <= %s
                            )
                            SELECT memory_id, revision, parent_revision, content,
                                   metadata_json, content_hash, tombstone,
                                   operation_id, canonical_sequence,
                                   EXTRACT(EPOCH FROM created_at), extractor_version,
                                   embedding_model_version, preprocessing_version
                            FROM as_of
                            WHERE row_number = 1
                            ORDER BY canonical_sequence, memory_id
                            """,
                            (watermark,),
                        )
                    return [_memory_record(row) for row in cur.fetchall()]
        finally:
            conn.close()

    def compatibility_summary(self) -> tuple[int, dict[str, int], dict[str, dict[str, int]]]:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT metadata_json->'wing', metadata_json->'room',
                               COUNT(*)
                        FROM memory_current_full
                        WHERE NOT tombstone
                        GROUP BY 1, 2
                        ORDER BY 1, 2
                        """
                    )
                    rows = cur.fetchall()
            wings: dict[str, int] = {}
            taxonomy: dict[str, dict[str, int]] = {}
            total = 0
            for wing, room, count in rows:
                wing, room, count = str(wing or "unknown"), str(room or "unknown"), int(count)
                total += count
                wings[wing] = wings.get(wing, 0) + count
                rooms = taxonomy.setdefault(wing, {})
                rooms[room] = rooms.get(room, 0) + count
            return total, dict(sorted(wings.items())), {
                wing: dict(sorted(rooms.items())) for wing, rooms in sorted(taxonomy.items())
            }
        finally:
            conn.close()

    def compatibility_rooms(self, wing: str | None = None) -> dict[str, int]:
        where = "NOT tombstone"
        args: tuple[Any, ...] = ()
        if wing:
            where += " AND metadata_json->'wing' = to_jsonb(%s::text)"
            args = (wing,)
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT metadata_json->'room', COUNT(*)
                        FROM memory_current_full
                        WHERE {where}
                        GROUP BY 1 ORDER BY 1
                        """,
                        args,
                    )
                    rooms: dict[str, int] = {}
                    for room, count in cur.fetchall():
                        room = str(room or "unknown")
                        rooms[room] = rooms.get(room, 0) + int(count)
                    return dict(sorted(rooms.items()))
        finally:
            conn.close()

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
        conditions = ["NOT tombstone"]
        args: list[Any] = []
        for key, value in (("wing", wing), ("room", room), ("source_file", source_file)):
            if value:
                conditions.append(f"metadata_json->'{key}' = to_jsonb(%s::text)")
                args.append(value)
        if content_digest is not None:
            conditions.append("content_hash = %s")
            args.append(content_digest)
        where = " AND ".join(conditions)
        columns = "memory_id, revision, parent_revision, content, metadata_json, content_hash, tombstone, operation_id, canonical_sequence, EXTRACT(EPOCH FROM created_at), extractor_version, embedding_model_version, preprocessing_version"
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                    if since is not None or before is not None or agent is not None or diary_order:
                        # Python ISO parsing and Unicode casing are public behavior.
                        # Select small fields first and fetch content only for the page.
                        cur.execute(f"""
                            SELECT memory_id,
                                   COALESCE(metadata_json->'filed_at', '\"\"'::jsonb),
                                   COALESCE(metadata_json->'agent', '\"\"'::jsonb),
                                   canonical_sequence
                            FROM memory_current_full WHERE {where}
                            ORDER BY canonical_sequence, memory_id
                        """, tuple(args))
                        matches = [row for row in cur.fetchall()
                                   if filed_at_matches(row[1], since, before)
                                   and (agent is None or str(row[2]).lower() == agent)]
                        order = (lambda row: (row[1], row[3])) if diary_order else (lambda row: (row[3], row[0]))
                        matches.sort(key=order, reverse=True)
                        total = len(matches)
                        page = matches[offset:offset + limit] if limit is not None else matches
                        ids = [row[0] for row in page]
                        if not ids:
                            return [], total
                        cur.execute(f"""
                            SELECT {columns} FROM memory_current_full
                            WHERE memory_id = ANY(%s)
                            ORDER BY array_position(%s::text[], memory_id)
                        """, (ids, ids))
                        return [_memory_record(row) for row in cur.fetchall()], total
                    cur.execute(f"SELECT COUNT(*) FROM memory_current_full WHERE {where}", tuple(args))
                    total = int(cur.fetchone()[0])
                    query = f"SELECT {columns} FROM memory_current_full WHERE {where} ORDER BY canonical_sequence DESC, memory_id DESC"
                    query_args = list(args)
                    if limit is not None:
                        query += " LIMIT %s OFFSET %s"
                        query_args.extend((limit, offset))
                    cur.execute(query, tuple(query_args))
                    records = [_memory_record(row) for row in cur.fetchall()]
                    return records, total
        finally:
            conn.close()

    def compatibility_graph_counts(self) -> list[tuple[Any, Any, Any, int]]:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT metadata_json->'wing', metadata_json->'room',
                               metadata_json->'hall', COUNT(*)
                        FROM memory_current_full WHERE NOT tombstone
                        GROUP BY 1, 2, 3
                    """)
                    return [(wing, room, hall, int(count)) for wing, room, hall, count in cur.fetchall()]
        finally:
            conn.close()

    def compatibility_find_content_hash(self, digest: str) -> MemoryRecord | None:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT memory_id, revision, parent_revision, content, metadata_json,
                               content_hash, tombstone, operation_id, canonical_sequence,
                               EXTRACT(EPOCH FROM created_at), extractor_version,
                               embedding_model_version, preprocessing_version
                        FROM memory_current_full
                        WHERE NOT tombstone AND content_hash = %s
                        ORDER BY canonical_sequence, memory_id
                        LIMIT 1
                        """,
                        (digest,),
                    )
                    row = cur.fetchone()
                    return None if row is None else _memory_record(row)
        finally:
            conn.close()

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

    def record_migration_dispositions(self, entries: list[dict[str, Any]]) -> None:
        allowed = {"accept", "quarantine"}
        if any(entry.get("disposition") not in allowed for entry in entries):
            raise ValueError("unsupported migration disposition")
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    for entry in entries:
                        cur.execute(
                            _RECORD_MIGRATION_DISPOSITION_SQL,
                            (
                                entry["export_sha256"],
                                entry["report_sha256"],
                                entry["policy_version"],
                                entry["source_row_id"],
                                entry.get("memory_id"),
                                entry["disposition"],
                                json.dumps(entry.get("reasons") or []),
                                json.dumps(entry.get("evidence") or {}),
                                json.dumps(entry.get("record") or {}),
                            ),
                        )
        finally:
            conn.close()

    def migration_dispositions(self, export_sha256: str) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT export_sha256, report_sha256, policy_version,
                               source_row_id, memory_id, disposition,
                               reasons_json, evidence_json, record_json
                        FROM migration_dispositions
                        WHERE export_sha256 = %s
                        ORDER BY source_row_id
                        """,
                        (export_sha256,),
                    )
                    return [
                        {
                            "export_sha256": row[0],
                            "report_sha256": row[1],
                            "policy_version": row[2],
                            "source_row_id": row[3],
                            "memory_id": row[4],
                            "disposition": row[5],
                            "reasons": _json_value(row[6]),
                            "evidence": _json_value(row[7]),
                            "record": _json_value(row[8]),
                        }
                        for row in cur.fetchall()
                    ]
        finally:
            conn.close()

    def migration_disposition_count(self, export_sha256: str) -> int:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT COUNT(*) FROM migration_dispositions WHERE export_sha256 = %s",
                        (export_sha256,),
                    )
                    return int(cur.fetchone()[0])
        finally:
            conn.close()

    def search_canonical(
        self,
        query: str,
        *,
        limit: int = 10,
        scan_budget: int = 100,
        filters: Mapping[str, str] | None = None,
    ) -> list:
        from .models import SearchHit, normalize_search_filters

        active_filters = normalize_search_filters(filters)
        # Keys come from the fixed allowlist, but both are bound parameters anyway.
        filter_sql = " AND metadata_json->>%s = %s" * len(active_filters)
        filter_params = tuple(item for pair in active_filters.items() for item in pair)

        bounded_limit = min(max(limit, 0), max(scan_budget, 0))
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    if not query.strip():
                        cur.execute(
                            "SELECT memory_id, revision, content, metadata_json, canonical_sequence FROM memory_current_full WHERE NOT tombstone" + filter_sql + " ORDER BY canonical_sequence DESC LIMIT %s",
                            (*filter_params, bounded_limit),
                        )
                    else:
                        cur.execute(
                            "SELECT memory_id, revision, content, metadata_json, canonical_sequence, ts_rank_cd(search_vector, plainto_tsquery('simple', %s)) AS score FROM memory_current_full WHERE NOT tombstone AND search_vector @@ plainto_tsquery('simple', %s)" + filter_sql + " ORDER BY score DESC, canonical_sequence DESC LIMIT %s",
                            (query, query, *filter_params, bounded_limit),
                        )
                    rows = cur.fetchall()
        finally:
            conn.close()
        hits = []
        for row in rows:
            score = 0.0 if len(row) == 5 else float(row[5])
            hits.append(
                SearchHit(
                    memory_id=row[0],
                    revision=row[1],
                    content=row[2],
                    metadata=_json_value(row[3]),
                    score=score,
                    canonical_sequence=row[4],
                    source="canonical",
                )
            )
        return hits

    def head_seq(self) -> int:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COALESCE(MAX(canonical_sequence), 0) FROM operations")
                    return int(cur.fetchone()[0])
        finally:
            conn.close()

    def recovery_fingerprint(self) -> dict[str, Any]:
        """Return the exact canonical state required by an encrypted restore drill."""
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT COUNT(*),
                               COUNT(*) FILTER (WHERE NOT tombstone),
                               COUNT(*) FILTER (WHERE tombstone)
                        FROM memory_current_full
                        """
                    )
                    current_total, current_active, current_tombstones = cur.fetchone()
                    cur.execute("SELECT COUNT(*) FROM memory_revisions")
                    revision_count = cur.fetchone()[0]
                    cur.execute("SELECT COUNT(*), COALESCE(MAX(canonical_sequence), 0) FROM operations")
                    operation_count, canonical_head = cur.fetchone()
                    cur.execute("SELECT state, COUNT(*) FROM operations GROUP BY state ORDER BY state")
                    operations_by_state = {str(state): int(count) for state, count in cur.fetchall()}
                    cur.execute("SELECT state, COUNT(*) FROM projection_outbox GROUP BY state ORDER BY state")
                    outbox_by_state = {str(state): int(count) for state, count in cur.fetchall()}
                    cur.execute("SELECT version FROM schema_migrations ORDER BY version")
                    migration_versions = [str(row[0]) for row in cur.fetchall()]
                    cur.execute("SELECT COUNT(*) FROM migration_dispositions")
                    disposition_count = cur.fetchone()[0]
                    return {
                        "version": 1,
                        "canonical_head_seq": int(canonical_head),
                        "memory_current_total": int(current_total),
                        "memory_current_active": int(current_active),
                        "memory_current_tombstones": int(current_tombstones),
                        "memory_revision_count": int(revision_count),
                        "operation_count": int(operation_count),
                        "operations_by_state": operations_by_state,
                        "outbox_by_state": outbox_by_state,
                        "migration_versions": migration_versions,
                        "migration_disposition_count": int(disposition_count),
                    }
        finally:
            conn.close()

    def queue_depth(self) -> QueueStatus:
        return self._queue_status("pending", "leased")

    def quarantine_depth(self) -> QueueStatus:
        return self._queue_status("quarantined")

    def _queue_status(self, *states: str) -> QueueStatus:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT COUNT(*), COALESCE(SUM(payload_bytes), 0), MIN(EXTRACT(EPOCH FROM created_at)) FROM projection_outbox WHERE state = ANY(%s)",
                        (list(states),),
                    )
                    count, bytes_used, oldest = cur.fetchone()
                    age = None if oldest is None else max(0.0, time.time() - _timestamp(oldest))
                    return QueueStatus(int(count), int(bytes_used), age)
        finally:
            conn.close()

    def claim_outbox(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 30.0,
        limit: int = 10,
        now: float | None = None,
    ) -> list[OutboxItem]:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        WITH picked AS (
                            SELECT p.operation_id
                            FROM projection_outbox AS p
                            JOIN operations AS o ON o.operation_id = p.operation_id
                            WHERE p.state = 'pending' AND p.available_at <= now()
                            ORDER BY o.canonical_sequence, p.operation_id
                            FOR UPDATE SKIP LOCKED
                            LIMIT %s
                        )
                        UPDATE projection_outbox p
                        SET state = 'leased', lease_owner = %s,
                            lease_until = now() + (%s * interval '1 second'),
                            fencing_epoch = p.fencing_epoch + 1,
                            attempt_count = p.attempt_count + 1
                        FROM picked
                        WHERE p.operation_id = picked.operation_id
                        RETURNING p.operation_id, p.payload_bytes, p.attempt_count,
                                  p.fencing_epoch, p.lease_until,
                                  EXTRACT(EPOCH FROM p.created_at)
                        """,
                        (limit, worker_id, lease_seconds),
                    )
                    rows = cur.fetchall()
                    items = []
                    for row in rows:
                        cur.execute(
                            "UPDATE operations SET state = 'indexing', attempt_count = %s, updated_at = now() WHERE operation_id = %s RETURNING target_memory_id, canonical_sequence, payload_hash",
                            (row[2], row[0]),
                        )
                        op = cur.fetchone()
                        cur.execute(
                            "SELECT revision FROM memory_revisions WHERE operation_id = %s",
                            (row[0],),
                        )
                        revision = cur.fetchone()[0]
                        items.append(
                            OutboxItem(
                                operation_id=row[0],
                                memory_id=op[0],
                                revision=revision,
                                canonical_sequence=op[1],
                                payload_hash=op[2],
                                payload_bytes=row[1],
                                attempt_count=row[2],
                                fencing_epoch=row[3],
                                lease_owner=worker_id,
                                lease_until=_timestamp(row[4]),
                                created_at=row[5],
                            )
                        )
                    return items
        finally:
            conn.close()

    def reclaim_expired_leases(self, *, now: float | None = None) -> int:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE projection_outbox SET state = 'pending', lease_owner = NULL, lease_until = NULL WHERE state = 'leased' AND lease_until <= now()"
                    )
                    return cur.rowcount
        finally:
            conn.close()

    def complete_outbox(self, item: OutboxItem, *, worker_id: str, now: float | None = None) -> None:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE projection_outbox SET state = 'processed', lease_owner = NULL, lease_until = NULL, processed_at = now() WHERE operation_id = %s AND state = 'leased' AND lease_owner = %s AND fencing_epoch = %s AND lease_until > now()",
                        (item.operation_id, worker_id, item.fencing_epoch),
                    )
                    if cur.rowcount != 1:
                        raise FencingError("worker lease is stale, expired, or fenced")
                    cur.execute(
                        "UPDATE operations SET state = 'visible', updated_at = now() WHERE operation_id = %s",
                        (item.operation_id,),
                    )
        finally:
            conn.close()

    def complete_outbox_batch_and_advance(
        self,
        items: list[OutboxItem],
        *,
        worker_id: str,
        alias: str,
        collection_name: str,
        now: float | None = None,
    ) -> int:
        """Fence a Qdrant batch and advance its cursor with visibility.

        Qdrant writes happen before this transaction. A transaction failure
        leaves this durable cursor behind, so an idempotent retry can replay
        derived points without falsely exposing operations as indexed.
        """
        del now
        if not items:
            raise ValueError("an incremental projection batch cannot be empty")
        ordered = sorted(items, key=lambda item: item.canonical_sequence)
        operation_ids = [item.operation_id for item in ordered]
        applied_through = ordered[-1].canonical_sequence
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT collection_name, applied_through_sequence
                        FROM qdrant_projection_state
                        WHERE alias = %s
                        FOR UPDATE
                        """,
                        (alias,),
                    )
                    state = cur.fetchone()
                    if state is None:
                        raise FencingError("Qdrant serving projection state is missing")
                    if state[0] != collection_name:
                        raise FencingError("Qdrant serving projection collection changed")
                    cursor = int(state[1])
                    if any(item.canonical_sequence <= cursor for item in ordered):
                        raise FencingError("incremental projection batch is behind its serving cursor")
                    cur.execute(
                        """
                        SELECT p.operation_id
                        FROM projection_outbox AS p
                        JOIN operations AS o ON o.operation_id = p.operation_id
                        WHERE o.canonical_sequence > %s
                          AND o.canonical_sequence <= %s
                          AND p.state <> 'processed'
                          AND NOT (p.operation_id = ANY(%s))
                        LIMIT 1
                        """,
                        (cursor, applied_through, operation_ids),
                    )
                    if cur.fetchone() is not None:
                        raise FencingError("incremental projection batch has an unprocessed predecessor")
                    for item in ordered:
                        cur.execute(
                            """
                            UPDATE projection_outbox
                            SET state = 'processed', lease_owner = NULL,
                                lease_until = NULL, processed_at = now()
                            WHERE operation_id = %s
                              AND state = 'leased'
                              AND lease_owner = %s
                              AND fencing_epoch = %s
                              AND lease_until > now()
                            """,
                            (item.operation_id, worker_id, item.fencing_epoch),
                        )
                        if cur.rowcount != 1:
                            raise FencingError("worker lease is stale, expired, or fenced")
                        cur.execute(
                            "UPDATE operations SET state = 'visible', updated_at = now() WHERE operation_id = %s",
                            (item.operation_id,),
                        )
                    cur.execute(
                        """
                        UPDATE qdrant_projection_state
                        SET applied_through_sequence = %s, updated_at = now()
                        WHERE alias = %s AND applied_through_sequence = %s
                        """,
                        (applied_through, alias, cursor),
                    )
                    if cur.rowcount != 1:
                        raise FencingError("Qdrant serving projection cursor was fenced")
                    return applied_through
        finally:
            conn.close()

    def reconcile_outbox_through(self, source_sequence: int) -> int:
        """Mark pending projection work covered by a validated rebuild visible.

        Leased rows are not touched: a live worker retains its fencing lease
        and may safely replay an already-materialized point idempotently.
        """
        if source_sequence < 0:
            raise ValueError("source_sequence cannot be negative")
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE projection_outbox AS p
                        SET state = 'processed', lease_owner = NULL,
                            lease_until = NULL, processed_at = now()
                        FROM operations AS o
                        WHERE p.operation_id = o.operation_id
                          AND p.state = 'pending'
                          AND o.canonical_sequence <= %s
                        RETURNING p.operation_id
                        """,
                        (source_sequence,),
                    )
                    operation_ids = [row[0] for row in cur.fetchall()]
                    if operation_ids:
                        cur.execute(
                            """
                            UPDATE operations
                            SET state = 'visible', updated_at = now()
                            WHERE operation_id = ANY(%s)
                            """,
                            (operation_ids,),
                        )
                    return len(operation_ids)
        finally:
            conn.close()

    def requeue_outbox_after(self, after_sequence: int) -> dict[str, int]:
        """Return processed outbox rows after a sequence to pending for replay.

        Quarantined rows are only counted. Attempt counts are kept.
        """
        if after_sequence < 0:
            raise ValueError("after_sequence cannot be negative")
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE projection_outbox AS p
                        SET state = 'pending', lease_owner = NULL,
                            lease_until = NULL, available_at = now()
                        FROM operations AS o
                        WHERE p.operation_id = o.operation_id
                          AND p.state = 'processed'
                          AND o.canonical_sequence > %s
                        RETURNING p.operation_id
                        """,
                        (after_sequence,),
                    )
                    requeued = len(cur.fetchall())
                    cur.execute(
                        """
                        SELECT count(*)
                        FROM projection_outbox AS p
                        JOIN operations AS o ON o.operation_id = p.operation_id
                        WHERE p.state = 'quarantined' AND o.canonical_sequence > %s
                        """,
                        (after_sequence,),
                    )
                    quarantined = int(cur.fetchone()[0])
            return {"requeued": requeued, "quarantined_untouched": quarantined}
        finally:
            conn.close()

    def fail_outbox(
        self,
        item: OutboxItem,
        *,
        worker_id: str,
        error: str,
        now: float | None = None,
    ) -> bool:
        timestamp = time.time() if now is None else now
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT state, lease_owner, fencing_epoch, EXTRACT(EPOCH FROM lease_until), attempt_count, EXTRACT(EPOCH FROM created_at), payload_bytes FROM projection_outbox WHERE operation_id = %s FOR UPDATE",
                        (item.operation_id,),
                    )
                    row = cur.fetchone()
                    lease_until = None if row is None or row[3] is None else float(row[3])
                    if row is None or (
                        row[0] != "leased"
                        or row[1] != worker_id
                        or row[2] != item.fencing_epoch
                        or lease_until is None
                        or lease_until <= timestamp
                    ):
                        raise FencingError("worker lease is stale, expired, or fenced")
                    age = max(0.0, timestamp - float(row[5]))
                    payload_bytes = int(row[6])
                    cur.execute(
                        "SELECT COUNT(*), COALESCE(SUM(payload_bytes), 0) FROM projection_outbox WHERE state = 'quarantined'"
                    )
                    quarantine_count, quarantine_bytes = cur.fetchone()
                    policy = self.quarantine_policy
                    should_quarantine = (
                        row[4] >= policy.max_attempts
                        or age >= policy.max_age_seconds
                    )
                    fits = (
                        quarantine_count + 1 <= policy.max_records
                        and quarantine_bytes + payload_bytes <= policy.max_bytes
                    )
                    new_state = "quarantined" if should_quarantine and fits else "pending"
                    cur.execute(
                        "UPDATE projection_outbox SET state = %s, lease_owner = NULL, lease_until = NULL, last_error = %s::jsonb, available_at = now() WHERE operation_id = %s AND fencing_epoch = %s",
                        (new_state, json.dumps({"error": error}), item.operation_id, item.fencing_epoch),
                    )
                    cur.execute(
                        "UPDATE operations SET state = %s, error_json = %s::jsonb, updated_at = now() WHERE operation_id = %s",
                        ("quarantined" if new_state == "quarantined" else "accepted", json.dumps({"error": error}), item.operation_id),
                    )
                    return new_state == "quarantined"
        finally:
            conn.close()

    def save_generation(
        self,
        candidate: Any,
        *,
        snapshot_metadata: Any | None = None,
    ) -> None:
        manifest_hash = hashlib.sha256(
            canonical_json(candidate.manifest).encode("utf-8")
        ).hexdigest()
        if snapshot_metadata is not None:
            if (
                snapshot_metadata.generation_id != candidate.generation_id
                or snapshot_metadata.source_sequence != candidate.source_sequence
                or snapshot_metadata.collection_name != candidate.collection_name
                or snapshot_metadata.manifest_hash != manifest_hash
            ):
                raise ValueError("Qdrant snapshot metadata is not bound to candidate")
            snapshot_name = snapshot_metadata.snapshot_name
        else:
            snapshot_name = getattr(candidate, "snapshot_name", None)
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT source_sequence,
                               embedding_model_version, preprocessing_version,
                               collection_name, manifest_hash
                        FROM index_generations
                        WHERE generation_id = %s
                        FOR UPDATE
                        """,
                        (candidate.generation_id,),
                    )
                    existing = cur.fetchone()
                    if existing is not None:
                        if (
                            int(existing[0]) != candidate.source_sequence
                            or existing[1] != candidate.embedding_model_version
                            or existing[2] != candidate.preprocessing_version
                            or existing[3] != candidate.collection_name
                            or existing[4] != manifest_hash
                        ):
                            raise ValueError("checkpoint generation is immutable")
                        if snapshot_metadata is not None:
                            cur.execute(
                                """
                                UPDATE index_generations
                                SET snapshot_name = %s,
                                    snapshot_checksum = %s,
                                    snapshot_size = %s
                                WHERE generation_id = %s
                                  AND validation_status IN ('candidate', 'validated')
                                """,
                                (
                                    snapshot_name,
                                    getattr(snapshot_metadata, "snapshot_checksum", None),
                                    getattr(snapshot_metadata, "snapshot_size", None),
                                    candidate.generation_id,
                                ),
                            )
                            if cur.rowcount != 1:
                                raise FencingError("checkpoint cannot bind a snapshot after promotion")
                        return
                    cur.execute(
                        """
                        INSERT INTO index_generations(
                            generation_id, source_sequence,
                            embedding_model_version, preprocessing_version,
                            collection_name, manifest_hash, snapshot_name,
                            snapshot_checksum, snapshot_size, validation_status
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'candidate')
                        """,
                        (
                            candidate.generation_id,
                            candidate.source_sequence,
                            candidate.embedding_model_version,
                            candidate.preprocessing_version,
                            candidate.collection_name,
                            manifest_hash,
                            snapshot_name,
                            getattr(snapshot_metadata, "snapshot_checksum", None),
                            getattr(snapshot_metadata, "snapshot_size", None),
                        ),
                    )
        finally:
            conn.close()

    def mark_generation_validated(self, candidate: Any) -> None:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE index_generations SET validation_status = 'validated', validated_at = now(), collection_name = %s WHERE generation_id = %s",
                        (candidate.collection_name, candidate.generation_id),
                    )
        finally:
            conn.close()

    def mark_generation_promoting(self, candidate: Any) -> None:
        """Record the external Qdrant alias switch before attempting it."""
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE index_generations
                        SET validation_status = 'promoting'
                        WHERE generation_id = %s AND validation_status = 'validated'
                        """,
                        (candidate.generation_id,),
                    )
                    if cur.rowcount != 1:
                        raise FencingError("generation is not validated for promotion")
        finally:
            conn.close()

    def mark_generation_serving(self, candidate: Any) -> None:
        """Compatibility path for non-Qdrant projection backends."""
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE index_generations SET validation_status = 'superseded' WHERE validation_status = 'serving' AND generation_id <> %s",
                        (candidate.generation_id,),
                    )
                    cur.execute(
                        "UPDATE index_generations SET validation_status = 'serving', promoted_at = now() WHERE generation_id = %s AND validation_status = 'validated'",
                        (candidate.generation_id,),
                    )
        finally:
            conn.close()

    def activate_generation_and_projection_state(self, candidate: Any, *, alias: str) -> None:
        """Atomically mark a promoted checkpoint serving and install its cursor."""
        if not alias or not candidate.collection_name:
            raise ValueError("projection alias and collection name are required")
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE index_generations
                        SET validation_status = 'superseded'
                        WHERE validation_status = 'serving' AND generation_id <> %s
                          AND generation_id = (
                              SELECT checkpoint_generation_id
                              FROM qdrant_projection_state WHERE alias = %s
                          )
                        """,
                        (candidate.generation_id, alias),
                    )
                    cur.execute(
                        """
                        UPDATE index_generations
                        SET validation_status = 'serving', promoted_at = now()
                        WHERE generation_id = %s
                          AND validation_status IN ('validated', 'promoting')
                        """,
                        (candidate.generation_id,),
                    )
                    if cur.rowcount != 1:
                        raise FencingError("generation cannot become serving")
                    cur.execute(
                        """
                        INSERT INTO qdrant_projection_state(
                            alias, checkpoint_generation_id, collection_name,
                            applied_through_sequence
                        ) VALUES (%s, %s, %s, %s)
                        ON CONFLICT (alias) DO UPDATE SET
                            checkpoint_generation_id = EXCLUDED.checkpoint_generation_id,
                            collection_name = EXCLUDED.collection_name,
                            applied_through_sequence = EXCLUDED.applied_through_sequence,
                            updated_at = now()
                        """,
                        (
                            alias,
                            candidate.generation_id,
                            candidate.collection_name,
                            candidate.source_sequence,
                        ),
                    )
        finally:
            conn.close()

    def serving_generation_metadata(self, alias: str | None = None) -> dict[str, Any] | None:
        """Return the durable metadata for the generation PostgreSQL serves.

        With an alias, return that alias's checkpoint generation; without one,
        the most recently promoted serving generation.
        """
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT g.generation_id, g.source_sequence, g.collection_name,
                               g.manifest_hash, g.snapshot_name, g.snapshot_checksum,
                               g.snapshot_size
                        FROM index_generations g
                        WHERE g.validation_status = 'serving'
                          AND (%(alias)s::text IS NULL OR g.generation_id = (
                              SELECT s.checkpoint_generation_id
                              FROM qdrant_projection_state s WHERE s.alias = %(alias)s
                          ))
                        ORDER BY g.promoted_at DESC NULLS LAST, g.generation_id DESC
                        LIMIT 1
                        """,
                        {"alias": alias},
                    )
                    row = cur.fetchone()
                    if row is None:
                        return None
                    return {
                        "generation_id": row[0],
                        "source_sequence": int(row[1]),
                        "collection_name": row[2],
                        "manifest_hash": row[3],
                        "snapshot_name": row[4],
                        "snapshot_checksum": row[5],
                        "snapshot_size": None if row[6] is None else int(row[6]),
                    }
        finally:
            conn.close()

    def serving_projection_state(self, alias: str) -> dict[str, Any] | None:
        """Return the mutable alias cursor bound to a serving checkpoint."""
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT s.alias, s.checkpoint_generation_id,
                               s.collection_name, s.applied_through_sequence,
                               g.source_sequence, g.embedding_model_version
                        FROM qdrant_projection_state AS s
                        JOIN index_generations AS g
                          ON g.generation_id = s.checkpoint_generation_id
                        WHERE s.alias = %s AND g.validation_status = 'serving'
                        """,
                        (alias,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        return None
                    return {
                        "alias": row[0],
                        "checkpoint_generation_id": row[1],
                        "collection_name": row[2],
                        "applied_through_sequence": int(row[3]),
                        "checkpoint_source_sequence": int(row[4]),
                        "embedding_model_version": row[5],
                    }
        finally:
            conn.close()

    def serving_generation_candidate_metadata(self) -> dict[str, Any] | None:
        """Return the persisted manifest hash needed to restore a serving projection."""
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT generation_id, source_sequence,
                               manifest_hash, collection_name
                        FROM index_generations
                        WHERE validation_status = 'serving'
                        ORDER BY promoted_at DESC NULLS LAST, generation_id DESC
                        LIMIT 1
                        """
                    )
                    row = cur.fetchone()
                    if row is None:
                        return None
                    return {
                        "generation_id": row[0],
                        "source_sequence": int(row[1]),
                        "manifest_hash": row[2],
                        "collection_name": row[3],
                    }
        finally:
            conn.close()


def _memory_record(row: Any) -> MemoryRecord:
    return MemoryRecord(
        memory_id=row[0],
        revision=row[1],
        parent_revision=row[2],
        content=row[3],
        metadata=_json_value(row[4]),
        content_hash=row[5],
        tombstone=row[6],
        operation_id=row[7],
        canonical_sequence=row[8],
        created_at=_timestamp(row[9]),
        extractor_version=row[10],
        embedding_model_version=row[11],
        preprocessing_version=row[12],
    )


def _result_dict(result: SubmitResult) -> dict[str, Any]:
    return {
        "operation_id": result.operation_id,
        "canonical_sequence": result.canonical_sequence,
        "state": result.state,
        "memory_id": result.memory_id,
        "revision": result.revision,
        "replayed": result.replayed,
    }
