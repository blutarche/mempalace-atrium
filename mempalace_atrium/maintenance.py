"""Explicit, bounded cleanup for redundant PostgreSQL storage."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .postgres import proven_accepted_import_sql


_PAYLOAD_BATCH_SIZE = 500
_GENERATION_BATCH_SIZE = 100
_DISPOSITION_BATCH_SIZE = 500
_COMPACT_TABLES = ("operations", "index_generations", "migration_dispositions")
_DISPOSITION_RECORD_ELIGIBLE = (
    "md.record_json <> '{}'::jsonb AND " + proven_accepted_import_sql("md")
)


def _relation_bytes(conn: Any) -> dict[str, int]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT pg_total_relation_size('operations'), pg_total_relation_size('index_generations'),"
            " pg_total_relation_size('migration_dispositions')"
        )
        row = cur.fetchone()
    return {"operations": int(row[0]), "index_generations": int(row[1]),
            "migration_dispositions": int(row[2])}


def _eligible_payload_count(conn: Any) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT count(*)
            FROM operations o
            WHERE o.payload_json <> '{}'::jsonb
              AND EXISTS (
                  SELECT 1 FROM memory_revisions r WHERE r.operation_id = o.operation_id
              )
            """
        )
        return int(cur.fetchone()[0])


def _eligible_disposition_record_count(conn: Any) -> int:
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT count(*) FROM migration_dispositions md WHERE {_DISPOSITION_RECORD_ELIGIBLE}"
        )
        return int(cur.fetchone()[0])


def _eligible_generation_count(conn: Any) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT count(*)
            FROM index_generations g
            WHERE g.validation_status = 'superseded'
              AND NOT EXISTS (
                  SELECT 1 FROM qdrant_projection_state p
                  WHERE p.checkpoint_generation_id = g.generation_id
              )
              AND g.generation_id IS DISTINCT FROM (
                  SELECT retained.generation_id
                  FROM index_generations retained
                  WHERE retained.validation_status = 'superseded'
                    AND retained.promoted_at IS NOT NULL
                  ORDER BY retained.promoted_at DESC, retained.generation_id DESC
                  LIMIT 1
              )
            """
        )
        return int(cur.fetchone()[0])


def _clear_payload_batches(conn: Any) -> int:
    total = 0
    while True:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    WITH batch AS (
                        SELECT o.operation_id
                        FROM operations o
                        WHERE o.payload_json <> '{}'::jsonb
                          AND EXISTS (
                              SELECT 1 FROM memory_revisions r
                              WHERE r.operation_id = o.operation_id
                          )
                        ORDER BY o.canonical_sequence, o.operation_id
                        FOR UPDATE OF o SKIP LOCKED
                        LIMIT %s
                    )
                    UPDATE operations o
                    SET payload_json = '{}'::jsonb
                    FROM batch
                    WHERE o.operation_id = batch.operation_id
                    RETURNING o.operation_id
                    """,
                    (_PAYLOAD_BATCH_SIZE,),
                )
                count = len(cur.fetchall())
        total += count
        if count < _PAYLOAD_BATCH_SIZE:
            return total


def _clear_disposition_record_batches(conn: Any) -> int:
    total = 0
    while True:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    WITH batch AS (
                        SELECT md.export_sha256, md.source_row_id
                        FROM migration_dispositions md
                        WHERE {_DISPOSITION_RECORD_ELIGIBLE}
                        ORDER BY md.export_sha256, md.source_row_id
                        FOR UPDATE OF md SKIP LOCKED
                        LIMIT %s
                    )
                    UPDATE migration_dispositions md
                    SET record_json = '{{}}'::jsonb
                    FROM batch
                    WHERE md.export_sha256 = batch.export_sha256
                      AND md.source_row_id = batch.source_row_id
                    RETURNING md.source_row_id
                    """,
                    (_DISPOSITION_BATCH_SIZE,),
                )
                count = len(cur.fetchall())
        total += count
        if count < _DISPOSITION_BATCH_SIZE:
            return total


def _prune_generation_batches(conn: Any) -> list[dict[str, str | None]]:
    artifacts = []
    while True:
        with conn.transaction():
            with conn.cursor() as cur:
                # Promotions update this table. The table-scoped lock makes the
                # retention checkpoint choice stable for this bounded batch.
                cur.execute("LOCK TABLE index_generations IN SHARE ROW EXCLUSIVE MODE")
                cur.execute(
                    """
                    WITH batch AS (
                        SELECT g.generation_id
                        FROM index_generations g
                        WHERE g.validation_status = 'superseded'
                          AND NOT EXISTS (
                              SELECT 1 FROM qdrant_projection_state p
                              WHERE p.checkpoint_generation_id = g.generation_id
                          )
                          AND g.generation_id IS DISTINCT FROM (
                              SELECT retained.generation_id
                              FROM index_generations retained
                              WHERE retained.validation_status = 'superseded'
                                AND retained.promoted_at IS NOT NULL
                              ORDER BY retained.promoted_at DESC, retained.generation_id DESC
                              LIMIT 1
                          )
                        ORDER BY g.promoted_at NULLS LAST, g.generation_id
                        FOR UPDATE OF g SKIP LOCKED
                        LIMIT %s
                    )
                    DELETE FROM index_generations g
                    USING batch
                    WHERE g.generation_id = batch.generation_id
                    RETURNING g.generation_id, g.collection_name, g.snapshot_name
                    """,
                    (_GENERATION_BATCH_SIZE,),
                )
                rows = cur.fetchall()
                count = len(rows)
                artifacts.extend({"generation_id": generation_id, "collection_name": collection_name,
                                  "snapshot_name": snapshot_name}
                                 for generation_id, collection_name, snapshot_name in rows)
        if count < _GENERATION_BATCH_SIZE:
            return artifacts


def run_maintenance(dsn: str, *, apply: bool = False, compact: bool = False) -> dict[str, Any]:
    """Report cleanup candidates; optionally clear duplicate copies and prune generations."""
    if compact and not apply:
        raise ValueError("--compact requires --apply")

    import psycopg

    conn = psycopg.connect(dsn)
    try:
        conn.execute("SET lock_timeout = '5s'")
        before = _relation_bytes(conn)
        payload_candidates = _eligible_payload_count(conn)
        disposition_candidates = _eligible_disposition_record_count(conn)
        generation_candidates = _eligible_generation_count(conn)
        conn.commit()

        cleared = 0
        cleared_dispositions = 0
        pruned = []
        if apply:
            cleared = _clear_payload_batches(conn)
            cleared_dispositions = _clear_disposition_record_batches(conn)
            pruned = _prune_generation_batches(conn)

        if compact:
            conn.commit()
            conn.autocommit = True
            with conn.cursor() as cur:
                for table in _COMPACT_TABLES:
                    cur.execute(f"VACUUM (FULL, ANALYZE) {table}")
            conn.autocommit = False

        after = _relation_bytes(conn)
        conn.commit()
        return {
            "applied": apply,
            "compacted": compact,
            "eligible_payload_rows": payload_candidates,
            "eligible_disposition_records": disposition_candidates,
            "eligible_generations": generation_candidates,
            "cleared_payload_rows": cleared,
            "cleared_disposition_records": cleared_dispositions,
            "pruned_generations": len(pruned),
            "pruned_qdrant_artifacts": pruned,
            "relation_bytes_before": before,
            "relation_bytes_after": after,
        }
    finally:
        conn.close()


def requeue_outbox(dsn: str, *, after_sequence: int) -> dict[str, Any]:
    """Replay processed outbox rows after a sequence into a newly promoted generation."""
    from .postgres import PostgresStore

    counts = PostgresStore(dsn).requeue_outbox_after(after_sequence)
    return {"after_sequence": after_sequence, **counts}


def _requeue_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="maintenance requeue-outbox",
        description="Set processed projection outbox rows after a sequence back to pending",
    )
    parser.add_argument("--dsn", required=True, help="PostgreSQL connection string")
    parser.add_argument("--after-sequence", type=int, required=True)
    args = parser.parse_args(argv)
    if args.after_sequence < 0:
        parser.error("--after-sequence must be >= 0")
    try:
        report = requeue_outbox(args.dsn, after_sequence=args.after_sequence)
    except Exception:
        print("requeue failed; connection details and server error were withheld", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] == "requeue-outbox":
        return _requeue_main(arguments[1:])
    argv = arguments
    parser = argparse.ArgumentParser(
        description="Report or explicitly clean redundant Atrium PostgreSQL storage",
        epilog="Qdrant collections and snapshots are untouched; pruned artifact names are included in the report.",
    )
    parser.add_argument("--dsn", required=True, help="PostgreSQL connection string")
    parser.add_argument("--apply", action="store_true", help="apply bounded cleanup batches")
    parser.add_argument("--compact", action="store_true", help="run VACUUM FULL ANALYZE; blocks table access and needs rewrite space")
    args = parser.parse_args(argv)
    if args.compact and not args.apply:
        parser.error("--compact requires --apply")

    try:
        report = run_maintenance(args.dsn, apply=args.apply, compact=args.compact)
    except Exception:
        print("maintenance failed; connection details and server error were withheld", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
