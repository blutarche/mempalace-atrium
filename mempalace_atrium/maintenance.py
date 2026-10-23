"""Explicit, bounded cleanup for redundant PostgreSQL storage."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


_PAYLOAD_BATCH_SIZE = 500
_GENERATION_BATCH_SIZE = 100


def _relation_bytes(conn: Any) -> dict[str, int]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT pg_total_relation_size('operations'), pg_total_relation_size('index_generations')"
        )
        row = cur.fetchone()
    return {"operations": int(row[0]), "index_generations": int(row[1])}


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
    """Report cleanup candidates, optionally clear duplicate payloads and prune generations."""
    if compact and not apply:
        raise ValueError("--compact requires --apply")

    import psycopg

    conn = psycopg.connect(dsn)
    try:
        conn.execute("SET lock_timeout = '5s'")
        before = _relation_bytes(conn)
        payload_candidates = _eligible_payload_count(conn)
        generation_candidates = _eligible_generation_count(conn)
        conn.commit()

        cleared = 0
        pruned = []
        if apply:
            cleared = _clear_payload_batches(conn)
            pruned = _prune_generation_batches(conn)

        if compact:
            conn.commit()
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("VACUUM (FULL, ANALYZE) operations")
                cur.execute("VACUUM (FULL, ANALYZE) index_generations")
            conn.autocommit = False

        after = _relation_bytes(conn)
        conn.commit()
        return {
            "applied": apply,
            "compacted": compact,
            "eligible_payload_rows": payload_candidates,
            "eligible_generations": generation_candidates,
            "cleared_payload_rows": cleared,
            "pruned_generations": len(pruned),
            "pruned_qdrant_artifacts": pruned,
            "relation_bytes_before": before,
            "relation_bytes_after": after,
        }
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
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
