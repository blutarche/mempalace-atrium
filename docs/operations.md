# Local operations and recovery

This guide describes the disposable developer setup only. It is not a production runbook.

## Local services

`compose.yaml` starts PostgreSQL and Qdrant with project-scoped named volumes and loopback-only published ports. The `.env` file is local and ignored by Git. Use fresh values for each sandbox and do not reuse production credentials or volumes.

Inspect local services with:

```bash
docker compose ps
docker compose logs --tail=100 postgres
```

Logs can contain operational metadata. Review them before sharing. Do not add raw service logs, database dumps, snapshots, migration exports, or `.env` files to an issue or repository.

`docker compose down` stops and removes the containers/network while retaining named volumes. `docker compose down -v` destroys the local database and Qdrant volumes; run it only after verifying they contain nothing you need.

## Backups

The backup CLI can create PostgreSQL and optional Qdrant artifacts and verify hashes/manifests. It does not encrypt or upload them. Its output is plaintext and may contain the complete memory corpus. Keep it outside the repository and use an independently reviewed encrypted, off-host backup process for any data that matters.

A valid recovery exercise restores PostgreSQL into a clean isolated database, rebuilds Qdrant from PostgreSQL, and verifies the projection manifest and watermark. A downloaded Qdrant snapshot alone is not proof of canonical recovery.

## Migration

The Chroma tooling is export-first. Work only from a consistent sealed copy; review every disposition and discrepancy; import into a disposable PostgreSQL target; and compare counts, hashes, provenance, and representative retrieval. The CLI does not switch live traffic. Migration, cutover, rollback, deletion, or repair of a real installation needs a separately approved plan and recovery proof.

## Reclaim redundant PostgreSQL storage

On a disposable database, inspect cleanup candidates and table sizes with:

```bash
python -m mempalace_atrium.maintenance --dsn "$ATRIUM_TEST_PG_DSN"
```

The default command reports counts and bytes without changing stored data. Add `--apply` to clear unused request copies from `operations`, clear the import record copy of accepted migration dispositions whose import revision exists, and prune eligible superseded generation manifests. Cleanup preserves canonical records, all revisions, operation hashes, receipts, and each migration disposition with its reasons and evidence; quarantined and review rows keep their record copy. It retains the latest promoted superseded checkpoint and every checkpoint referenced by a Qdrant cursor. The payload column remains compatible with older writers.

Cleanup commits in batches and can be repeated after an interruption. Each lock wait stops after five seconds. `--apply` makes payloads smaller in future dumps, but does not immediately reclaim PostgreSQL table space.

To reclaim table space, add `--apply --compact`. Compaction uses `VACUUM FULL` on `operations`, `index_generations`, and `migration_dispositions`: it blocks access to each table and requires temporary space for a rewritten copy. Run it only in a maintenance window with enough free disk space.

This command does not delete Qdrant collections or snapshots. The JSON report includes the names associated with pruned generations. Preserve that report if you need those names later. Backup scheduling and retention are unchanged.

In Qdrant mode, API startup reads the durable serving cursor instead of restoring a local corpus. Search still checks semantic hits against canonical records and uses PostgreSQL full-text search during a Qdrant outage. Status and taxonomy return aggregates; ordinary drawer listings use SQL pagination. Date filters and diary reads select IDs and small metadata fields in Python to preserve ISO parsing, Unicode matching, and ordering, then fetch content for the selected page.

## Worker idle polling on serverless PostgreSQL

Each worker poll connects to PostgreSQL and keeps a serverless compute awake. `--idle-interval-seconds` already backs off after an empty poll. To sleep longer while the outbox is empty, set `--empty-idle-interval-seconds` (not below the idle interval) and give the worker and the service the same wake-file path: `--wake-file` on the worker, `--worker-wake-file` or `MEMPALACE_ATRIUM_WORKER_WAKE_FILE` on the service. The service touches the file after each newly committed write, and the worker polls as soon as its modification time changes. The worker checks the file once a second and holds no database connection while it sleeps. A failed touch is logged and never fails the write; the worker then wakes at its interval. The worker keeps the idle interval when the queue still holds pending or leased items after an empty poll, or when the queue check fails.

## Troubleshooting checklist

1. Confirm the Compose project and ports are the intended local sandbox.
2. Confirm PostgreSQL readiness and that the DSN points to the disposable database.
3. Check the service's `/healthz` endpoint for liveness; it does not prove Qdrant freshness.
4. Check canonical and indexed watermarks separately before interpreting search results.
5. Preserve evidence without copying secrets or memory contents into logs or issues.
