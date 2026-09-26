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

## Troubleshooting checklist

1. Confirm the Compose project and ports are the intended local sandbox.
2. Confirm PostgreSQL readiness and that the DSN points to the disposable database.
3. Check the service's `/healthz` endpoint for liveness; it does not prove Qdrant freshness.
4. Check canonical and indexed watermarks separately before interpreting search results.
5. Preserve evidence without copying secrets or memory contents into logs or issues.
