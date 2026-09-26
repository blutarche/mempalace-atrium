# ADR 0001: PostgreSQL as canonical memory, Qdrant as derived retrieval

- **Status:** Prototype design decision; not production approval
- **Scope:** Experimental memory-service backend

## Context

Durable writes and semantic retrieval have different availability and recovery requirements. Treating a vector index as the only durable store makes recovery and write acknowledgement harder to reason about. A replacement must also avoid destructive migration and must report when its derived search view is stale.

## Decision

Use PostgreSQL as the canonical store and operation journal. Use Qdrant only as a derived semantic-retrieval projection that can be validated and rebuilt from PostgreSQL.

A successful mutation acknowledgement means the PostgreSQL transaction committed. It does not mean semantic indexing is already current.

## Canonical PostgreSQL responsibilities

PostgreSQL owns:

- immutable memory revisions and tombstones;
- current-memory materialization;
- operation IDs, payload hashes, provenance, and operation state;
- canonical sequence/watermark allocation;
- transactional projection-outbox admission;
- fenced indexing leases, retry state, and bounded quarantine;
- durable projection-generation metadata.

The same operation ID with the same payload resolves to one logical operation. Reusing the ID with a different payload is rejected.

## Derived Qdrant responsibilities

Qdrant stores vectors and retrieval payloads only. Candidate generations are written separately and validated against canonical PostgreSQL state before promotion through the serving alias. Failed candidate writes or validation must not replace the last validated serving projection. Transport errors must not be interpreted as an empty or missing collection.

A Qdrant snapshot is an optional fast-recovery artifact. The authoritative recovery path is PostgreSQL restore followed by a deterministic Qdrant rebuild and manifest/watermark validation.

## Retrieval and failure behavior

The API prefers semantic retrieval when Qdrant is configured and healthy. Bounded canonical lexical retrieval remains available as an explicit fallback. Search results report canonical and indexed watermarks, generation, freshness, and degraded/error state so callers can distinguish current results from stale or unavailable indexing.

Indexing is isolated from canonical write acknowledgement. Admission and retry queues are bounded; overload should fail explicitly rather than consume unbounded resources.

## Migration and scope

Migration tooling is export-first and non-destructive. It must operate on a consistent sealed source copy, preserve provenance, report discrepancies, and require separate review and recovery evidence before any cutover. The tools in this repository do not modify the source store, switch traffic, or authorize a production migration.

This ADR documents the prototype's design, not its operational readiness. Production use would additionally require independent security review, encrypted off-host backups, restore drills, explicit service objectives, authorization and isolation design, monitoring, and a rehearsed rollback plan.
