# Architecture

Atrium separates **durable acceptance** from **semantic indexing**. PostgreSQL owns the canonical record and the work needed to update the derived index; Qdrant can be discarded and rebuilt from canonical data.

![PostgreSQL-canonical, Qdrant-projection data flow](architecture.svg)

## Write path

1. A client or explicitly selected local producer submits a bounded request with a stable operation ID.
2. The adapter authenticates the request and validates its size and shape.
3. One PostgreSQL transaction records the operation receipt, immutable memory revision (or tombstone), current head, canonical sequence, and projection-outbox entry.
4. The API acknowledges only after that transaction commits. A retry with the same operation ID and payload resolves to the existing operation; a different payload under that ID is rejected.
5. A separate worker claims outbox work under a lease/fencing epoch, creates or updates the derived projection, and records its progress. Projection failure does not roll back an already committed canonical write.

## Read path

Search prefers the configured Qdrant projection and checks returned records against canonical current state. When semantic search is unavailable or stale, the API can use bounded PostgreSQL lexical retrieval and reports freshness/degradation metadata rather than presenting the index as current.

## Data ownership

- **PostgreSQL — canonical:** operations, revisions, tombstones, current state, outbox, leases, receipts, and durable serving-generation metadata.
- **Qdrant — derived:** vectors and retrieval payloads for a validated generation. It is not the source of truth.
- **Local producer — filesystem access:** project mining happens client-side; the server receives bounded authenticated batches and does not walk arbitrary paths.
- **InMemoryPostgres — tests only:** a transaction-behavior test double, never an automatic runtime fallback.

## Important boundaries

- The bundled HTTP/MCP adapter is loopback-only and bearer-token protected. A loopback bind is not a private network deployment plan.
- Legacy tool names may be discoverable without having complete behavior; unsupported operations return explicit errors.
- The Chroma migration tools export and compare data. They do not alter the source, switch traffic, or approve a production cutover.
- A Qdrant snapshot is a recovery convenience, not a canonical backup. Restore PostgreSQL and rebuild/validate the projection for the authoritative recovery path.

See [Security](security.md) for trust limitations and [Operations](operations.md) for local data-handling cautions.
