# MemPalace Atrium

**An experimental reference backend for durable memory writes and rebuildable semantic search.** PostgreSQL is the source of truth; Qdrant is an optional, derived index.

> **Status: experimental.** This is not a drop-in replacement for MemPalace, not a supported production deployment, and not an official MemPalace release. It does not migrate, modify, or connect to an existing memory store by default. Use disposable local data only while evaluating it.

![Architecture overview](docs/architecture.svg)

Open the [offline architecture diagram](docs/architecture.html) or read the [architecture guide](docs/architecture.md) for the write path, read path, and data-ownership boundaries.

## What it explores

- **Canonical writes:** PostgreSQL stores operation receipts, immutable revisions and tombstones, current state, and the indexing outbox in one transaction.
- **Replay safety:** deterministic operation IDs make retries resolve to the original result; reusing an ID with a different payload is rejected.
- **Rebuildable retrieval:** Qdrant holds a derived semantic projection that can be validated and rebuilt from PostgreSQL. Bounded lexical retrieval provides an explicit fallback.
- **Bounded asynchronous indexing:** leases, fencing, queue limits, retry state, and quarantine keep projection work separate from the durable write acknowledgement.
- **Careful migration tools:** Chroma export and disposition tooling is separate from cutover; it does not switch traffic or modify a source database.
- **Local project import:** an opt-in producer reads a specifically selected directory and submits bounded batches. The service itself does not read arbitrary host paths.

`InMemoryPostgres` is a test double only; it is not a persistence fallback. The HTTP/MCP adapter binds to loopback and uses a bearer token, but it is not a public network gateway. Legacy MemPalace tool names are exposed for compatibility discovery; some operations intentionally return `UNSUPPORTED_OPERATION` and are not implemented here.

## Try it locally

The quickstart uses an isolated local PostgreSQL container and synthetic records. It never needs a real MemPalace database or credentials.

1. Install the test and PostgreSQL extras:

   ```bash
   uv venv --python 3.11 .venv
   uv pip install --python .venv/bin/python -e '.[dev,postgres,qdrant]'
   .venv/bin/python -m pytest -q
   ```

2. Follow [docs/quickstart.md](docs/quickstart.md) to start a loopback-only disposable database and exercise the local adapter. Qdrant is optional for the first smoke test.

For the data flow and boundaries, see [the architecture guide](docs/architecture.md). For local-only operation and cleanup, see [docs/operations.md](docs/operations.md). Read [the security notes](docs/security.md) before using real data.

## Project maturity

| Area | Current scope |
| --- | --- |
| PostgreSQL canonical store and migration runner | Implemented; exercised by the automated test suite |
| Qdrant projection, validation, worker, and rebuild seams | Implemented as an experimental path; evaluate against disposable services before relying on it |
| Loopback HTTP/MCP adapter | Implemented for the current memory API; bearer-token protected |
| Full MemPalace compatibility | Incomplete; advertised legacy operations may be unsupported |
| Encrypted off-host backup, production gateway, monitoring, HA, and cutover | Not provided by this repository |

A passing test suite is not a production readiness claim. In particular, the backup CLI writes plaintext local artifacts and does not encrypt or upload them. The production migration, recovery, authorization, and operational controls remain the responsibility of a separately reviewed deployment.

## Repository map

- `mempalace_atrium/` — service, canonical store, projection, worker, migration and CLI code
- `mempalace_atrium/migrations/` — PostgreSQL schema migrations
- `tests/` — isolated unit and contract tests
- `compose.yaml` — disposable local PostgreSQL and Qdrant dependencies, bound to loopback
- `docs/` — architecture, quickstart, security, and operations guidance

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please do not add real memory content, database dumps, service credentials, local deployment files, or machine-specific configuration to issues or pull requests.

## License

MIT; see [LICENSE](LICENSE).
