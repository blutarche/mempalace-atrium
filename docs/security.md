# Security and privacy notes

This repository is an experimental backend, not a hardened multi-user or Internet-facing service. Treat all demo data as disposable.

## Current controls

- The sample Compose ports bind to loopback, not all network interfaces.
- The HTTP/MCP adapter rejects non-loopback bind addresses and requires a bearer token for `/mcp`.
- Request bodies and authorization headers are not written to the default HTTP log.
- The adapter limits request size and compares bearer tokens using a constant-time comparison.
- Local project mining runs in the producer process; the service does not read an arbitrary host path.
- Qdrant is a derived store. PostgreSQL remains authoritative.

These controls do **not** provide TLS, per-user token issuance/revocation, a production gateway, a formal tenant-isolation guarantee, encrypted backups, or a security audit. Do not expose the adapter or Qdrant to a public or shared network.

## Secrets and local state

- Keep `.env`, `.runtime/`, `.local/`, local backups, database dumps, snapshots, and generated miner manifests out of Git.
- Use fresh random credentials for disposable local services. Never copy credentials from another environment.
- Prefer owner-only secret files or a platform secret manager over command-line arguments. A local environment variable is visible to sufficiently privileged local processes.
- The backup command produces plaintext files and does not encrypt or upload them. Store any real backup only in a separately reviewed encrypted, off-host system.
- Project mining can persist source text in the database. Select a narrow test directory containing synthetic material; do not point it at a home directory or confidential project.

## Reporting a vulnerability

Please do not publish exploit details, credentials, or real memory content in a public issue. Use GitHub's private vulnerability reporting for this repository when available. Include a minimal synthetic reproduction and omit secrets and user data.

## Before any real deployment

Obtain an independent security review; define identity and tenant boundaries; replace the single bearer-token model; add TLS/private ingress; restrict database and Qdrant roles; test authorization failure cases; configure encrypted off-host backup and restore; and rehearse migration and rollback using sealed copies. Do not interpret the local quickstart as approval for production use.
