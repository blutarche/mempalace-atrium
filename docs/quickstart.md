# Local quickstart

This walkthrough is for a disposable developer sandbox. It uses a fresh local database, synthetic content, and loopback-only ports. Do not substitute a production database, a real MemPalace corpus, or a reused credential.

## Requirements

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/)
- Docker with the Compose plugin

## 1. Install and run the tests

From the repository root:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev,postgres,qdrant]'
.venv/bin/python -m pytest -q
```

The tests do not require a running PostgreSQL or Qdrant server.

## 2. Create local-only secrets

Copy the blank template, then generate fresh secrets locally. The script refuses to overwrite non-empty secret fields and sets the file to owner-only permissions. It prints no secret values.

```bash
cp .env.example .env
python3 - <<'PY'
import os
import secrets
from pathlib import Path

path = Path('.env')
lines = path.read_text().splitlines()
secret_names = {'POSTGRES_PASSWORD', 'QDRANT_API_KEY', 'MEMPALACE_ATRIUM_TOKEN'}
found = set()
updated = []
for line in lines:
    name, sep, value = line.partition('=')
    if sep and name in secret_names:
        found.add(name)
        if value.strip():
            raise SystemExit(f'{name} is already set; refusing to overwrite it')
        line = f'{name}={secrets.token_urlsafe(32)}'
    updated.append(line)
if found != secret_names:
    raise SystemExit('The .env template is missing one or more required secret fields')
path.write_text('\n'.join(updated) + '\n')
os.chmod(path, 0o600)
PY
```

`.env` is ignored by Git. Keep it local; do not paste its contents into a chat, issue, log, or pull request.

## 3. Start isolated dependencies

```bash
docker compose up -d postgres
```

The Compose file binds the database only to `127.0.0.1`. Qdrant is available as an optional local dependency, but this quickstart does not configure or promote a serving projection.

## 4. Start the canonical-only adapter

In one terminal, load the local values and start the adapter:

```bash
set -a
. ./.env
set +a
export MEMPALACE_ATRIUM_DSN="postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@127.0.0.1:${POSTGRES_PORT}/${POSTGRES_DB}"
.venv/bin/mempalace-atrium-serve --port 8766
```

The adapter applies schema migrations at startup, uses PostgreSQL as the canonical store, and binds to loopback. This first smoke test deliberately omits Qdrant so the limits of the demo are clear.

In a second terminal, from the same repository directory, check liveness:

```bash
curl --fail http://127.0.0.1:8766/healthz
```

You can submit a clearly synthetic record through the authenticated MCP endpoint. The token is read from the ignored `.env` file and piped to `curl` on standard input, so it is not placed in the `curl` command-line arguments or shell history:

```bash
set -a
. ./.env
set +a
printf 'Authorization: Bearer %s\n' "$MEMPALACE_ATRIUM_TOKEN" | curl --fail http://127.0.0.1:8766/mcp --header @- -H 'Content-Type: application/json' --data '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"memory_submit","arguments":{"operation_id":"quickstart-demo-1","content":"Synthetic local quickstart record; safe to delete."}}}'
```

The service requires bearer authentication for `/mcp`; `/healthz` is an unauthenticated liveness check. Do not submit personal, confidential, or production memory content to this demo.

## 5. Stop the sandbox

Stop the adapter with Ctrl-C, then stop the containers:

```bash
docker compose down
```

This preserves the named local volumes. Use `docker compose down -v` only when you have confirmed those volumes contain disposable test data; it permanently deletes the sandbox database and Qdrant data.

## What this quickstart does not prove

It verifies local installation, unit/contract tests, PostgreSQL schema startup, loopback binding, and an authenticated canonical write. It does **not** verify Qdrant indexing, semantic retrieval, backup encryption, off-host recovery, multi-user authorization, TLS, production migration, or high availability. See [Architecture](architecture.md), [Security](security.md), and [Operations](operations.md) for the boundary and next steps.
