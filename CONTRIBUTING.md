# Contributing

Thanks for helping improve MemPalace Atrium. The project is experimental; discuss significant behavior, compatibility, and data-migration changes before implementing them.

## Development

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev,postgres,qdrant]'
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q mempalace_atrium tests
```

The default suite should run without a live database, Qdrant service, credentials, or private configuration. Keep tests deterministic and use fakes/fixtures for external services unless a clearly isolated integration test is explicitly selected.

## Pull requests

- Keep PostgreSQL canonical and Qdrant derived; preserve replay, revision, tombstone, and freshness semantics.
- Add a regression test for each behavior change, including failure and retry paths.
- Do not silently change a compatibility operation into a successful no-op. Return a clear unsupported/error result until behavior is implemented.
- Document operational and security assumptions in the public docs.
- Never include real memory contents, credentials, local paths, backup artifacts, service identifiers, or private deployment configuration.
- Run the checks above and `git diff --check` before submitting.
