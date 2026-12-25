from __future__ import annotations

import argparse
import json
from typing import Any

from .embedding import EMBEDDING_SPECS, load_embedding
from .postgres import PostgresStore
from .projection import ProjectionManager
from .qdrant import (
    DEFAULT_ATRIUM_QDRANT_ALIAS,
    DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
    QdrantProjectionBackend,
)
from .secret_files import read_owner_secret_file


def rebuild_from_canonical(
    dsn: str,
    *,
    qdrant_url: str,
    qdrant_api_key: str,
    alias: str,
    collection_prefix: str,
    embedding_model: str,
    embedding_device: str,
    deadline_seconds: float,
) -> dict[str, Any]:
    """Rebuild and promote a Qdrant generation from PostgreSQL only."""
    store = PostgresStore(dsn)
    store.apply_migrations()
    vectorizer = None
    if embedding_model != "deterministic":
        vectorizer = load_embedding(embedding_model, device=embedding_device)
    backend = QdrantProjectionBackend(
        qdrant_url,
        alias=alias,
        collection_prefix=collection_prefix,
        api_key=qdrant_api_key,
        timeout_seconds=deadline_seconds,
        vectorizer=vectorizer,
    )
    candidate, snapshot = backend.rebuild_from_postgres(
        store,
        ProjectionManager(),
        deadline_seconds=deadline_seconds,
    )
    return {
        "collection_name": candidate.collection_name,
        "generation_id": candidate.generation_id,
        "records": len(candidate.records),
        "snapshot_checksum": snapshot.snapshot_checksum,
        "snapshot_name": snapshot.snapshot_name,
        "snapshot_size": snapshot.snapshot_size,
        "source_sequence": candidate.source_sequence,
        "status": "serving",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild a validated Qdrant serving generation from PostgreSQL"
    )
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--qdrant-url", required=True)
    parser.add_argument("--qdrant-api-key-file", required=True)
    parser.add_argument("--alias", default=DEFAULT_ATRIUM_QDRANT_ALIAS)
    parser.add_argument(
        "--collection-prefix",
        default=DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
    )
    parser.add_argument(
        "--embedding-model", choices=("deterministic", *EMBEDDING_SPECS), default="minilm"
    )
    parser.add_argument("--embedding-device", default="coreml")
    parser.add_argument("--deadline-seconds", type=float, default=900.0)
    args = parser.parse_args(argv)
    try:
        qdrant_api_key = read_owner_secret_file(
            args.qdrant_api_key_file,
            label="Qdrant collection-scoped token",
        )
    except ValueError as exc:
        parser.error(str(exc))
    result = rebuild_from_canonical(
        args.dsn,
        qdrant_url=args.qdrant_url,
        qdrant_api_key=qdrant_api_key,
        alias=args.alias,
        collection_prefix=args.collection_prefix,
        embedding_model=args.embedding_model,
        embedding_device=args.embedding_device,
        deadline_seconds=args.deadline_seconds,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
