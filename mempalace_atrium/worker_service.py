from __future__ import annotations

import argparse
import signal
import time

from .embedding import load_chroma_minilm
from .postgres import PostgresStore
from .projection import ProjectionManager
from .qdrant import (
    DEFAULT_ATRIUM_QDRANT_ALIAS,
    DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
    QdrantProjectionBackend,
)
from .secret_files import read_owner_secret_file
from .worker import IndexWorker, run_isolated_with_deadline


def _run_worker_batch(
    dsn: str,
    *,
    qdrant_url: str,
    qdrant_api_key: str,
    alias: str,
    collection_prefix: str,
    embedding_model: str,
    embedding_device: str,
    worker_id: str,
    batch_limit: int,
    deadline_seconds: float,
):
    """Build one derived worker runtime inside the killable batch process."""
    store = PostgresStore(dsn)
    vectorizer = None
    if embedding_model == "minilm":
        vectorizer = load_chroma_minilm(device=embedding_device)
    backend = QdrantProjectionBackend(
        qdrant_url,
        alias=alias,
        collection_prefix=collection_prefix,
        api_key=qdrant_api_key,
        timeout_seconds=deadline_seconds,
        vectorizer=vectorizer,
    )
    worker = IndexWorker(
        store,
        ProjectionManager(),
        worker_id=worker_id,
        indexer=None,
        projection_backend=backend,
        deadline_seconds=deadline_seconds,
    )
    return worker.run_once(limit=batch_limit)


def run_worker(
    dsn: str,
    *,
    qdrant_url: str,
    qdrant_api_key: str,
    alias: str,
    embedding_model: str,
    embedding_device: str,
    worker_id: str,
    interval_seconds: float,
    batch_limit: int,
    deadline_seconds: float,
    collection_prefix: str = DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
    once: bool = False,
) -> int:
    # Migrations run before the child loop so a timed-out child never owns
    # schema state. The actual PostgreSQL/Qdrant/embedding runtime is built in
    # each child and can be killed without making a canonical operation visible.
    store = PostgresStore(dsn)
    store.apply_migrations()
    stop = False

    def request_stop(_signal: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    while not stop:
        run_isolated_with_deadline(
            lambda: _run_worker_batch(
                dsn,
                qdrant_url=qdrant_url,
                qdrant_api_key=qdrant_api_key,
                alias=alias,
                collection_prefix=collection_prefix,
                embedding_model=embedding_model,
                embedding_device=embedding_device,
                worker_id=worker_id,
                batch_limit=batch_limit,
                deadline_seconds=deadline_seconds,
            ),
            timeout_seconds=deadline_seconds,
        )
        if once:
            break
        time.sleep(interval_seconds)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the PostgreSQL-to-Qdrant projection worker")
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--qdrant-url", required=True)
    parser.add_argument("--qdrant-api-key-file", required=True)
    parser.add_argument("--alias", default=DEFAULT_ATRIUM_QDRANT_ALIAS)
    parser.add_argument("--collection-prefix", default=DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX)
    parser.add_argument("--embedding-model", choices=("deterministic", "minilm"), default="minilm")
    parser.add_argument("--embedding-device", default="coreml")
    parser.add_argument("--worker-id", default="atrium-index-worker")
    parser.add_argument("--interval-seconds", type=float, default=5.0)
    parser.add_argument("--batch-limit", type=int, default=32)
    parser.add_argument("--deadline-seconds", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    try:
        qdrant_api_key = read_owner_secret_file(
            args.qdrant_api_key_file,
            label="Qdrant collection-scoped token",
        )
    except ValueError as exc:
        parser.error(str(exc))
    return run_worker(
        args.dsn,
        qdrant_url=args.qdrant_url,
        qdrant_api_key=qdrant_api_key,
        alias=args.alias,
        collection_prefix=args.collection_prefix,
        embedding_model=args.embedding_model,
        embedding_device=args.embedding_device,
        worker_id=args.worker_id,
        interval_seconds=args.interval_seconds,
        batch_limit=args.batch_limit,
        deadline_seconds=args.deadline_seconds,
        once=args.once,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
