from __future__ import annotations

import argparse
import os
import signal
import time
from collections.abc import Callable
from typing import Any

from .embedding import EMBEDDING_SPECS, embedding_spec, load_embedding
from .postgres import PostgresStore
from .projection import ProjectionManager
from .qdrant import (
    DEFAULT_ATRIUM_QDRANT_ALIAS,
    DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
    QdrantProjectionBackend,
)
from .secret_files import read_owner_secret_file
from .worker import IndexWorker, PersistentIsolatedRunner


class _LazyVectorizer:
    def __init__(self, alias: str, device: str, model_dir: str | None = None) -> None:
        self.alias = alias
        self.device = device
        self.model_dir = model_dir
        # The pinned spec is known without loading the model, so the serving
        # fingerprint can be checked before the expensive load.
        self.spec = embedding_spec(alias)
        self._provider: Any | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._provider is None:
            self._provider = load_embedding(
                self.alias, device=self.device, model_dir=self.model_dir
            )
        return self._provider.embed_documents(texts)


# Per-child state: the forked batch child keeps the loaded model across batches.
# The parent never calls _run_worker_batch, so it never holds a model.
_VECTORIZERS: dict[tuple[str, str, str | None], _LazyVectorizer] = {}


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
    embedding_model_dir: str | None = None,
):
    """Build one derived worker runtime inside the killable batch process."""
    store = PostgresStore(dsn)
    vectorizer = None
    if embedding_model != "deterministic":
        key = (embedding_model, embedding_device, embedding_model_dir)
        vectorizer = _VECTORIZERS.get(key)
        if vectorizer is None:
            vectorizer = _VECTORIZERS[key] = _LazyVectorizer(
                embedding_model, embedding_device, embedding_model_dir
            )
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
        # The lease must outlive the killable batch deadline, or completion is fenced out.
        lease_seconds=deadline_seconds + 30.0,
    )
    return worker.run_once(limit=batch_limit)


def _sleep_unless_stopped(seconds: float, stopped: Callable[[], bool]) -> None:
    # Short slices keep SIGTERM/SIGINT responsive during a long idle sleep.
    remaining = seconds
    while remaining > 0 and not stopped():
        slice_seconds = min(remaining, 1.0)
        time.sleep(slice_seconds)
        remaining -= slice_seconds


def _wake_mtime(path: str) -> int | None:
    """Wake-file modification time in ns, or None while it is missing or unreadable."""
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _queue_is_empty(
    store: PostgresStore,
    idle_interval_seconds: float,
    empty_idle_interval_seconds: float | None,
) -> bool:
    """Whether the longer empty-queue sleep applies; any doubt keeps the idle interval."""
    if empty_idle_interval_seconds is None or empty_idle_interval_seconds <= idle_interval_seconds:
        return False
    try:
        return store.queue_depth().records == 0
    except Exception:
        return False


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
    idle_interval_seconds: float | None = None,
    empty_idle_interval_seconds: float | None = None,
    wake_file: str | None = None,
    embedding_model_dir: str | None = None,
) -> int:
    # Migrations run before the child loop so a timed-out child never owns
    # schema state. The actual PostgreSQL/Qdrant/embedding runtime is built in
    # each child and can be killed without making a canonical operation visible.
    store = PostgresStore(dsn)
    store.apply_migrations()
    stop = False
    if idle_interval_seconds is None:
        idle_interval_seconds = interval_seconds

    def request_stop(_signal: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    runner = PersistentIsolatedRunner(_run_worker_batch)
    try:
        while not stop:
            # Recorded before the poll: a write committed during the poll or the
            # sleep-length query below must still end the sleep.
            wake_baseline = _wake_mtime(wake_file) if wake_file else None
            result = runner.run(
                {
                    "dsn": dsn,
                    "qdrant_url": qdrant_url,
                    "qdrant_api_key": qdrant_api_key,
                    "alias": alias,
                    "collection_prefix": collection_prefix,
                    "embedding_model": embedding_model,
                    "embedding_device": embedding_device,
                    "embedding_model_dir": embedding_model_dir,
                    "worker_id": worker_id,
                    "batch_limit": batch_limit,
                    "deadline_seconds": deadline_seconds,
                },
                timeout_seconds=deadline_seconds,
            )
            if once:
                break
            # Idle backoff lets a serverless Postgres compute suspend between polls.
            had_work = getattr(result, "claimed", 1) > 0
            if had_work:
                sleep_seconds = interval_seconds
            elif _queue_is_empty(store, idle_interval_seconds, empty_idle_interval_seconds):
                sleep_seconds = empty_idle_interval_seconds
            else:
                sleep_seconds = idle_interval_seconds
            if wake_file:
                _sleep_unless_stopped(
                    sleep_seconds,
                    lambda: stop or _wake_mtime(wake_file) != wake_baseline,
                )
            else:
                _sleep_unless_stopped(sleep_seconds, lambda: stop)
    finally:
        runner.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the PostgreSQL-to-Qdrant projection worker")
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--qdrant-url", required=True)
    parser.add_argument("--qdrant-api-key-file", required=True)
    parser.add_argument("--alias", default=DEFAULT_ATRIUM_QDRANT_ALIAS)
    parser.add_argument("--collection-prefix", default=DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX)
    parser.add_argument("--embedding-model", choices=("deterministic", *EMBEDDING_SPECS), default="minilm")
    parser.add_argument("--embedding-device", default="coreml")
    parser.add_argument("--embedding-model-dir")
    parser.add_argument("--worker-id", default="atrium-index-worker")
    parser.add_argument("--interval-seconds", type=float, default=5.0)
    parser.add_argument("--idle-interval-seconds", type=float, default=None)
    parser.add_argument("--empty-idle-interval-seconds", type=float, default=None)
    parser.add_argument("--wake-file")
    parser.add_argument("--batch-limit", type=int, default=32)
    parser.add_argument("--deadline-seconds", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if args.embedding_model_dir and args.embedding_model == "deterministic":
        parser.error("--embedding-model-dir requires a real --embedding-model")
    if args.idle_interval_seconds is not None:
        if args.idle_interval_seconds <= 0:
            parser.error("--idle-interval-seconds must be greater than 0")
        if args.idle_interval_seconds < args.interval_seconds:
            parser.error("--idle-interval-seconds must be >= --interval-seconds")
    if args.empty_idle_interval_seconds is not None:
        if args.empty_idle_interval_seconds <= 0:
            parser.error("--empty-idle-interval-seconds must be greater than 0")
        idle_floor = (
            args.idle_interval_seconds
            if args.idle_interval_seconds is not None
            else args.interval_seconds
        )
        if args.empty_idle_interval_seconds < idle_floor:
            parser.error(
                "--empty-idle-interval-seconds must be >= --idle-interval-seconds "
                "(--interval-seconds when unset)"
            )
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
        idle_interval_seconds=args.idle_interval_seconds,
        empty_idle_interval_seconds=args.empty_idle_interval_seconds,
        wake_file=args.wake_file,
        embedding_model_dir=args.embedding_model_dir,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
