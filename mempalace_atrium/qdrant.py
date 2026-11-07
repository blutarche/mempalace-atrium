from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import ssl
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager, Mapping, cast
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from .errors import ProjectionValidationError, QdrantNotConfigured
from .hashing import canonical_json


DEFAULT_ATRIUM_QDRANT_ALIAS = "mempalace-atrium--serving"
DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX = "mempalace-atrium--generation"
_MAX_IDLE_CONNECTIONS = 4
_STALE_CONNECTION_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    BrokenPipeError,
    ConnectionResetError,
)


class _QdrantNotFound(RuntimeError):
    """A requested Qdrant resource does not exist."""


@dataclass(frozen=True)
class QdrantSnapshotMetadata:
    generation_id: str
    source_sequence: int
    collection_name: str
    manifest_hash: str
    snapshot_name: str | None
    snapshot_checksum: str | None = None
    snapshot_size: int | None = None


def verify_embedding_fingerprint(
    serving_state: Any,
    expected_model_version: str | None,
) -> None:
    """Refuse a vectorizer whose model differs from the serving generation's.

    A null recorded version (legacy generation) or no expected version
    (deterministic vectors) skips the check.
    """
    if expected_model_version is None or not isinstance(serving_state, dict):
        return
    recorded = serving_state.get("embedding_model_version")
    if recorded is not None and recorded != expected_model_version:
        raise ProjectionValidationError(
            "serving generation was built with embedding model "
            f"{recorded!r} but this process is configured for {expected_model_version!r}; "
            "rebuild a new alias with the configured model or fix the configuration"
        )


class QdrantProjectionBackend:
    """Real Qdrant REST projection adapter.

    Qdrant is never canonical here. Each candidate generation is written to a
    separate collection, validated against the exact PostgreSQL-derived
    manifest, then optionally promoted through a Qdrant alias. The adapter uses
    only the local REST URL and has no external-service fallback.
    """

    requires_durable_projection_state = True

    def __init__(
        self,
        endpoint: str,
        *,
        alias: str = DEFAULT_ATRIUM_QDRANT_ALIAS,
        collection_prefix: str = DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
        serving_collection: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 5.0,
        vectorizer: Callable[..., Any] | None = None,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        endpoint = endpoint.rstrip("/")
        if not endpoint:
            raise QdrantNotConfigured("a local Qdrant REST URL is required")
        self.endpoint = endpoint
        self.alias = alias
        self.collection_prefix = collection_prefix
        self._bound_serving_collection: str | None = None
        if serving_collection is not None:
            self.bind_serving_collection(serving_collection)
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.vectorizer = vectorizer or deterministic_vector
        self._opener = opener
        self._use_pool = opener is urlopen
        self._pool_lock = threading.Lock()
        self._idle_connections: list[http.client.HTTPConnection] = []
        self._tls_context: ssl.SSLContext | None = None
        parts = urlsplit(endpoint)
        self._scheme = parts.scheme
        self._netloc_host = parts.hostname
        self._netloc_port = parts.port
        self._path_prefix = parts.path

    @property
    def expected_embedding_model_version(self) -> str | None:
        spec = getattr(self.vectorizer, "spec", None)
        return getattr(spec, "model_version", None)

    def verify_serving_embedding_version(self, serving_state: Any) -> None:
        verify_embedding_fingerprint(serving_state, self.expected_embedding_model_version)

    @property
    def name(self) -> str:
        return "qdrant-rest"

    def collection_name(self, generation_id: str) -> str:
        safe_generation = generation_id.replace("-", "")
        return f"{self.collection_prefix}-{safe_generation}"

    def bind_serving_collection(self, collection_name: str) -> None:
        """Bind a scoped data-plane client to a canonical cursor collection.

        Aliases are Core control-plane resources. A Qdrant `prw` JWT is scoped
        to a collection and deliberately cannot enumerate aliases, so runtime
        reads and incrementals use the PostgreSQL cursor's physical collection.
        """
        expected_prefix = f"{self.collection_prefix}-"
        if not collection_name.startswith(expected_prefix):
            raise ProjectionValidationError(
                f"serving collection is outside this tenant namespace: {collection_name!r}"
            )
        self._bound_serving_collection = collection_name

    @staticmethod
    def point_id(memory_id: str, revision: int | None = None) -> str:
        """Return the stable derived point identity for one canonical memory.

        A Qdrant point represents the current canonical head, not an immutable
        revision.  Revisions remain in the payload and PostgreSQL; replacing a
        point at this identity makes retrying an incremental write idempotent.
        The optional parameter retains source compatibility with older callers
        while deliberately not affecting the derived identity.
        """
        del revision
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"mempalace:{memory_id}"))

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Api-Key"] = self.api_key
        timeout = min(
            self.timeout_seconds,
            timeout_seconds or self.timeout_seconds,
        )
        if self._use_pool:
            raw = self._pooled_request(method, path, data, headers, timeout)
        else:
            request = Request(
                f"{self.endpoint}{path}",
                data=data,
                method=method,
                headers=headers,
            )
            try:
                with self._opener(request, timeout=timeout) as response:
                    raw = response.read()
            except HTTPError as exc:
                if exc.code == 404:
                    raise _QdrantNotFound(f"Qdrant request {method} {path} returned 404") from exc
                raise RuntimeError(f"Qdrant request {method} {path} failed") from exc
            except (URLError, TimeoutError, OSError) as exc:
                raise RuntimeError(f"Qdrant request {method} {path} failed: {exc}") from exc
        if not raw:
            return {}
        decoded = json.loads(raw.decode("utf-8"))
        if isinstance(decoded, dict) and decoded.get("status") == "error":
            raise RuntimeError(f"Qdrant request {method} {path}: {decoded}")
        return decoded

    def _new_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self._scheme == "https":
            if self._tls_context is None:
                self._tls_context = ssl.create_default_context()
            return http.client.HTTPSConnection(
                self._netloc_host, self._netloc_port, timeout=timeout, context=self._tls_context
            )
        return http.client.HTTPConnection(self._netloc_host, self._netloc_port, timeout=timeout)

    def _acquire_connection(self, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        with self._pool_lock:
            conn = self._idle_connections.pop() if self._idle_connections else None
        if conn is None:
            return self._new_connection(timeout), False
        conn.timeout = timeout
        if conn.sock is not None:
            conn.sock.settimeout(timeout)
        return conn, True

    def _release_connection(self, conn: http.client.HTTPConnection) -> None:
        with self._pool_lock:
            if len(self._idle_connections) < _MAX_IDLE_CONNECTIONS:
                self._idle_connections.append(conn)
                return
        conn.close()

    def close(self) -> None:
        """Close pooled idle connections, best effort."""
        with self._pool_lock:
            conns, self._idle_connections = self._idle_connections, []
        for conn in conns:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def _pooled_request(
        self,
        method: str,
        path: str,
        data: bytes | None,
        headers: dict[str, str],
        timeout: float,
    ) -> bytes:
        target = f"{self._path_prefix}{path}"
        for attempt in range(2):
            conn, reused = self._acquire_connection(timeout)
            try:
                conn.request(method, target, body=data, headers=headers)
                response = conn.getresponse()
                raw = response.read()
            except _STALE_CONNECTION_ERRORS as exc:
                conn.close()
                if reused and attempt == 0:
                    continue
                raise RuntimeError(f"Qdrant request {method} {path} failed: {exc}") from exc
            except (http.client.HTTPException, TimeoutError, OSError) as exc:
                conn.close()
                raise RuntimeError(f"Qdrant request {method} {path} failed: {exc}") from exc
            except BaseException:
                conn.close()
                raise
            if response.will_close:
                conn.close()
            else:
                self._release_connection(conn)
            status = response.status
            if status == 404:
                raise _QdrantNotFound(f"Qdrant request {method} {path} returned 404")
            if status >= 300:
                raise RuntimeError(f"Qdrant request {method} {path} failed")
            return raw
        raise AssertionError("unreachable")

    def _download_bytes(
        self,
        path: str,
        destination: Path,
        *,
        timeout_seconds: float,
    ) -> tuple[int, str]:
        """Stream a binary Qdrant response into an already-open temp path."""
        headers = {} if not self.api_key else {"Api-Key": self.api_key}
        request = Request(f"{self.endpoint}{path}", method="GET", headers=headers)
        digest = hashlib.sha256()
        size = 0
        try:
            with self._opener(request, timeout=timeout_seconds) as response:
                with destination.open("wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
                    output.flush()
                    os.fsync(output.fileno())
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Qdrant snapshot download GET {path} failed: {exc}") from exc
        return size, digest.hexdigest()

    def _ensure_collection(
        self,
        collection_name: str,
        *,
        vector_size: int,
        deadline_seconds: float,
    ) -> None:
        try:
            self._request(
                "GET",
                f"/collections/{quote(collection_name, safe='')}",
                timeout_seconds=deadline_seconds,
            )
            return
        except _QdrantNotFound:
            pass
        self._request(
            "PUT",
            f"/collections/{quote(collection_name, safe='')}",
            body={"vectors": {"size": vector_size, "distance": "Cosine"}},
            timeout_seconds=deadline_seconds,
        )
        # Qdrant Cloud strict mode rejects filters on unindexed payload keys.
        from .models import SEARCH_FILTER_KEYS

        for key in SEARCH_FILTER_KEYS:
            self._request(
                "PUT",
                f"/collections/{quote(collection_name, safe='')}/index?wait=true",
                body={"field_name": f"metadata.{key}", "field_schema": "keyword"},
                timeout_seconds=deadline_seconds,
            )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        batch_embedder: Any = getattr(self.vectorizer, "embed_documents", None)
        if callable(batch_embedder):
            vectors = []
            batch_size = 32
            for offset in range(0, len(texts), batch_size):
                embedded = batch_embedder(texts[offset : offset + batch_size])
                vectors.extend(list(vector) for vector in embedded)
        else:
            vectors = []
            for text in texts:
                embedded: Any = self.vectorizer(text)
                if embedded and isinstance(embedded[0], (list, tuple)):
                    embedded = embedded[0]
                vectors.append(list(embedded))
        if len(vectors) != len(texts):
            raise ValueError(
                f"vectorizer returned {len(vectors)} vectors for {len(texts)} texts"
            )
        return vectors

    def _point_for_record(self, record: Any, vector: list[float]) -> dict[str, Any]:
        return {
            "id": self.point_id(record.memory_id, record.revision),
            "vector": vector,
            "payload": {
                "memory_id": record.memory_id,
                "revision": record.revision,
                "content_hash": record.content_hash,
                "tombstone": record.tombstone,
                "canonical_sequence": record.canonical_sequence,
                "content": record.content,
                "metadata": dict(record.metadata),
                "extractor_version": record.extractor_version,
                "embedding_model_version": record.embedding_model_version,
                "preprocessing_version": record.preprocessing_version,
            },
        }

    def write_candidate(self, candidate: Any, *, deadline_seconds: float) -> None:
        records = list(candidate.records.values())
        vectors = self._embed_texts(
            [record.content for record in records] if records else [""]
        )
        vector_size = len(vectors[0])
        if vector_size <= 0:
            raise ValueError("vectorizer must return a non-empty vector")
        collection_name = self.collection_name(candidate.generation_id)
        candidate.collection_name = collection_name
        self._ensure_collection(
            collection_name,
            vector_size=vector_size,
            deadline_seconds=deadline_seconds,
        )
        points = []
        for record, vector in zip(records, vectors):
            if len(vector) != vector_size:
                raise ValueError("vectorizer returned inconsistent dimensions")
            points.append(self._point_for_record(record, vector))
        # Never send the whole corpus as one request. Content is included in
        # payloads for the derived hit path, so a single upsert can exceed
        # HTTP/server buffers and close the connection on a real corpus.
        batch_size = 128
        for offset in range(0, len(points), batch_size):
            self._request(
                "PUT",
                f"/collections/{quote(collection_name, safe='')}/points?wait=true",
                body={"points": points[offset : offset + batch_size]},
                timeout_seconds=deadline_seconds,
            )

    def _serving_collection_name(self, *, deadline_seconds: float) -> str:
        if self._bound_serving_collection is not None:
            return self._bound_serving_collection
        response = self._request("GET", "/aliases", timeout_seconds=deadline_seconds)
        aliases = (response.get("result") or {}).get("aliases") or []
        for entry in aliases:
            if entry.get("alias_name") == self.alias and entry.get("collection_name"):
                return str(entry["collection_name"])
        raise ProjectionValidationError(
            f"Qdrant serving alias {self.alias!r} is not configured"
        )

    def serving_collection_name(self, *, deadline_seconds: float = 5.0) -> str:
        """Return the bound cursor collection or resolve a Core alias."""
        return self._serving_collection_name(deadline_seconds=deadline_seconds)

    def apply_outbox_items(
        self,
        items: list[Any],
        store: Any,
        *,
        deadline_seconds: float,
    ) -> str:
        """Apply committed revisions to the current alias without rebuilding it.

        The immutable generation watermark remains authoritative for freshness;
        this path only keeps the serving alias useful between full reconciliations.
        """
        collection_name = self._serving_collection_name(deadline_seconds=deadline_seconds)
        encoded_collection = quote(collection_name, safe="")
        # One upsert per batch: each request is a cross-region round trip.
        # Point ids are per memory, so the last revision of a memory in the
        # batch (items arrive in canonical order) is the one that must land.
        points: dict[Any, dict[str, Any]] = {}
        for item in items:
            current = store.get_memory(item.memory_id, revision=item.revision)
            vector = self._embed_texts([current.content])[0]
            point = self._point_for_record(current, vector)
            points.pop(point["id"], None)
            points[point["id"]] = point
        if points:
            self._request(
                "PUT",
                f"/collections/{encoded_collection}/points?wait=true",
                body={"points": list(points.values())},
                timeout_seconds=deadline_seconds,
            )
        return collection_name

    def _scroll_manifest(
        self,
        collection_name: str,
        *,
        deadline_seconds: float,
    ) -> dict[str, dict[str, Any]]:
        manifest: dict[str, dict[str, Any]] = {}
        offset: str | int | None = None
        while True:
            body: dict[str, Any] = {
                "limit": 256,
                "with_payload": True,
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset
            response = self._request(
                "POST",
                f"/collections/{quote(collection_name, safe='')}/points/scroll",
                body=body,
                timeout_seconds=deadline_seconds,
            )
            result = response.get("result", {})
            for point in result.get("points", []):
                payload = point.get("payload") or {}
                memory_id = payload.get("memory_id")
                revision = payload.get("revision")
                if memory_id is None or revision is None:
                    raise ProjectionValidationError("Qdrant point lacks exact identity payload")
                key = f"{memory_id}\x1f{revision}"
                manifest[key] = {
                    "memory_id": memory_id,
                    "revision": revision,
                    "content_hash": payload.get("content_hash"),
                    "tombstone": bool(payload.get("tombstone", False)),
                    "canonical_sequence": payload.get("canonical_sequence"),
                    "metadata": payload.get("metadata") or {},
                    "extractor_version": payload.get("extractor_version"),
                    "embedding_model_version": payload.get("embedding_model_version"),
                    "preprocessing_version": payload.get("preprocessing_version"),
                }
            next_offset = result.get("next_page_offset")
            if next_offset in (None, ""):
                break
            offset = next_offset
        return manifest

    def validate(self, candidate: Any, *, deadline_seconds: float) -> None:
        collection_name = getattr(candidate, "collection_name", None)
        if not collection_name:
            collection_name = self.collection_name(candidate.generation_id)
        actual = self._scroll_manifest(
            collection_name,
            deadline_seconds=deadline_seconds,
        )
        if actual != candidate.manifest:
            raise ProjectionValidationError(
                "Qdrant candidate manifest differs from canonical IDs/revisions/hashes"
            )

    def promote(self, candidate: Any, *, deadline_seconds: float) -> None:
        collection_name = getattr(candidate, "collection_name", None)
        if not collection_name:
            collection_name = self.collection_name(candidate.generation_id)
        try:
            self._request(
                "GET",
                f"/collections/{quote(self.alias, safe='')}",
                timeout_seconds=deadline_seconds,
            )
        except _QdrantNotFound:
            self._request(
                "POST",
                "/collections/aliases",
                body={
                    "actions": [
                        {
                            "create_alias": {
                                "collection_name": collection_name,
                                "alias_name": self.alias,
                            }
                        }
                    ]
                },
                timeout_seconds=deadline_seconds,
            )
        else:
            # Qdrant applies multiple alias actions atomically. Keep delete and
            # create in the same request so a rejected candidate cannot leave
            # the existing serving alias absent.
            body = {
                "actions": [
                    {"delete_alias": {"alias_name": self.alias}},
                    {
                        "create_alias": {
                            "collection_name": collection_name,
                            "alias_name": self.alias,
                        }
                    },
                ]
            }
            self._request(
                "POST",
                "/collections/aliases",
                body=body,
                timeout_seconds=deadline_seconds,
            )
        actual_collection = self._serving_collection_name(deadline_seconds=deadline_seconds)
        if actual_collection != collection_name:
            raise ProjectionValidationError("Qdrant alias promotion readback differs from candidate")

    def search(
        self,
        content: str,
        *,
        limit: int = 10,
        collection_name: str | None = None,
        deadline_seconds: float | None = None,
        filters: Mapping[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        from .models import normalize_search_filters

        active_filters = normalize_search_filters(filters)
        target = collection_name or self._serving_collection_name(
            deadline_seconds=deadline_seconds or self.timeout_seconds
        )
        body: dict[str, Any] = {
            "vector": self._embed_texts([content])[0],
            "limit": max(0, limit),
            "with_payload": True,
            "with_vector": False,
        }
        if active_filters:
            body["filter"] = {
                "must": [
                    {"key": f"metadata.{key}", "match": {"value": value}}
                    for key, value in active_filters.items()
                ]
            }
        response = self._request(
            "POST",
            f"/collections/{quote(target, safe='')}/points/search",
            body=body,
            timeout_seconds=deadline_seconds or self.timeout_seconds,
        )
        return list((response.get("result") or []))

    def delete_collection(
        self,
        collection_name: str,
        *,
        deadline_seconds: float | None = None,
    ) -> None:
        self._request(
            "DELETE",
            f"/collections/{quote(collection_name, safe='')}",
            timeout_seconds=deadline_seconds or self.timeout_seconds,
        )

    def snapshot(
        self,
        candidate: Any,
        *,
        deadline_seconds: float,
    ) -> QdrantSnapshotMetadata:
        collection_name = getattr(candidate, "collection_name", None)
        if not collection_name:
            collection_name = self.collection_name(candidate.generation_id)
        response = self._request(
            "POST",
            f"/collections/{quote(collection_name, safe='')}/snapshots",
            timeout_seconds=deadline_seconds,
        )
        result = response.get("result") or {}
        snapshot_name = result.get("name") if isinstance(result, dict) else None
        if not snapshot_name:
            raise RuntimeError("Qdrant snapshot response did not contain a snapshot name")
        manifest_hash = hashlib.sha256(
            canonical_json(candidate.manifest).encode("utf-8")
        ).hexdigest()
        return QdrantSnapshotMetadata(
            generation_id=candidate.generation_id,
            source_sequence=candidate.source_sequence,
            collection_name=collection_name,
            manifest_hash=manifest_hash,
            snapshot_name=snapshot_name,
            snapshot_checksum=result.get("checksum") if isinstance(result, dict) else None,
            snapshot_size=result.get("size") if isinstance(result, dict) else None,
        )

    def download_snapshot(
        self,
        metadata: QdrantSnapshotMetadata,
        destination: str | os.PathLike[str],
        *,
        deadline_seconds: float | None = None,
    ) -> Path:
        """Download and atomically publish one verified Qdrant snapshot.

        Qdrant's checksum is SHA-256 for the snapshot artifact.  A temporary
        sibling file is fsynced and renamed only after the response is complete
        and the advertised checksum (when present) matches.  A failed or
        truncated download therefore cannot replace an existing artifact.
        """
        if not metadata.snapshot_name:
            raise ValueError("snapshot metadata has no snapshot_name")
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".part",
            dir=str(target.parent),
        )
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            size, digest = self._download_bytes(
                f"/collections/{quote(metadata.collection_name, safe='')}/snapshots/"
                f"{quote(metadata.snapshot_name, safe='')}",
                temporary,
                timeout_seconds=deadline_seconds or self.timeout_seconds,
            )
            expected_checksum = metadata.snapshot_checksum
            if expected_checksum and expected_checksum.lower() != digest:
                raise RuntimeError(
                    "Qdrant snapshot checksum mismatch; refusing publication"
                )
            if metadata.snapshot_size is not None and metadata.snapshot_size != size:
                raise RuntimeError(
                    "Qdrant snapshot size mismatch; refusing publication"
                )
            os.replace(temporary, target)
            return target
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def rebuild_from_postgres(
        self,
        store: Any,
        projection: Any,
        *,
        source_sequence: int | None = None,
        deadline_seconds: float | None = None,
    ) -> tuple[Any, QdrantSnapshotMetadata]:
        """Rebuild under the same non-blocking alias lock as incrementals."""
        projection_lock = getattr(store, "projection_lock", None)
        if callable(projection_lock):
            with cast(ContextManager[bool], projection_lock(self.alias)) as acquired:
                if not acquired:
                    raise ProjectionValidationError("Qdrant alias is busy")
                return self._rebuild_from_postgres_locked(
                    store,
                    projection,
                    source_sequence=source_sequence,
                    deadline_seconds=deadline_seconds,
                )
        return self._rebuild_from_postgres_locked(
            store,
            projection,
            source_sequence=source_sequence,
            deadline_seconds=deadline_seconds,
        )

    def _rebuild_from_postgres_locked(
        self,
        store: Any,
        projection: Any,
        *,
        source_sequence: int | None = None,
        deadline_seconds: float | None = None,
    ) -> tuple[Any, QdrantSnapshotMetadata]:
        """Rebuild solely from PostgreSQL current records and verify exactly."""
        deadline = self.timeout_seconds if deadline_seconds is None else deadline_seconds
        candidate = projection.build_candidate(store, source_sequence=source_sequence)
        candidate.embedding_model_version = self.expected_embedding_model_version
        self.write_candidate(candidate, deadline_seconds=deadline)
        self.validate(candidate, deadline_seconds=deadline)
        projection.validate_candidate(candidate, store)
        # Record the validated candidate before external promotion. If Qdrant
        # promotion fails, PostgreSQL retains a recoverable validated candidate
        # but never falsely claims that it is serving.
        save_generation = getattr(store, "save_generation", None)
        mark_validated = getattr(store, "mark_generation_validated", None)
        mark_promoting = getattr(store, "mark_generation_promoting", None)
        mark_serving = getattr(store, "mark_generation_serving", None)
        activate_generation = getattr(store, "activate_generation_and_projection_state", None)
        if callable(save_generation):
            save_generation(candidate)
        if callable(mark_validated):
            mark_validated(candidate)
        # Capture and bind the fast-recovery artifact before changing the
        # serving alias. A snapshot failure must not leave a new generation
        # serving without its recovery metadata.
        snapshot_metadata = self.snapshot(candidate, deadline_seconds=deadline)
        if callable(save_generation):
            save_generation(candidate, snapshot_metadata=snapshot_metadata)
        if callable(mark_promoting):
            mark_promoting(candidate)
        self.promote(candidate, deadline_seconds=deadline)
        if callable(activate_generation):
            activate_generation(candidate, alias=self.alias)
        elif callable(mark_serving):
            mark_serving(candidate)
        reconcile_outbox = getattr(store, "reconcile_outbox_through", None)
        if callable(reconcile_outbox):
            reconcile_outbox(candidate.source_sequence)
        projection.mark_validated_candidate(candidate)
        return candidate, snapshot_metadata


class OptionalQdrantBackend:
    """Factory-compatible optional wrapper that makes disabled state explicit."""

    def __init__(self, endpoint: str | None = None, **kwargs: Any) -> None:
        self._backend = (
            None if endpoint is None else QdrantProjectionBackend(endpoint, **kwargs)
        )

    @property
    def enabled(self) -> bool:
        return self._backend is not None

    @property
    def name(self) -> str:
        return "qdrant-rest" if self._backend is not None else "qdrant-disabled"

    def __getattr__(self, name: str) -> Any:
        if self._backend is None:
            raise QdrantNotConfigured(
                "Qdrant is optional and disabled until a local REST URL is configured"
            )
        return getattr(self._backend, name)


def deterministic_vector(content: str, *, dimension: int = 8) -> list[float]:
    """Small deterministic local vectorizer for integration plumbing only."""
    digest = hashlib.sha256(content.encode("utf-8")).digest()
    values = [((digest[index] / 255.0) * 2.0) - 1.0 for index in range(dimension)]
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]
