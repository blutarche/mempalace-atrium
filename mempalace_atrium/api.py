from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
import time
from dataclasses import asdict, is_dataclass
from decimal import Decimal
from typing import Any, Mapping

from .hashing import content_hash
from .models import normalize_search_filters, SearchHit, SearchResult, SubmitRequest


MAX_BATCH_ITEMS = 64



_CANONICAL_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="atrium-canonical")

class MemoryAPI:
    """Transport-neutral API facade for MCP/HTTP adapters."""

    def __init__(
        self,
        store: Any,
        projection: Any,
        *,
        canonical_scan_budget: int = 100,
        clock: Any | None = None,
        semantic_backend: Any | None = None,
        qdrant_backend: Any | None = None,
        default_embedding_model_version: str | None = None,
        default_preprocessing_version: str | None = None,
        service_identity: Mapping[str, str] | None = None,
    ) -> None:
        if semantic_backend is not None and qdrant_backend is not None:
            raise ValueError("pass only one semantic backend")
        self.store = store
        self.projection = projection
        self.canonical_scan_budget = canonical_scan_budget
        self._clock = clock or time.time
        self._worker_available = True
        self.semantic_backend = (
            semantic_backend if semantic_backend is not None else qdrant_backend
        )
        self.default_embedding_model_version = default_embedding_model_version
        self.default_preprocessing_version = default_preprocessing_version
        self._authenticated_principal: ContextVar[str | None] = ContextVar(
            "mempalace_atrium_authenticated_principal", default=None
        )
        identity = dict(service_identity or {})
        tenant = identity.get("tenant", "mempalace-atrium")
        environment = identity.get("environment", "unspecified")
        if not isinstance(tenant, str) or not tenant:
            raise ValueError("service identity requires a tenant")
        if not isinstance(environment, str) or not environment:
            raise ValueError("service identity requires an environment")
        self._service_identity = {"tenant": tenant, "environment": environment}
        # The compatibility adapter is deliberately transport-neutral and
        # uses only this API's canonical store plus a PostgreSQL metadata
        # repository. Importing it never opens Chroma or SQLite storage.
        from .compatibility import MCPCompatibilityAdapter

        self.compatibility = MCPCompatibilityAdapter(self)

    def set_worker_available(self, available: bool) -> None:
        self._worker_available = available

    def _serving_projection_freshness(
        self,
    ) -> tuple[Any | None, dict[str, Any] | None, int, str | None]:
        """Resolve durable Qdrant freshness without mutating checkpoint state."""
        generation = self.projection.serving_generation()
        state: dict[str, Any] | None = None
        if (
            self.semantic_backend is not None
            and getattr(self.semantic_backend, "requires_durable_projection_state", False)
        ):
            alias = getattr(self.semantic_backend, "alias", None)
            state_reader = getattr(self.store, "serving_projection_state", None)
            if alias and callable(state_reader):
                raw_state = state_reader(alias)
                if isinstance(raw_state, Mapping):
                    state = dict(raw_state)
        if state is not None:
            return (
                generation,
                state,
                int(state["applied_through_sequence"]),
                str(state["checkpoint_generation_id"]),
            )
        if generation is None:
            return None, None, 0, None
        return generation, None, generation.source_sequence, generation.generation_id

    def memory_submit(
        self,
        *,
        operation_id: str,
        content: str,
        memory_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        tombstone: bool = False,
        principal: str = "local",
        producer: str = "unknown",
        expected_revision: int | None = None,
        source_event_id: str | None = None,
        extractor_version: str = "phase1",
        embedding_model_version: str | None = None,
        preprocessing_version: str | None = None,
        simulate_commit_failure: bool = False,
        simulate_ambiguous_response: bool = False,
    ):
        authenticated_principal = self._authenticated_principal.get()
        if authenticated_principal is not None:
            principal = authenticated_principal
            producer = f"mcp:{authenticated_principal}"
        request = SubmitRequest(
            operation_id=operation_id,
            content=content,
            memory_id=memory_id,
            metadata={} if metadata is None else dict(metadata),
            tombstone=tombstone,
            principal=principal,
            producer=producer,
            expected_revision=expected_revision,
            source_event_id=source_event_id,
            extractor_version=extractor_version,
            embedding_model_version=(
                embedding_model_version
                if embedding_model_version is not None
                else self.default_embedding_model_version
            ),
            preprocessing_version=(
                preprocessing_version
                if preprocessing_version is not None
                else self.default_preprocessing_version
            ),
        )
        # The store returns only after operations, revision, current state, and
        # outbox are committed together. A transport timeout is retried with
        # the same request and resolved by operation_id.
        return self.store.submit(
            request,
            simulate_commit_failure=simulate_commit_failure,
            simulate_ambiguous_response=simulate_ambiguous_response,
        )

    def memory_submit_batch(self, items: list[Mapping[str, Any]]) -> dict[str, Any]:
        """Submit a bounded batch while preserving per-item replay semantics.

        Each item is admitted through the same canonical submit path as a
        single mutation. The batch is deliberately not presented as one
        transaction: a queue-full or validation error may follow earlier
        committed items, and callers must use the returned item results to
        advance their own checkpoint.
        """
        if not isinstance(items, list):
            raise TypeError("items must be a list")
        if len(items) > MAX_BATCH_ITEMS:
            raise ValueError(f"batch size cannot exceed {MAX_BATCH_ITEMS} items")
        output: dict[str, Any] = {
            "accepted": 0,
            "replayed": 0,
            "results": [],
            "errors": [],
        }
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                output["errors"].append({"index": index, "code": "INVALID_ITEM"})
                continue
            operation_id = item.get("operation_id")
            content = item.get("content")
            if not isinstance(operation_id, str) or not operation_id:
                output["errors"].append({"index": index, "code": "INVALID_OPERATION_ID"})
                continue
            if not isinstance(content, str):
                output["errors"].append({"index": index, "code": "INVALID_CONTENT"})
                continue
            try:
                result = self.memory_submit(
                    operation_id=operation_id,
                    content=content,
                    memory_id=item.get("memory_id"),
                    metadata=item.get("metadata") or {},
                    tombstone=bool(item.get("tombstone", False)),
                    principal=str(item.get("principal", "miner")),
                    producer=str(item.get("producer", "atrium-miner")),
                    expected_revision=item.get("expected_revision"),
                    source_event_id=item.get("source_event_id"),
                    extractor_version=str(item.get("extractor_version", "phase1")),
                    embedding_model_version=item.get("embedding_model_version"),
                    preprocessing_version=item.get("preprocessing_version"),
                )
            except Exception as exc:
                error_codes = {
                    "QueueFull": "QUEUE_FULL",
                    "OperationConflict": "OPERATION_CONFLICT",
                    "ExpectedRevisionConflict": "REVISION_CONFLICT",
                    "ValueError": "INVALID_ARGUMENT",
                    "TypeError": "INVALID_ARGUMENT",
                }
                output["errors"].append(
                    {"index": index, "operation_id": operation_id, "code": error_codes.get(type(exc).__name__, "SUBMIT_FAILED")}
                )
                continue
            replayed = bool(result.replayed)
            output["replayed" if replayed else "accepted"] += 1
            output["results"].append(
                {
                    "index": index,
                    "operation_id": result.operation_id,
                    "memory_id": result.memory_id,
                    "revision": result.revision,
                    "canonical_sequence": result.canonical_sequence,
                    "replayed": replayed,
                }
            )
        return output

    def memory_operation(self, operation_id: str):
        return self.store.get_operation(operation_id)

    def memory_get(self, memory_id: str, revision: int | None = None):
        return self.store.get_memory(memory_id, revision)

    def memory_search(
        self,
        query: str,
        *,
        limit: int = 10,
        minimum_sequence: int | None = None,
        wait_seconds: float = 0.0,
        canonical_scan_budget: int | None = None,
        filters: Mapping[str, str] | None = None,
    ) -> SearchResult:
        active_filters = normalize_search_filters(filters)
        if wait_seconds < 0:
            raise ValueError("wait_seconds cannot be negative")
        # This spike has no background scheduler to await. A caller receives a
        # bounded, explicit stale result rather than an unlabeled wait. The
        # argument remains part of the API contract for a future bounded poll.
        if wait_seconds:
            time.sleep(min(wait_seconds, 0.001))
        budget = (
            self.canonical_scan_budget
            if canonical_scan_budget is None
            else canonical_scan_budget
        )
        bounded_limit = max(limit, 0)
        # Canonical lexical search and freshness do not depend on Qdrant, so
        # they overlap the embedding + cross-region Qdrant round trip.
        canonical_future = _CANONICAL_POOL.submit(
            copy_context().run,
            lambda: (
                self.store.search_canonical(
                    query,
                    limit=bounded_limit,
                    scan_budget=max(budget, 0),
                    filters=active_filters,
                ),
                self._serving_projection_freshness(),
            )
        )
        semantic_available = False
        semantic_failed = False
        if self.semantic_backend is not None:
            try:
                projected = self._current_semantic_hits(
                    _semantic_hits(
                        self.semantic_backend.search(
                            query,
                            limit=bounded_limit,
                            **({"filters": active_filters} if active_filters else {}),
                        )
                    )
                )
                semantic_available = True
            except Exception:
                # Qdrant is derived and optional. Do not expose exception text
                # (which may contain endpoint details); use a stable status and
                # continue with canonical lexical retrieval.
                projected = self.projection.search(
                    query,
                    limit=bounded_limit,
                    scan_budget=max(budget, 0),
                    filters=active_filters,
                )
                semantic_failed = True
        else:
            projected = self.projection.search(
                query,
                limit=bounded_limit,
                scan_budget=max(budget, 0),
                filters=active_filters,
            )
        canonical, (generation, projection_state, indexed_through, generation_id) = (
            canonical_future.result()
        )

        merged: dict[tuple[str, int], SearchHit] = {}
        for hit in projected + canonical:
            key = (hit.memory_id, hit.revision)
            previous = merged.get(key)
            if previous is None or (
                hit.source == "qdrant" and previous.source != "qdrant"
            ) or (
                hit.source == previous.source and hit.score > previous.score
            ):
                merged[key] = hit
        hits = sorted(
            merged.values(),
            key=lambda hit: (
                hit.source == "canonical" and hit.canonical_sequence > indexed_through,
                hit.source == "qdrant",
                hit.score,
                hit.canonical_sequence,
                hit.memory_id,
            ),
            reverse=True,
        )[: max(limit, 0)]

        canonical_head = self.store.head_seq()
        not_caught_up = (
            minimum_sequence is not None and indexed_through < minimum_sequence
        )
        degraded = (
            not self._worker_available
            or (generation is None and projection_state is None)
            or indexed_through < canonical_head
            or not_caught_up
            or semantic_failed
        )
        freshness = None
        if generation is not None and generation.generation_id == generation_id:
            freshness = max(0.0, self._clock() - (generation.promoted_at or generation.created_at))
        if generation is None and projection_state is None:
            freshness_status = "unavailable"
        elif not_caught_up:
            freshness_status = "not_caught_up"
        elif indexed_through < canonical_head:
            freshness_status = "stale"
        elif not self._worker_available or semantic_failed:
            freshness_status = "degraded"
        else:
            freshness_status = "current"
        error_code = None
        if not_caught_up:
            error_code = "INDEX_NOT_CAUGHT_UP"
        elif semantic_failed:
            error_code = "QDRANT_UNAVAILABLE"
        return SearchResult(
            hits=hits,
            canonical_head_seq=canonical_head,
            indexed_through_seq=indexed_through,
            serving_generation_id=generation_id,
            freshness_age_seconds=freshness,
            degraded=degraded,
            fallback_used=bool(canonical),
            index_not_caught_up=not_caught_up,
            error_code=error_code,
            semantic_backend=(
                None
                if self.semantic_backend is None
                else getattr(self.semantic_backend, "name", type(self.semantic_backend).__name__)
            ),
            semantic_available=semantic_available,
            freshness_status=freshness_status,
        )

    def _current_semantic_hits(self, hits: list[SearchHit]) -> list[SearchHit]:
        """Keep only semantic results that exactly match canonical current state.

        Qdrant is derived and may be behind PostgreSQL. A matching Qdrant point
        ID is insufficient because a later canonical revision can supersede or
        tombstone the same memory while the worker is catching up.
        """
        current_hits: list[SearchHit] = []
        records = self.store.get_memories([hit.memory_id for hit in hits])
        for hit in hits:
            record = records.get(hit.memory_id)
            if record is None:
                continue
            if (
                record.tombstone
                or record.revision != hit.revision
                or record.canonical_sequence != hit.canonical_sequence
                or record.content_hash != content_hash(hit.content)
                or dict(record.metadata) != dict(hit.metadata)
            ):
                continue
            current_hits.append(hit)
        return current_hits

    def memory_health(self) -> dict[str, Any]:
        queue = self.store.queue_depth()
        quarantine = self.store.quarantine_depth()
        generation, projection_state, indexed_through, generation_id = (
            self._serving_projection_freshness()
        )
        return {
            "liveness": "ok",
            "canonical_store": "ok",
            "worker_available": self._worker_available,
            "canonical_head_seq": self.store.head_seq(),
            "indexed_through_seq": indexed_through,
            "serving_generation_id": generation_id,
            "queue": asdict(queue),
            "quarantine": asdict(quarantine),
            "retrieval_degraded": (
                (generation is None and projection_state is None)
                or not self._worker_available
            ),
            "semantic_backend": None
            if self.semantic_backend is None
            else getattr(self.semantic_backend, "name", type(self.semantic_backend).__name__),
            "semantic_configured": self.semantic_backend is not None,
        }

    def memory_service_identity(self) -> dict[str, Any]:
        """Return configured identity and values observed by live dependencies."""
        connection_identity = getattr(self.store, "connection_identity", None)
        if not callable(connection_identity):
            raise RuntimeError("canonical store cannot report session identity")
        postgres = connection_identity()
        if not isinstance(postgres, Mapping):
            raise RuntimeError("canonical store returned invalid session identity")
        qdrant: dict[str, Any] | None = None
        if self.semantic_backend is not None:
            collection_reader = getattr(self.semantic_backend, "serving_collection_name", None)
            if not callable(collection_reader):
                raise RuntimeError("semantic backend cannot resolve its serving alias")
            qdrant = {
                "alias": str(getattr(self.semantic_backend, "alias", "")),
                "collection_prefix": str(
                    getattr(self.semantic_backend, "collection_prefix", "")
                ),
                "collection_name": collection_reader(deadline_seconds=5.0),
            }
            _, projection_state, _, _ = self._serving_projection_freshness()
            if projection_state is not None:
                qdrant.update(
                    {
                        "checkpoint_generation_id": str(
                            projection_state["checkpoint_generation_id"]
                        ),
                        "checkpoint_source_sequence": int(
                            projection_state["checkpoint_source_sequence"]
                        ),
                        "applied_through_sequence": int(
                            projection_state["applied_through_sequence"]
                        ),
                    }
                )
        return {
            **self._service_identity,
            "postgres": {
                "database": str(postgres["database"]),
                "user": str(postgres["user"]),
            },
            "qdrant": qdrant,
        }

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        authenticated_principal: str | None = None,
    ) -> dict[str, Any]:
        """MCP-shaped adapter without importing an MCP runtime dependency."""
        methods = {
            "memory_submit": self.memory_submit,
            "memory_submit_batch": self.memory_submit_batch,
            "memory_operation": self.memory_operation,
            "memory_get": self.memory_get,
            "memory_search": self.memory_search,
            "memory_health": self.memory_health,
            "memory_service_identity": self.memory_service_identity,
        }
        context_token = self._authenticated_principal.set(authenticated_principal)
        try:
            try:
                method = methods[name]
            except KeyError:
                return self.compatibility.call_tool(name, arguments)
            result = method(**dict(arguments))
            return _jsonable(result)
        finally:
            self._authenticated_principal.reset(context_token)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if is_dataclass(value):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _semantic_hits(values: Any) -> list[SearchHit]:
    """Convert Qdrant REST point results without trusting point IDs."""
    hits = []
    for value in values or []:
        payload = value.get("payload") or {}
        memory_id = payload.get("memory_id")
        revision = payload.get("revision")
        if memory_id is None or revision is None or payload.get("tombstone", False):
            continue
        metadata = payload.get("metadata") or {}
        hits.append(
            SearchHit(
                memory_id=str(memory_id),
                revision=int(revision),
                content=str(payload.get("content", "")),
                metadata=metadata,
                score=float(value.get("score", 0.0)),
                canonical_sequence=int(payload.get("canonical_sequence", 0)),
                source="qdrant",
            )
        )
    return hits
