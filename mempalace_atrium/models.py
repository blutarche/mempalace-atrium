from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


SEARCH_FILTER_KEYS = ("wing", "room", "source_file")


def normalize_search_filters(filters: Mapping[str, str] | None) -> dict[str, str]:
    """Validate equality filters; keys come from a fixed allowlist."""
    if not filters:
        return {}
    unknown = set(filters) - set(SEARCH_FILTER_KEYS)
    if unknown:
        raise ValueError(f"unsupported search filter: {sorted(unknown)[0]}")
    return {key: filters[key] for key in SEARCH_FILTER_KEYS if filters.get(key)}


def metadata_matches(metadata: Mapping[str, Any], filters: Mapping[str, str]) -> bool:
    return all(metadata.get(key) == value for key, value in filters.items())


@dataclass(frozen=True)
class SubmitRequest:
    operation_id: str
    content: str
    memory_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    tombstone: bool = False
    principal: str = "local"
    producer: str = "unknown"
    expected_revision: int | None = None
    source_event_id: str | None = None
    extractor_version: str = "phase1"
    embedding_model_version: str | None = None
    preprocessing_version: str | None = None

    @property
    def operation_type(self) -> str:
        return "tombstone" if self.tombstone else "upsert"

    def payload(self) -> dict[str, Any]:
        """Return only caller-controlled fields used for idempotency hashing."""
        return {
            "content": self.content,
            "memory_id": self.memory_id,
            "metadata": dict(self.metadata),
            "tombstone": self.tombstone,
            "principal": self.principal,
            "producer": self.producer,
            "expected_revision": self.expected_revision,
            "source_event_id": self.source_event_id,
            "extractor_version": self.extractor_version,
            "embedding_model_version": self.embedding_model_version,
            "preprocessing_version": self.preprocessing_version,
        }


@dataclass(frozen=True)
class SubmitResult:
    operation_id: str
    canonical_sequence: int
    state: str
    memory_id: str
    revision: int
    replayed: bool = False


@dataclass(frozen=True)
class OperationStatus:
    operation_id: str
    state: str
    canonical_sequence: int
    memory_id: str
    revision: int
    payload_hash: str
    attempt_count: int
    created_at: float
    updated_at: float
    error: str | None = None

    def result(self, replayed: bool = False) -> SubmitResult:
        return SubmitResult(
            operation_id=self.operation_id,
            canonical_sequence=self.canonical_sequence,
            state=self.state,
            memory_id=self.memory_id,
            revision=self.revision,
            replayed=replayed,
        )


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    revision: int
    parent_revision: int | None
    content: str
    metadata: Mapping[str, Any]
    content_hash: str
    tombstone: bool
    operation_id: str
    canonical_sequence: int
    created_at: float
    extractor_version: str
    embedding_model_version: str | None
    preprocessing_version: str | None


@dataclass(frozen=True)
class SearchHit:
    memory_id: str
    revision: int
    content: str
    metadata: Mapping[str, Any]
    score: float
    canonical_sequence: int
    source: str


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    canonical_head_seq: int
    indexed_through_seq: int
    serving_generation_id: str | None
    freshness_age_seconds: float | None
    degraded: bool
    fallback_used: bool
    index_not_caught_up: bool = False
    error_code: str | None = None
    semantic_backend: str | None = None
    semantic_available: bool = False
    freshness_status: str = "unknown"


@dataclass(frozen=True)
class QueueLimits:
    max_records: int = 10_000
    max_bytes: int = 64 * 1024 * 1024
    max_age_seconds: float = 300.0


@dataclass(frozen=True)
class QuarantinePolicy:
    max_attempts: int = 3
    max_age_seconds: float = 3600.0
    max_records: int = 10_000
    max_bytes: int = 64 * 1024 * 1024


@dataclass(frozen=True)
class QueueStatus:
    records: int
    bytes: int
    oldest_age_seconds: float | None


@dataclass(frozen=True)
class OutboxItem:
    operation_id: str
    memory_id: str
    revision: int
    canonical_sequence: int
    payload_hash: str
    payload_bytes: int
    attempt_count: int
    fencing_epoch: int
    lease_owner: str
    lease_until: float
    created_at: float


@dataclass(frozen=True)
class WorkerRun:
    claimed: int
    indexed: int
    failed: int
    quarantined: int
