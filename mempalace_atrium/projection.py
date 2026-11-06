from __future__ import annotations

import hashlib
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping

from .errors import ProjectionValidationError
from .hashing import canonical_json
from .models import MemoryRecord, SearchHit, metadata_matches, normalize_search_filters


@dataclass
class CandidateGeneration:
    generation_id: str
    source_sequence: int
    records: dict[tuple[str, int], MemoryRecord]
    manifest: dict[str, dict[str, Any]]
    embedding_model_version: str | None = None
    preprocessing_version: str | None = None
    collection_name: str | None = None
    validation_status: str = "candidate"
    created_at: float = field(default_factory=time.time)
    validated_at: float | None = None
    promoted_at: float | None = None


class ProjectionManager:
    """Build and serve immutable last-good candidate generations.

    The implementation is a deterministic lexical projection for the spike.
    A real vector backend can consume the same exact manifest contract without
    becoming canonical.
    """

    def __init__(self, *, clock: Any | None = None) -> None:
        self._clock = clock or time.time
        self._generations: dict[str, CandidateGeneration] = {}
        self._serving_generation_id: str | None = None

    @staticmethod
    def manifest_for_records(
        records: dict[tuple[str, int], MemoryRecord],
    ) -> dict[str, dict[str, Any]]:
        return {
            f"{memory_id}\x1f{revision}": {
                "memory_id": memory_id,
                "revision": revision,
                "content_hash": record.content_hash,
                "tombstone": record.tombstone,
                "canonical_sequence": record.canonical_sequence,
                "metadata": dict(record.metadata),
                "extractor_version": record.extractor_version,
                "embedding_model_version": record.embedding_model_version,
                "preprocessing_version": record.preprocessing_version,
            }
            for (memory_id, revision), record in sorted(records.items())
        }

    def build_candidate(
        self,
        store: Any,
        *,
        source_sequence: int | None = None,
    ) -> CandidateGeneration:
        watermark = store.head_seq() if source_sequence is None else source_sequence
        records = {
            (record.memory_id, record.revision): record
            for record in store.current_records(watermark)
        }
        candidate = CandidateGeneration(
            generation_id=str(uuid.uuid4()),
            source_sequence=watermark,
            records=records,
            manifest=self.manifest_for_records(records),
        )
        self._generations[candidate.generation_id] = candidate
        return candidate

    def validate_candidate(self, candidate: CandidateGeneration, store: Any) -> None:
        expected_records = {
            (record.memory_id, record.revision): record
            for record in store.current_records(candidate.source_sequence)
        }
        expected_manifest = self.manifest_for_records(expected_records)
        actual_manifest = self.manifest_for_records(candidate.records)
        if candidate.manifest != actual_manifest:
            raise ProjectionValidationError(
                "candidate manifest does not match its actual records"
            )
        if actual_manifest != expected_manifest:
            raise ProjectionValidationError(
                "candidate IDs, revisions, tombstones, or content hashes do not match canonical state"
            )
        for key, expected in expected_records.items():
            actual = candidate.records[key]
            if actual.content_hash != expected.content_hash or actual.content != expected.content:
                raise ProjectionValidationError(
                    f"candidate content mismatch for {key!r}"
                )
        candidate.validation_status = "validated"
        candidate.validated_at = self._clock()

    def promote_candidate(self, candidate: CandidateGeneration, store: Any) -> None:
        self.validate_candidate(candidate, store)
        self.mark_validated_candidate(candidate)

    def mark_validated_candidate(self, candidate: CandidateGeneration) -> None:
        if candidate.validation_status != "validated":
            raise ProjectionValidationError("candidate must be validated before promotion")
        previous = self.serving_generation()
        if previous is not None and previous.generation_id != candidate.generation_id:
            previous.validation_status = "superseded"
        candidate.validation_status = "serving"
        candidate.promoted_at = self._clock()
        self._serving_generation_id = candidate.generation_id

    def serving_generation(self) -> CandidateGeneration | None:
        if self._serving_generation_id is None:
            return None
        return self._generations[self._serving_generation_id]

    def restore_serving_generation(
        self,
        store: Any,
        metadata: dict[str, Any] | None,
    ) -> CandidateGeneration | None:
        """Restore a persisted serving generation after an API restart.

        Only the persisted manifest hash is consulted, and it is untrusted:
        the manifest re-derived from the PostgreSQL records at its watermark
        must hash to it before the generation is exposed as serving.
        """
        if metadata is None:
            return None
        required = ("generation_id", "source_sequence", "manifest_hash")
        if any(metadata.get(key) is None for key in required):
            raise ProjectionValidationError("persisted serving generation metadata is incomplete")
        source_sequence = int(metadata["source_sequence"])
        records = {
            (record.memory_id, record.revision): record
            for record in store.current_records(source_sequence)
        }
        manifest = self.manifest_for_records(records)
        actual_manifest_hash = hashlib.sha256(
            canonical_json(manifest).encode("utf-8")
        ).hexdigest()
        if metadata["manifest_hash"] != actual_manifest_hash:
            return None
        candidate = CandidateGeneration(
            generation_id=str(metadata["generation_id"]),
            source_sequence=source_sequence,
            records=records,
            manifest=manifest,
            collection_name=metadata.get("collection_name"),
            validation_status="candidate",
        )
        self._generations[candidate.generation_id] = candidate
        try:
            self.validate_candidate(candidate, store)
        except ProjectionValidationError:
            candidate.validation_status = "invalid"
            self._generations.pop(candidate.generation_id, None)
            return None
        self.mark_validated_candidate(candidate)
        return candidate

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        scan_budget: int = 100,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchHit]:
        active_filters = normalize_search_filters(filters)
        generation = self.serving_generation()
        if generation is None or limit <= 0 or scan_budget <= 0:
            return []
        terms = [term for term in re.split(r"\s+", query.casefold()) if term]
        records = sorted(
            (
                record
                for record in generation.records.values()
                if metadata_matches(record.metadata, active_filters)
            ),
            key=lambda record: (record.canonical_sequence, record.memory_id),
            reverse=True,
        )[:scan_budget]
        hits = []
        for record in records:
            if record.tombstone:
                continue
            folded = record.content.casefold()
            if terms and not all(term in folded for term in terms):
                continue
            score = float(sum(folded.count(term) for term in terms)) if terms else 0.0
            hits.append(
                SearchHit(
                    memory_id=record.memory_id,
                    revision=record.revision,
                    content=record.content,
                    metadata=record.metadata,
                    score=score,
                    canonical_sequence=record.canonical_sequence,
                    source="projection",
                )
            )
        return sorted(
            hits,
            key=lambda hit: (hit.score, hit.canonical_sequence, hit.memory_id),
            reverse=True,
        )[:limit]
