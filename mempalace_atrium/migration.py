from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .hashing import canonical_json, content_hash, payload_hash
from .models import QueueLimits, SubmitRequest

FORMAT = "mempalace-atrium-chroma-export"
SCHEMA_VERSION = 1
DISPOSITION_POLICY_VERSION = 2
LIVE_CHROMA = Path.home() / ".mempalace" / "palace" / "chroma.sqlite3"


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExportRecord:
    source_row_id: str
    memory_id: str | None
    content: str | None
    metadata: dict[str, Any]
    source_sequence: int | None
    created_at: float | None
    content_hash: str | None
    source_content_hash: str | None
    tombstone: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_row_id": self.source_row_id,
            "memory_id": self.memory_id,
            "content": self.content,
            "metadata": self.metadata,
            "source_sequence": self.source_sequence,
            "created_at": self.created_at,
            "content_hash": self.content_hash,
            "source_content_hash": self.source_content_hash,
            "tombstone": self.tombstone,
        }


@dataclass(frozen=True)
class ExportArtifact:
    directory: Path
    manifest: dict[str, Any]


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _metadata_value(row: sqlite3.Row) -> Any:
    if row["string_value"] is not None:
        return row["string_value"]
    if row["int_value"] is not None:
        return row["int_value"]
    if row["float_value"] is not None:
        return row["float_value"]
    if row["bool_value"] is not None:
        return bool(row["bool_value"])
    return None


def _created_at(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
    raise MigrationError("unsupported Chroma created_at value")


def _chunk_discrepancies(records: list[ExportRecord]) -> list[dict[str, Any]]:
    groups: dict[str, list[ExportRecord]] = {}
    for record in records:
        source_file = record.metadata.get("source_file")
        if not source_file:
            continue
        groups.setdefault(str(source_file), []).append(record)
    discrepancies: list[dict[str, Any]] = []
    for source_file, group in sorted(groups.items()):
        indices: list[int] = []
        totals: set[int] = set()
        for record in group:
            index = record.metadata.get("chunk_index")
            total = record.metadata.get("chunk_total")
            if index is None or total is None:
                discrepancies.append({"code": "missing_chunk_metadata", "source_file": source_file})
                continue
            try:
                indices.append(int(index))
                totals.add(int(total))
            except (TypeError, ValueError):
                discrepancies.append({"code": "invalid_chunk_metadata", "source_file": source_file})
        if len(indices) != len(set(indices)):
            discrepancies.append({"code": "duplicate_chunk_index", "source_file": source_file})
        if len(totals) > 1:
            discrepancies.append({"code": "inconsistent_chunk_total", "source_file": source_file})
        if len(totals) == 1 and indices:
            expected = set(range(next(iter(totals))))
            if set(indices) != expected:
                discrepancies.append({
                    "code": "incomplete_chunk_coverage",
                    "source_file": source_file,
                    "expected": sorted(expected),
                    "actual": sorted(set(indices)),
                })
    return discrepancies


def _read_records(source_db: Path, collection_name: str | None) -> tuple[list[ExportRecord], list[dict[str, Any]]]:
    if not source_db.is_file():
        raise MigrationError(f"source SQLite database does not exist: {source_db}")
    uri = f"file:{source_db.resolve()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only=1")
        rows = connection.execute(
            """
            SELECT e.id AS row_id, e.embedding_id, e.seq_id, e.created_at,
                   m.key, m.string_value, m.int_value, m.float_value, m.bool_value
            FROM embeddings AS e
            LEFT JOIN embedding_metadata AS m ON m.id = e.id
            LEFT JOIN segments AS s ON s.id = e.segment_id
            LEFT JOIN collections AS c ON c.id = s.collection
            WHERE (? IS NULL OR c.name = ?)
            ORDER BY e.id, m.key
            """,
            (collection_name, collection_name),
        )
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            key = str(row["row_id"])
            item = grouped.setdefault(
                key,
                {
                    "embedding_id": row["embedding_id"],
                    "seq_id": row["seq_id"],
                    "created_at": row["created_at"],
                    "metadata": {},
                },
            )
            if row["key"] is not None:
                item["metadata"][str(row["key"])] = _metadata_value(row)
        records: list[ExportRecord] = []
        discrepancies: list[dict[str, Any]] = []
        for row_id, item in grouped.items():
            metadata = dict(item["metadata"])
            document = metadata.get("chroma:document")
            memory_id = item["embedding_id"]
            if memory_id is None:
                discrepancies.append({"code": "missing_memory_id", "source_row_id": row_id})
            if document is None:
                discrepancies.append({"code": "missing_document", "source_row_id": row_id})
            if document is not None and not isinstance(document, str):
                discrepancies.append({"code": "non_string_document", "source_row_id": row_id})
                document = str(document)
            declared_hash = metadata.get("content_hash")
            actual_hash = None if document is None else content_hash(document)
            if declared_hash is not None and actual_hash is not None:
                declared_hashes = {part.strip() for part in str(declared_hash).split(",") if part.strip()}
                if actual_hash not in declared_hashes:
                    discrepancies.append({"code": "source_content_hash_not_chunk_hash", "source_row_id": row_id})
            records.append(
                ExportRecord(
                    source_row_id=row_id,
                    memory_id=None if memory_id is None else str(memory_id),
                    content=document,
                    metadata=metadata,
                    source_sequence=None if item["seq_id"] is None else int(item["seq_id"]),
                    created_at=_created_at(item["created_at"]),
                    content_hash=actual_hash,
                    source_content_hash=None if declared_hash is None else str(declared_hash),
                    tombstone=bool(metadata.get("tombstone", False)),
                )
            )
        discrepancies.extend(_chunk_discrepancies(records))
        return records, discrepancies
    finally:
        connection.close()


def export_chroma(
    source_db: str | Path,
    output_dir: str | Path,
    *,
    collection_name: str | None = None,
    allow_live_read_only: bool = False,
) -> ExportArtifact:
    source = Path(source_db).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if source == LIVE_CHROMA.resolve() and not allow_live_read_only:
        raise MigrationError("live Chroma export requires explicit allow_live_read_only=True")
    if destination.exists():
        raise MigrationError(f"refusing to overwrite export directory: {destination}")
    source_sha256, source_size = _sha256_file(source)
    records, discrepancies = _read_records(source, collection_name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        records_path = staging / "records.jsonl"
        lines = [canonical_json(record.as_dict()) + "\n" for record in records]
        _atomic_write(records_path, "".join(lines).encode("utf-8"))
        records_sha256, records_size = _sha256_file(records_path)
        manifest = {
            "format": FORMAT,
            "schema_version": SCHEMA_VERSION,
            "source_sha256": source_sha256,
            "source_size": source_size,
            "collection_name": collection_name,
            "record_count": len(records),
            "records_filename": records_path.name,
            "records_sha256": records_sha256,
            "records_size": records_size,
            "discrepancies": discrepancies,
        }
        _atomic_write(staging / "manifest.json", (canonical_json(manifest) + "\n").encode("utf-8"))
        os.replace(staging, destination)
    except Exception:
        for path in sorted(staging.glob("*")):
            path.unlink(missing_ok=True)
        staging.rmdir()
        raise
    return ExportArtifact(destination, manifest)


def load_export(directory: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = Path(directory).expanduser().resolve()
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        records_name = manifest["records_filename"]
        if not isinstance(records_name, str):
            raise MigrationError("migration manifest contains an invalid records path")
        records_path = Path(records_name)
        if records_path.is_absolute() or records_path.name != records_name:
            raise MigrationError("migration manifest contains an unsafe records path")
        records_path = root / records_path
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        raise MigrationError("invalid migration export manifest") from exc
    if manifest.get("format") != FORMAT or manifest.get("schema_version") != SCHEMA_VERSION:
        raise MigrationError("unsupported migration export format")
    actual_hash, actual_size = _sha256_file(records_path)
    if actual_hash != manifest.get("records_sha256") or actual_size != manifest.get("records_size"):
        raise MigrationError("migration records artifact failed checksum/size validation")
    records = []
    for line in records_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    if len(records) != manifest.get("record_count"):
        raise MigrationError("migration record count does not match manifest")
    return manifest, records


def import_operation_id(export_sha256: Any, source_row_id: Any, memory_id: Any) -> str:
    """Return the deterministic operation ID that imports one export row.

    `postgres.proven_accepted_import_sql` derives the same value in SQL from
    the columns stored in `migration_dispositions`.
    """
    material = "|".join([str(export_sha256), str(source_row_id), str(memory_id)])
    return "chroma-import-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:40]


def _operation_id(manifest: Mapping[str, Any], record: Mapping[str, Any]) -> str:
    return import_operation_id(
        manifest["source_sha256"], record.get("source_row_id"), record.get("memory_id")
    )


def _migration_queue_limits(store: Any, records: Sequence[Mapping[str, Any]]) -> QueueLimits | None:
    """Return a bounded maintenance budget large enough for one import batch.

    Normal writes keep the strict live outbox limits. A sealed migration is an
    explicit offline operation whose canonical rows are imported before the
    one-shot Qdrant rebuild, so its pending projections must fit as one bounded
    maintenance set rather than stopping at the normal live queue cap.
    """
    current = getattr(store, "queue_limits", None)
    if not isinstance(current, QueueLimits):
        return None
    serialized_bytes = sum(len(canonical_json(record).encode("utf-8")) for record in records)
    return QueueLimits(
        max_records=max(current.max_records, len(records) + 1),
        max_bytes=max(current.max_bytes, serialized_bytes + current.max_bytes),
        max_age_seconds=max(current.max_age_seconds, 7 * 24 * 60 * 60),
    )


def load_disposition_report(directory: str | Path, report_path: str | Path) -> tuple[dict[str, Any], str]:
    path = Path(report_path).expanduser().resolve()
    try:
        raw = path.read_bytes()
        report = json.loads(raw.decode("utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MigrationError("a valid disposition report is required") from exc
    if not isinstance(report, dict):
        raise MigrationError("a valid disposition report is required")
    manifest, _ = load_export(directory)
    if (
        report.get("format") != FORMAT
        or report.get("schema_version") != SCHEMA_VERSION
        or report.get("policy_version") != DISPOSITION_POLICY_VERSION
    ):
        raise MigrationError("unsupported disposition report format or policy version")
    if (
        report.get("source_sha256") != manifest.get("source_sha256")
        or report.get("source_record_count") != manifest.get("record_count")
    ):
        raise MigrationError("disposition report is not bound to this export")
    expected = migration_disposition_report(directory)
    if canonical_json(report) != canonical_json(expected):
        raise MigrationError("disposition report evidence does not match the export")
    return report, hashlib.sha256(raw).hexdigest()


def import_export(
    directory: str | Path,
    store: Any,
    *,
    disposition_report_path: str | Path | None = None,
    embedding_model_version: str | None = None,
    preprocessing_version: str | None = None,
) -> dict[str, Any]:
    if disposition_report_path is None:
        raise MigrationError("a disposition report is required for import")
    manifest, records = load_export(directory)
    disposition_report, report_sha256 = load_disposition_report(directory, disposition_report_path)
    dispositions = {
        str(item.get("source_row_id")): item
        for item in disposition_report.get("records", [])
        if isinstance(item, dict)
    }
    record_ids = {str(record.get("source_row_id")) for record in records}
    if set(dispositions) != record_ids:
        raise MigrationError("disposition report does not contain exactly one entry per export record")
    imported = 0
    replayed = 0
    skipped = 0
    quarantined = 0
    lineage_review = 0
    discrepancies = list(manifest.get("discrepancies", []))
    disposition_entries: list[dict[str, Any]] = []
    for record in records:
        source_row_id = str(record.get("source_row_id"))
        disposition = dispositions[source_row_id]
        state = disposition.get("disposition")
        if state not in {"accept", "quarantine"}:
            raise MigrationError(f"unknown migration disposition for source row {source_row_id!r}")
        disposition_entries.append(
            {
                "export_sha256": str(manifest["source_sha256"]),
                "report_sha256": report_sha256,
                "policy_version": DISPOSITION_POLICY_VERSION,
                "source_row_id": source_row_id,
                "memory_id": record.get("memory_id"),
                "disposition": str(state),
                "reasons": list(disposition.get("reasons") or []),
                "evidence": dict(disposition),
                "record": dict(record),
            }
        )
    if not hasattr(store, "record_migration_dispositions"):
        raise MigrationError("store does not support migration disposition persistence")
    store.record_migration_dispositions(disposition_entries)

    existing_operation_hashes: dict[str, str] = {}
    existing_hash_reader = getattr(store, "existing_operation_payload_hashes", None)
    if callable(existing_hash_reader):
        importable_operation_ids = [
            _operation_id(manifest, record)
            for record in records
            if dispositions[str(record.get("source_row_id"))].get("disposition") != "quarantine"
            and record.get("content") is not None
            and record.get("memory_id") is not None
        ]
        raw_hashes: Any = existing_hash_reader(importable_operation_ids)
        existing_operation_hashes = {
            str(key): str(value) for key, value in raw_hashes.items()
        }

    previous_limits = getattr(store, "queue_limits", None)
    maintenance_limits = _migration_queue_limits(store, records)
    if maintenance_limits is not None:
        store.queue_limits = maintenance_limits
    try:
        for record in records:
            source_row_id = str(record.get("source_row_id"))
            disposition = dispositions[source_row_id]
            state = disposition.get("disposition")
            if state not in {"accept", "quarantine"}:
                raise MigrationError(f"unknown migration disposition for source row {source_row_id!r}")
            if state == "quarantine":
                quarantined += 1
                continue
            if record.get("content") is None or record.get("memory_id") is None:
                skipped += 1
                discrepancies.append({"code": "unimportable_record", "source_row_id": record.get("source_row_id")})
                continue
            request = SubmitRequest(
                operation_id=_operation_id(manifest, record),
                memory_id=str(record["memory_id"]),
                content=str(record["content"]),
                metadata=dict(record.get("metadata") or {}),
                tombstone=bool(record.get("tombstone", False)),
                principal="migration",
                producer="chroma-import-v1",
                extractor_version="chroma-import-v1",
                embedding_model_version=embedding_model_version,
                preprocessing_version=preprocessing_version,
            )
            existing_hash = existing_operation_hashes.get(request.operation_id)
            if existing_hash is not None:
                if existing_hash != payload_hash(request.payload()):
                    raise MigrationError(
                        f"existing operation {request.operation_id!r} has a different payload hash"
                    )
                replayed += 1
                continue
            result = store.submit(request)
            if result.replayed:
                replayed += 1
            else:
                imported += 1
    finally:
        if maintenance_limits is not None:
            store.queue_limits = previous_limits
    return {
        "format": FORMAT,
        "source_sha256": manifest["source_sha256"],
        "record_count": len(records),
        "imported": imported,
        "replayed": replayed,
        "skipped": skipped,
        "quarantined": quarantined,
        "lineage_review": lineage_review,
        "discrepancies": discrepancies,
    }


def parity_report(
    directory: str | Path,
    store: Any,
    *,
    disposition_report_path: str | Path | None = None,
    expected_embedding_model_version: str | None = None,
    expected_preprocessing_version: str | None = None,
) -> dict[str, Any]:
    if disposition_report_path is None:
        raise MigrationError("a disposition report is required for parity")
    manifest, records = load_export(directory)
    disposition_report, report_sha256 = load_disposition_report(directory, disposition_report_path)
    dispositions = {
        str(item.get("source_row_id")): item
        for item in disposition_report.get("records", [])
        if isinstance(item, dict)
    }
    expected = {
        str(record["memory_id"]): record
        for record in records
        if record.get("memory_id") is not None
        and record.get("content") is not None
        and dispositions.get(str(record.get("source_row_id")), {}).get("disposition") != "quarantine"
    }
    actual_records = {record.memory_id: record for record in store.current_records()}
    noncanonical_source_hash_rows = {
        str(item.get("source_row_id"))
        for item in dispositions.values()
        if "legacy_noncanonical_source_hash" in list(item.get("reasons") or [])
    }
    source_discrepancies: list[dict[str, Any]] = [
        item
        for item in manifest.get("discrepancies", [])
        if not (
            item.get("code") == "source_content_hash_not_chunk_hash"
            and str(item.get("source_row_id")) in noncanonical_source_hash_rows
        )
    ]
    canonical_discrepancies: list[dict[str, Any]] = []
    for memory_id in sorted(set(expected) - set(actual_records)):
        canonical_discrepancies.append({"code": "missing_canonical_memory", "memory_id": memory_id})
    for memory_id in sorted(set(actual_records) - set(expected)):
        canonical_discrepancies.append({"code": "unexpected_canonical_memory", "memory_id": memory_id})
    for memory_id in sorted(set(expected) & set(actual_records)):
        source = expected[memory_id]
        actual = actual_records[memory_id]
        expected_hash = source.get("content_hash") or content_hash(str(source["content"]))
        if actual.content_hash != expected_hash:
            canonical_discrepancies.append({"code": "canonical_content_hash_mismatch", "memory_id": memory_id})
        if dict(actual.metadata) != dict(source.get("metadata") or {}):
            canonical_discrepancies.append({"code": "canonical_metadata_mismatch", "memory_id": memory_id})
        if (
            expected_embedding_model_version is not None
            and actual.embedding_model_version != expected_embedding_model_version
        ):
            canonical_discrepancies.append({"code": "canonical_embedding_model_mismatch", "memory_id": memory_id})
        if (
            expected_preprocessing_version is not None
            and actual.preprocessing_version != expected_preprocessing_version
        ):
            canonical_discrepancies.append({"code": "canonical_preprocessing_mismatch", "memory_id": memory_id})
        if bool(actual.tombstone) != bool(source.get("tombstone", False)):
            canonical_discrepancies.append({"code": "canonical_tombstone_mismatch", "memory_id": memory_id})
    if hasattr(store, "migration_disposition_count"):
        ledger_count = store.migration_disposition_count(str(manifest["source_sha256"]))
        if ledger_count != len(records):
            canonical_discrepancies.append(
                {
                    "code": "migration_disposition_ledger_count_mismatch",
                    "expected": len(records),
                    "actual": ledger_count,
                }
            )
    else:
        canonical_discrepancies.append({"code": "migration_disposition_ledger_unavailable"})
    return {
        "format": FORMAT,
        "source_sha256": manifest["source_sha256"],
        "disposition_report_sha256": report_sha256,
        "source_record_count": len(records),
        "expected_importable_count": len(expected),
        "expected_quarantine_count": sum(
            item.get("disposition") == "quarantine" for item in dispositions.values()
        ),
        "canonical_record_count": len(actual_records),
        "ok": not source_discrepancies and not canonical_discrepancies,
        "canonical_ok": not canonical_discrepancies,
        "source_discrepancies": source_discrepancies,
        "canonical_discrepancies": canonical_discrepancies,
        "discrepancies": source_discrepancies + canonical_discrepancies,
    }


def migration_disposition_report(directory: str | Path) -> dict[str, Any]:
    manifest, records = load_export(directory)

    def recomputed_hash(record: Mapping[str, Any]) -> str | None:
        content = record.get("content")
        return None if content is None else content_hash(str(content))

    def declared_hashes(record: Mapping[str, Any]) -> set[str]:
        value = record.get("source_content_hash")
        return {part.strip() for part in str(value).split(",") if part.strip()} if value else set()

    record_context: dict[str, tuple[str | None, set[str]]] = {
        str(record.get("source_row_id")): (recomputed_hash(record), declared_hashes(record))
        for record in records
    }
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        source_file = (record.get("metadata") or {}).get("source_file")
        if source_file:
            groups.setdefault(str(source_file), []).append(record)

    group_context: dict[str, tuple[int, set[str], set[str]]] = {}
    for source_file, group in groups.items():
        group_declared: set[str] = set()
        group_chunk_hashes: set[str] = set()
        for item in group:
            actual_hash, declared = record_context[str(item.get("source_row_id"))]
            group_declared.update(declared)
            if actual_hash:
                group_chunk_hashes.add(actual_hash)
        group_context[source_file] = (len(group), group_declared, group_chunk_hashes)

    dispositions: list[dict[str, Any]] = []
    pattern_records = 0
    exceptional_records = 0
    incomplete_records = 0
    unimportable_records = 0
    quarantine_records = 0
    review_records = 0
    noncanonical_source_hash_records = 0
    pattern_shared_hash = True
    pattern_multi_record_group = True
    pattern_hash_absent_from_chunks = True
    recomputed_hash_mismatches = 0

    for record in records:
        metadata = dict(record.get("metadata") or {})
        source_file = metadata.get("source_file")
        actual_hash, declared = record_context[str(record.get("source_row_id"))]
        stored_hash = record.get("content_hash")
        hash_matches_recomputed = actual_hash == stored_hash
        if not hash_matches_recomputed:
            recomputed_hash_mismatches += 1

        source_hash_mismatch = bool(declared and actual_hash and actual_hash not in declared)
        group_count, group_declared, group_chunk_hashes = group_context.get(
            str(source_file), (0, set(), set())
        )
        legacy_pattern = bool(
            source_hash_mismatch
            and group_count > 1
            and len(declared) == 1
            and len(group_declared) == 1
            and declared.issubset(group_declared)
            and declared.isdisjoint(group_chunk_hashes)
        )
        # The legacy conversation miner stamps content_hash only on chunk zero
        # as a dedup fingerprint of conversation.strip(), not as a hash of the
        # individual drawer chunk. Require its complete persisted signature so a
        # generic source-level hash mismatch cannot be silently accepted.
        legacy_noncanonical_source_hash = bool(
            legacy_pattern
            and metadata.get("ingest_mode") == "convos"
            and metadata.get("extract_mode") == "exchange"
            and metadata.get("chunk_index") in {0, "0"}
            and metadata.get("normalize_version") in {2, "2"}
            and metadata.get("id_recipe") == "v3"
        )
        missing_metadata = bool(
            source_file
            and (metadata.get("chunk_index") is None or metadata.get("chunk_total") is None)
        )
        unimportable = record.get("content") is None or record.get("memory_id") is None

        reasons: list[str] = []
        if not hash_matches_recomputed:
            reasons.append("record_content_hash_mismatch")
        if legacy_pattern:
            pattern_records += 1
            pattern_shared_hash = pattern_shared_hash and len(group_declared) == 1
            pattern_multi_record_group = pattern_multi_record_group and group_count > 1
            pattern_hash_absent_from_chunks = pattern_hash_absent_from_chunks and declared.isdisjoint(group_chunk_hashes)
        if legacy_noncanonical_source_hash:
            noncanonical_source_hash_records += 1
            reasons.append("legacy_noncanonical_source_hash")
        elif source_hash_mismatch:
            exceptional_records += 1
            reasons.append("exceptional_source_hash_mismatch")
        if missing_metadata:
            incomplete_records += 1
            reasons.append("incomplete_chunk_metadata")
        if unimportable:
            unimportable_records += 1
            reasons.append("unimportable_record")
        if not reasons:
            disposition = "accept"
        elif legacy_noncanonical_source_hash and reasons == ["legacy_noncanonical_source_hash"]:
            disposition = "accept"
        else:
            # Only the complete legacy conversation-writer signature proves
            # the source hash is noncanonical. All other anomalies remain
            # excluded until independent source evidence resolves them.
            disposition = "quarantine"
            quarantine_records += 1
        item = {
            "source_row_id": record.get("source_row_id"),
            "memory_id": record.get("memory_id"),
            "disposition": disposition,
            "record_hash_matches_recomputed": hash_matches_recomputed,
        }
        if reasons:
            item.update(
                {
                    "source_file": source_file,
                    "reasons": reasons,
                    "declared_source_hashes": sorted(declared),
                    "record_content_hash": actual_hash,
                    "stored_record_content_hash": stored_hash,
                    "source_group_record_count": group_count,
                    "source_group_declared_hash_count": len(group_declared),
                    "source_group_chunk_hash_count": len(group_chunk_hashes),
                }
            )
        dispositions.append(item)

    return {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "policy_version": DISPOSITION_POLICY_VERSION,
        "source_sha256": manifest["source_sha256"],
        "source_record_count": len(records),
        "status": (
            "blocked_pending_quarantine_review"
            if quarantine_records
            else "accepted_noncanonical_source_metadata"
            if noncanonical_source_hash_records
            else "no_findings"
        ),
        "counts": {
            "legacy_source_hash_pattern_records": pattern_records,
            "legacy_noncanonical_source_hash_records": noncanonical_source_hash_records,
            "exceptional_hash_mismatch_records": exceptional_records,
            "incomplete_metadata_records": incomplete_records,
            "unimportable_records": unimportable_records,
            "quarantine_records": quarantine_records,
            "legacy_source_hash_review_records": review_records,
            "accepted_records": len(records) - quarantine_records,
            "affected_records": sum(item["disposition"] != "accept" for item in dispositions),
            "recomputed_hash_mismatches": recomputed_hash_mismatches,
        },
        "proof": {
            "pattern_records_have_shared_declared_source_hash": pattern_shared_hash,
            "pattern_records_have_multiple_record_groups": pattern_multi_record_group,
            "pattern_declared_hash_absent_from_group_chunk_hashes": pattern_hash_absent_from_chunks,
            "legacy_source_hash_is_noncanonical_metadata": bool(noncanonical_source_hash_records),
            "source_lineage_proven": False,
            "source_lineage_evidence_required": False,
            "source_lineage_audit_status": (
                "unproven_noncanonical_metadata"
                if noncanonical_source_hash_records
                else "not_applicable"
            ),
        },
        "records": sorted(dispositions, key=lambda item: str(item.get("source_row_id"))),
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Non-destructive Chroma migration tooling")
    subparsers = parser.add_subparsers(dest="command", required=True)
    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--source-db", required=True)
    export_parser.add_argument("--output-dir", required=True)
    export_parser.add_argument("--collection")
    export_parser.add_argument("--allow-live-read-only", action="store_true")
    import_parser = subparsers.add_parser("import")
    import_parser.add_argument("--input-dir", required=True)
    import_parser.add_argument("--disposition-report", required=True)
    import_parser.add_argument("--embedding-model-version", required=True)
    import_parser.add_argument("--preprocessing-version", required=True)
    import_parser.add_argument("--dsn-env", default="MEMPALACE_ATRIUM_DSN")
    parity_parser = subparsers.add_parser("parity")
    parity_parser.add_argument("--input-dir", required=True)
    parity_parser.add_argument("--disposition-report", required=True)
    parity_parser.add_argument("--dsn-env", default="MEMPALACE_ATRIUM_DSN")
    disposition_parser = subparsers.add_parser("disposition")
    disposition_parser.add_argument("--input-dir", required=True)
    disposition_parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        artifact = export_chroma(
            args.source_db,
            args.output_dir,
            collection_name=args.collection,
            allow_live_read_only=args.allow_live_read_only,
        )
        print(json.dumps({"exported": True, "record_count": artifact.manifest["record_count"]}))
        return 0
    if args.command == "disposition":
        output = Path(args.output).expanduser().resolve()
        if output.exists():
            raise MigrationError(f"refusing to overwrite disposition report: {output}")
        report = migration_disposition_report(args.input_dir)
        _atomic_write(output, (canonical_json(report) + "\n").encode("utf-8"))
        print(json.dumps({
            "report_written": True,
            "output": str(output),
            "status": report["status"],
            "affected_records": report["counts"]["affected_records"],
        }, sort_keys=True))
        return 0
    dsn = os.environ.get(args.dsn_env)
    if not dsn:
        parser.error(f"{args.dsn_env} must be set in the environment")
    from .postgres import PostgresStore

    store = PostgresStore(dsn)
    store.apply_migrations()
    result = (
        import_export(
            args.input_dir,
            store,
            disposition_report_path=args.disposition_report,
            embedding_model_version=getattr(args, "embedding_model_version", None),
            preprocessing_version=getattr(args, "preprocessing_version", None),
        )
        if args.command == "import"
        else parity_report(args.input_dir, store, disposition_report_path=args.disposition_report)
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("ok", True) else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
