from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .hashing import canonical_json
from .postgres import PostgresStore
from .qdrant import DEFAULT_ATRIUM_QDRANT_ALIAS, QdrantProjectionBackend, QdrantSnapshotMetadata
from .secret_files import read_owner_secret_file


class BackupError(RuntimeError):
    """A backup was not completely verified and published."""


@dataclass(frozen=True)
class BackupResult:
    output_dir: Path
    dump_path: Path
    manifest_path: Path
    snapshot_path: Path | None
    manifest: Mapping[str, Any]


def _file_digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def _fsync_file(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _run_pg_dump(command: Sequence[str], destination: Path) -> None:
    """Run pg_dump without echoing a DSN or provider error text."""
    try:
        completed = subprocess.run(
            list(command),
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise BackupError("pg_dump could not be started") from exc
    if completed.returncode != 0:
        raise BackupError("pg_dump failed; no backup was published")
    if not destination.is_file() or destination.stat().st_size == 0:
        raise BackupError("pg_dump produced no non-empty dump")


def _run_pg_restore_list(command: Sequence[str]) -> None:
    try:
        completed = subprocess.run(
            list(command),
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise BackupError("pg_restore could not be started") from exc
    if completed.returncode != 0:
        raise BackupError("pg_restore rejected the dump")


def _metadata_value(metadata: Any, key: str, default: Any = None) -> Any:
    if isinstance(metadata, Mapping):
        return metadata.get(key, default)
    return getattr(metadata, key, default)


def _snapshot_metadata(metadata: Any) -> QdrantSnapshotMetadata:
    if isinstance(metadata, QdrantSnapshotMetadata):
        return metadata
    required = {
        "generation_id": _metadata_value(metadata, "generation_id"),
        "source_sequence": _metadata_value(metadata, "source_sequence"),
        "collection_name": _metadata_value(metadata, "collection_name"),
        "manifest_hash": _metadata_value(metadata, "manifest_hash"),
        "snapshot_name": _metadata_value(metadata, "snapshot_name"),
        "snapshot_checksum": _metadata_value(metadata, "snapshot_checksum"),
        "snapshot_size": _metadata_value(metadata, "snapshot_size"),
    }
    if any(required[key] is None for key in ("generation_id", "source_sequence", "collection_name", "manifest_hash")):
        raise BackupError("serving Qdrant metadata is incomplete")
    return QdrantSnapshotMetadata(**required)


def _recovery_fingerprint(store: Any, canonical_head: int) -> dict[str, Any]:
    reader = getattr(store, "recovery_fingerprint", None)
    if not callable(reader):
        return {"version": 1, "canonical_head_seq": canonical_head}
    raw_fingerprint = reader()
    if not isinstance(raw_fingerprint, Mapping):
        raise BackupError("PostgreSQL recovery fingerprint is invalid")
    fingerprint = {str(key): value for key, value in raw_fingerprint.items()}
    if fingerprint.get("canonical_head_seq") != canonical_head:
        raise BackupError("PostgreSQL recovery fingerprint does not match canonical head")
    return fingerprint


def create_backup(
    store: Any,
    output_dir: str | os.PathLike[str],
    *,
    qdrant_backend: Any | None = None,
    snapshot_downloader: Callable[[QdrantSnapshotMetadata, Path], Path | None] | None = None,
    qdrant_snapshot_policy: str = "required",
    dump_runner: Callable[[Sequence[str], Path], None] | None = None,
    pg_dump_bin: str = "pg_dump",
) -> BackupResult:
    """Create and verify a PostgreSQL dump plus optional Qdrant artifact.

    PostgreSQL is the recovery authority. The Qdrant artifact is an optional
    fast-recovery snapshot bound to the serving generation. This function does
    not encrypt or upload data; callers must place its completed bundle inside
    an existing encrypted, off-host backup workflow.
    """
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    if qdrant_snapshot_policy not in {"required", "optional", "disabled"}:
        raise BackupError("Qdrant snapshot policy must be required, optional, or disabled")
    if qdrant_snapshot_policy == "required" and qdrant_backend is None:
        raise BackupError("a required Qdrant snapshot needs a Qdrant backend")
    final_dump = target / "postgres.dump"
    final_manifest = target / "manifest.json"
    final_snapshot: Path | None = None
    if final_dump.exists() or final_manifest.exists():
        raise BackupError("backup output already contains a published artifact")

    parent = target.parent
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=str(parent)))
    published: list[Path] = []
    try:
        staged_dump = staging / "postgres.dump"
        dsn = getattr(store, "dsn", None)
        if not dsn:
            raise BackupError("a PostgreSQL DSN is required for pg_dump")
        canonical_head_before = int(store.head_seq())
        recovery_fingerprint_before = _recovery_fingerprint(store, canonical_head_before)
        command = [
            pg_dump_bin,
            "--format=custom",
            "--no-owner",
            "--file",
            str(staged_dump),
            "--dbname",
            str(dsn),
        ]
        (dump_runner or _run_pg_dump)(command, staged_dump)
        if not staged_dump.is_file() or staged_dump.stat().st_size == 0:
            raise BackupError("pg_dump produced no non-empty dump")
        _fsync_file(staged_dump)
        dump_size, dump_sha256 = _file_digest(staged_dump)

        generation_metadata = None
        metadata_reader = getattr(store, "serving_generation_metadata", None)
        if callable(metadata_reader):
            backend_alias = getattr(qdrant_backend, "alias", None)
            generation_metadata = (
                metadata_reader(alias=backend_alias)
                if qdrant_backend is not None and isinstance(backend_alias, str)
                else metadata_reader()
            )

        snapshot_manifest: dict[str, Any] = {
            "qdrant_snapshot_policy": qdrant_snapshot_policy,
            "qdrant_snapshot_status": "disabled" if qdrant_snapshot_policy == "disabled" else "unavailable",
            "qdrant_generation_id": None,
            "qdrant_source_sequence": None,
            "qdrant_collection_name": None,
            "qdrant_manifest_hash": None,
            "qdrant_snapshot_name": None,
            "qdrant_snapshot_sha256": None,
            "qdrant_snapshot_size": None,
        }
        staged_snapshot: Path | None = None
        if qdrant_backend is not None and qdrant_snapshot_policy != "disabled":
            try:
                if generation_metadata is None:
                    raise BackupError("a requested Qdrant snapshot has no serving generation metadata")
                snapshot_metadata = _snapshot_metadata(generation_metadata)
                if snapshot_metadata.source_sequence != canonical_head_before:
                    raise BackupError(
                        "Qdrant serving generation source sequence does not match canonical head"
                    )
                state_reader = getattr(store, "serving_projection_state", None)
                if callable(state_reader):
                    projection_state = state_reader(getattr(qdrant_backend, "alias", None))
                    if not isinstance(projection_state, Mapping):
                        raise BackupError("Qdrant serving projection cursor is unavailable")
                    if (
                        projection_state.get("checkpoint_generation_id")
                        != snapshot_metadata.generation_id
                        or projection_state.get("collection_name")
                        != snapshot_metadata.collection_name
                        or int(projection_state.get("applied_through_sequence", -1))
                        != snapshot_metadata.source_sequence
                    ):
                        raise BackupError(
                            "Qdrant serving projection cursor is not bound to the snapshot checkpoint"
                        )
                snapshot_name = snapshot_metadata.snapshot_name
                if not snapshot_name:
                    raise BackupError("a requested Qdrant snapshot has no snapshot name")
                safe_name = Path(snapshot_name).name
                staged_snapshot = staging / f"qdrant-{safe_name}"
                downloader = snapshot_downloader or qdrant_backend.download_snapshot
                downloader(snapshot_metadata, staged_snapshot)
                if not staged_snapshot.is_file() or staged_snapshot.stat().st_size == 0:
                    raise BackupError("Qdrant snapshot produced no non-empty artifact")
                _fsync_file(staged_snapshot)
                snapshot_size, snapshot_sha256 = _file_digest(staged_snapshot)
                if snapshot_metadata.snapshot_size is not None and snapshot_metadata.snapshot_size != snapshot_size:
                    raise BackupError("Qdrant snapshot size verification failed")
                if snapshot_metadata.snapshot_checksum and snapshot_metadata.snapshot_checksum.lower() != snapshot_sha256:
                    raise BackupError("Qdrant snapshot checksum verification failed")
                snapshot_manifest.update(
                    {
                        "qdrant_snapshot_status": "verified",
                        "qdrant_generation_id": snapshot_metadata.generation_id,
                        "qdrant_source_sequence": snapshot_metadata.source_sequence,
                        "qdrant_collection_name": snapshot_metadata.collection_name,
                        "qdrant_manifest_hash": snapshot_metadata.manifest_hash,
                        "qdrant_snapshot_name": snapshot_metadata.snapshot_name,
                        "qdrant_snapshot_sha256": snapshot_sha256,
                        "qdrant_snapshot_size": snapshot_size,
                    }
                )
            except BackupError:
                if qdrant_snapshot_policy == "required":
                    raise
                if staged_snapshot is not None:
                    staged_snapshot.unlink(missing_ok=True)
                staged_snapshot = None
            except Exception as exc:
                if qdrant_snapshot_policy == "required":
                    raise BackupError("Qdrant snapshot failed") from exc
                if staged_snapshot is not None:
                    staged_snapshot.unlink(missing_ok=True)
                staged_snapshot = None

        canonical_head_after = int(store.head_seq())
        if canonical_head_after != canonical_head_before:
            raise BackupError("canonical head changed during backup; no backup was published")
        recovery_fingerprint_after = _recovery_fingerprint(store, canonical_head_after)
        if recovery_fingerprint_after != recovery_fingerprint_before:
            raise BackupError("canonical recovery fingerprint changed during backup; no backup was published")
        manifest: dict[str, Any] = {
            "schema_version": 2,
            "canonical_head_seq": canonical_head_before,
            "postgresql_recovery_fingerprint": recovery_fingerprint_before,
            "dump_filename": final_dump.name,
            "dump_size": dump_size,
            "dump_sha256": dump_sha256,
            "encryption": "not_performed",
            "off_host_publication_required": True,
            "recovery_order": [
                "restore_postgresql_dump",
                "apply_schema_migrations_if_needed",
                "rebuild_qdrant_from_postgresql",
                "optionally_restore_verified_qdrant_snapshot",
                "validate_generation_manifest_and_watermark",
            ],
            **snapshot_manifest,
        }
        staged_manifest = staging / "manifest.json"
        staged_manifest.write_text(
            canonical_json(manifest) + "\n",
            encoding="utf-8",
        )
        _fsync_file(staged_manifest)

        # Publish only after all files and hashes have been verified. The
        # staging directory is removed on every failure before publication.
        os.replace(staged_dump, final_dump)
        published.append(final_dump)
        if staged_snapshot is not None:
            final_snapshot = target / staged_snapshot.name
            os.replace(staged_snapshot, final_snapshot)
            published.append(final_snapshot)
        os.replace(staged_manifest, final_manifest)
        published.append(final_manifest)
        return BackupResult(
            output_dir=target,
            dump_path=final_dump,
            manifest_path=final_manifest,
            snapshot_path=final_snapshot,
            manifest=manifest,
        )
    except BackupError:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        for path in published:
            path.unlink(missing_ok=True)
        raise BackupError("backup failed; no backup was published") from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def verify_dump(
    dump_path: str | os.PathLike[str],
    *,
    pg_restore_bin: str = "pg_restore",
    restore_runner: Callable[[Sequence[str]], None] | None = None,
) -> None:
    """Verify that pg_restore can read a custom-format dump directory entry."""
    path = Path(dump_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise BackupError("dump is missing or empty")
    command = [pg_restore_bin, "--list", str(path)]
    (restore_runner or _run_pg_restore_list)(command)


def _core_snapshot_downloader(
    manager: str,
    control_key_file: str,
    qdrant_url: str,
) -> Callable[[QdrantSnapshotMetadata, Path], Path]:
    """Return a downloader that delegates only snapshot retrieval to Core.

    The Atrium backup process intentionally receives only the Core key *path*.
    The separate Core-owned manager validates and reads that file in its own
    process.  API, worker, and data-plane backup clients therefore cannot use
    the management credential for alias or collection lifecycle actions.
    """

    def download(metadata: QdrantSnapshotMetadata, destination: Path) -> Path:
        command = [
            manager,
            "download",
            "--qdrant-url",
            qdrant_url,
            "--api-key-file",
            control_key_file,
            "--collection-name",
            metadata.collection_name,
            "--snapshot-name",
            metadata.snapshot_name,
            "--destination",
            str(destination),
        ]
        try:
            completed = subprocess.run(
                command,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise BackupError("Core Qdrant snapshot manager could not be started") from exc
        if completed.returncode != 0:
            raise BackupError("Core Qdrant snapshot manager rejected the snapshot download")
        return destination

    return download


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backup the MemPalace PostgreSQL canonical store")
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_parser = subparsers.add_parser("create")
    create_parser.add_argument("--dsn", required=True)
    create_parser.add_argument("--output-dir", required=True, type=Path)
    create_parser.add_argument("--qdrant-url")
    create_parser.add_argument("--qdrant-alias", default=DEFAULT_ATRIUM_QDRANT_ALIAS)
    create_parser.add_argument("--qdrant-api-key-file")
    create_parser.add_argument("--qdrant-snapshot-manager")
    create_parser.add_argument("--qdrant-control-key-file")
    create_parser.add_argument(
        "--qdrant-snapshot-policy",
        choices=("required", "optional", "disabled"),
        default="required",
    )
    create_parser.add_argument("--pg-dump-bin", default="pg_dump")
    create_parser.add_argument("--pg-restore-bin", default="pg_restore")

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("dump", type=Path)
    verify_parser.add_argument("--pg-restore-bin", default="pg_restore")

    args = parser.parse_args(argv)
    if args.command == "verify":
        verify_dump(args.dump, pg_restore_bin=args.pg_restore_bin)
        print(json.dumps({"verified": True, "dump": args.dump.name}))
        return 0

    if bool(args.qdrant_snapshot_manager) != bool(args.qdrant_control_key_file):
        parser.error(
            "--qdrant-snapshot-manager and --qdrant-control-key-file must be used together"
        )
    if args.qdrant_snapshot_manager and not args.qdrant_url:
        parser.error("--qdrant-snapshot-manager requires --qdrant-url")

    store = PostgresStore(args.dsn)
    backend = None
    if args.qdrant_url:
        if not args.qdrant_api_key_file:
            parser.error("--qdrant-api-key-file is required with --qdrant-url")
        try:
            qdrant_api_key = read_owner_secret_file(
                args.qdrant_api_key_file,
                label="Qdrant collection-scoped token",
            )
        except ValueError as exc:
            parser.error(str(exc))
        backend = QdrantProjectionBackend(
            args.qdrant_url,
            alias=args.qdrant_alias,
            api_key=qdrant_api_key,
        )
    result = create_backup(
        store,
        args.output_dir,
        qdrant_backend=backend,
        snapshot_downloader=(
            _core_snapshot_downloader(
                args.qdrant_snapshot_manager,
                args.qdrant_control_key_file,
                args.qdrant_url,
            )
            if args.qdrant_snapshot_manager
            else None
        ),
        qdrant_snapshot_policy=args.qdrant_snapshot_policy,
        pg_dump_bin=args.pg_dump_bin,
    )
    verify_dump(
        result.dump_path,
        pg_restore_bin=args.pg_restore_bin,
    )
    print(json.dumps({"verified": True, "manifest": result.manifest_path.name}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
