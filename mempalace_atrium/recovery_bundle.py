#!/usr/bin/env python3
"""Verify one encrypted Atrium recovery bundle before a restore action.

The module uses only the Python standard library so backup creation can copy it
into a decrypted recovery image.  The copied verifier validates every declared
file and rejects unlisted or duplicate files before PostgreSQL is contacted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class BundleValidationError(ValueError):
    """A recovery bundle does not match its integrity manifest."""


_FINGERPRINT_KEYS = frozenset(
    {
        "version",
        "canonical_head_seq",
        "memory_current_total",
        "memory_current_active",
        "memory_current_tombstones",
        "memory_revision_count",
        "operation_count",
        "operations_by_state",
        "outbox_by_state",
        "migration_versions",
        "migration_disposition_count",
    }
)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def _safe_relative(value: Any) -> PurePosixPath:
    if not isinstance(value, str):
        raise BundleValidationError("integrity manifest path is invalid")
    relative = PurePosixPath(value)
    if not value or relative.is_absolute() or ".." in relative.parts or "." in relative.parts:
        raise BundleValidationError("integrity manifest path is unsafe")
    return relative


def _is_apfs_fsevent_metadata(relative: PurePosixPath) -> bool:
    """APFS creates this reserved directory after the sealed file manifest."""
    return bool(relative.parts) and relative.parts[0] == ".fseventsd"


def _verify_semantic_recovery_manifest(root: Path, declared_names: set[str]) -> None:
    """Bind schema-2 canonical data to the bundle's recovery topology."""
    if "manifest.json" not in declared_names:
        return
    if "RECOVERY_TOPOLOGY.json" not in declared_names:
        raise BundleValidationError("semantic recovery bundle has no recovery topology")
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        topology = json.loads((root / "RECOVERY_TOPOLOGY.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleValidationError("semantic recovery manifest is unreadable") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 2:
        raise BundleValidationError("semantic recovery manifest has an unsupported schema version")
    fingerprint = manifest.get("postgresql_recovery_fingerprint")
    if not isinstance(fingerprint, dict):
        raise BundleValidationError("semantic recovery manifest has no PostgreSQL fingerprint")
    verify_recovery_fingerprint(fingerprint, fingerprint)
    binding = manifest.get("recovery_topology")
    if not isinstance(binding, dict) or binding.get("schema_version") != 1:
        raise BundleValidationError("semantic recovery manifest has no topology binding")
    if not isinstance(topology, dict) or topology.get("schema_version") != 1:
        raise BundleValidationError("recovery topology has an unsupported schema version")
    profile = binding.get("backup_profile")
    if profile not in {"stage", "host"} or topology.get("backup_profile") != profile:
        raise BundleValidationError("recovery topology profile does not match the bundle")
    expected_sha256 = binding.get("sha256")
    if not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
        raise BundleValidationError("semantic recovery manifest has an invalid topology checksum")
    if _digest(root / "RECOVERY_TOPOLOGY.json") != expected_sha256:
        raise BundleValidationError("recovery topology checksum mismatch")


def verify_restore_dump_bundle(dump_path: str | Path) -> None:
    """Verify the full bundle and require the selected dump to be declared."""
    dump = Path(dump_path)
    if dump.is_symlink() or not dump.is_file():
        raise BundleValidationError("PostgreSQL dump must be a regular file")
    root = dump.parent
    manifest_path = root / "INTEGRITY.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise BundleValidationError("recovery bundle integrity manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleValidationError("recovery bundle integrity manifest is unreadable") from exc
    if not isinstance(manifest, dict) or manifest.get("algorithm") != "sha256":
        raise BundleValidationError("recovery bundle integrity manifest has an unsupported algorithm")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise BundleValidationError("recovery bundle integrity manifest has no files")

    declared: set[PurePosixPath] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise BundleValidationError("recovery bundle integrity entry is invalid")
        relative = _safe_relative(entry.get("path"))
        if _is_apfs_fsevent_metadata(relative):
            raise BundleValidationError("recovery bundle must not declare APFS event metadata")
        if relative in declared:
            raise BundleValidationError("recovery bundle integrity manifest has duplicate paths")
        declared.add(relative)
        size = entry.get("size")
        expected = entry.get("sha256")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise BundleValidationError("recovery bundle integrity size is invalid")
        if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            raise BundleValidationError("recovery bundle integrity checksum is invalid")
        path = root.joinpath(*relative.parts)
        if path.is_symlink() or not path.is_file():
            raise BundleValidationError(f"recovery bundle file is missing: {relative}")
        if path.stat().st_size != size:
            raise BundleValidationError(f"recovery bundle size mismatch: {relative}")
        if _digest(path) != expected:
            raise BundleValidationError(f"recovery bundle checksum mismatch: {relative}")

    actual = {
        relative.as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.name != "INTEGRITY.json"
        and not _is_apfs_fsevent_metadata(relative := PurePosixPath(path.relative_to(root).as_posix()))
    }
    declared_names = {relative.as_posix() for relative in declared}
    if actual != declared_names:
        raise BundleValidationError("recovery bundle file set does not match the integrity manifest")
    if dump.name not in declared_names:
        raise BundleValidationError("selected PostgreSQL dump is not declared by the integrity manifest")
    _verify_semantic_recovery_manifest(root, declared_names)


def verify_recovery_fingerprint(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> None:
    """Require exact restored canonical semantics before Qdrant recovery."""
    if set(expected) != _FINGERPRINT_KEYS or expected.get("version") != 1:
        raise BundleValidationError("recovery fingerprint is incomplete or unsupported")
    if set(actual) != _FINGERPRINT_KEYS or actual.get("version") != 1:
        raise BundleValidationError("restored recovery fingerprint is incomplete or unsupported")
    if dict(expected) != dict(actual):
        raise BundleValidationError("recovery fingerprint mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify an Atrium recovery bundle")
    parser.add_argument("dump", nargs="?", type=Path)
    parser.add_argument("--compare-fingerprint", nargs=2, metavar=("MANIFEST", "ACTUAL_JSON"))
    args = parser.parse_args(argv)
    try:
        if args.compare_fingerprint:
            if args.dump is not None:
                raise BundleValidationError("choose bundle verification or fingerprint comparison")
            manifest_path = Path(args.compare_fingerprint[0])
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                actual = json.loads(args.compare_fingerprint[1])
            except (OSError, json.JSONDecodeError) as exc:
                raise BundleValidationError("recovery fingerprint input is unreadable") from exc
            expected = manifest.get("postgresql_recovery_fingerprint") if isinstance(manifest, dict) else None
            if not isinstance(expected, dict) or not isinstance(actual, dict):
                raise BundleValidationError("recovery fingerprint input is invalid")
            verify_recovery_fingerprint(expected, actual)
            print("atrium_recovery_fingerprint=verified")
            return 0
        if args.dump is None:
            raise BundleValidationError("PostgreSQL dump path is required")
        verify_restore_dump_bundle(args.dump)
    except BundleValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("atrium_recovery_bundle=verified")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
