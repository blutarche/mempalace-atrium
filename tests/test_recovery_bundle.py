from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from mempalace_atrium.recovery_bundle import (
    BundleValidationError,
    verify_recovery_fingerprint,
    verify_restore_dump_bundle,
)


class RecoveryBundleTests(unittest.TestCase):
    def _write_manifest(self, root: Path, paths: list[Path]) -> None:
        records = []
        for path in paths:
            records.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "size": path.stat().st_size,
                }
            )
        (root / "INTEGRITY.json").write_text(
            json.dumps({"algorithm": "sha256", "files": records}),
            encoding="utf-8",
        )

    def test_restore_bundle_verifies_the_selected_dump_before_restore(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dump = root / "postgres.dump"
            dump.write_bytes(b"valid custom dump fixture")
            recovery = root / "RECOVERY.md"
            recovery.write_text("recovery instructions", encoding="utf-8")
            self._write_manifest(root, [dump, recovery])

            verify_restore_dump_bundle(dump)

            dump.write_bytes(b"x" * len(b"valid custom dump fixture"))
            with self.assertRaisesRegex(BundleValidationError, "checksum mismatch"):
                verify_restore_dump_bundle(dump)

    def test_restore_bundle_rejects_duplicate_entries_and_unlisted_dump(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dump = root / "postgres.dump"
            dump.write_bytes(b"valid custom dump fixture")
            digest = hashlib.sha256(dump.read_bytes()).hexdigest()
            (root / "INTEGRITY.json").write_text(
                json.dumps(
                    {
                        "algorithm": "sha256",
                        "files": [
                            {"path": "postgres.dump", "sha256": digest, "size": dump.stat().st_size},
                            {"path": "postgres.dump", "sha256": digest, "size": dump.stat().st_size},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(BundleValidationError, "duplicate"):
                verify_restore_dump_bundle(dump)

    def test_restore_bundle_ignores_only_apfs_fsevent_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dump = root / "postgres.dump"
            dump.write_bytes(b"valid custom dump fixture")
            self._write_manifest(root, [dump])
            system_metadata = root / ".fseventsd"
            system_metadata.mkdir()
            (system_metadata / "0000000000000001").write_bytes(b"apfs metadata")

            verify_restore_dump_bundle(dump)

            (root / "unexpected.txt").write_text("must remain rejected", encoding="utf-8")
            with self.assertRaisesRegex(BundleValidationError, "file set"):
                verify_restore_dump_bundle(dump)

    def test_recovery_fingerprint_requires_exact_canonical_state(self) -> None:
        expected = {
            "version": 1,
            "canonical_head_seq": 42,
            "memory_current_total": 4,
            "memory_current_active": 3,
            "memory_current_tombstones": 1,
            "memory_revision_count": 6,
            "operation_count": 6,
            "operations_by_state": {"visible": 6},
            "outbox_by_state": {"processed": 6},
            "migration_versions": ["001_initial.sql"],
            "migration_disposition_count": 16,
        }

        verify_recovery_fingerprint(expected, dict(expected))
        actual = dict(expected)
        actual["memory_current_active"] = 2
        with self.assertRaisesRegex(BundleValidationError, "fingerprint mismatch"):
            verify_recovery_fingerprint(expected, actual)


if __name__ == "__main__":
    unittest.main()
