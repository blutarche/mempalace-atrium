from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mempalace_atrium.hashing import canonical_json, content_hash
from mempalace_atrium.migration import (
    MigrationError,
    export_chroma,
    import_export,
    load_export,
    migration_disposition_report,
    parity_report,
)
from mempalace_atrium.models import QueueLimits
from mempalace_atrium.store import InMemoryPostgres


class MigrationTests(unittest.TestCase):
    @staticmethod
    def write_disposition_report(artifact: object, path: Path) -> Path:
        report = migration_disposition_report(artifact.directory)  # type: ignore[attr-defined]
        path.write_text(canonical_json(report) + "\n", encoding="utf-8")
        return path

    def make_chroma_fixture(self, root: Path, *, incomplete: bool = False) -> Path:
        source = root / "chroma.sqlite3"
        connection = sqlite3.connect(source)
        connection.executescript(
            """
            CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT, dimension INTEGER, database_id TEXT, config_json_str TEXT, schema_str TEXT);
            CREATE TABLE segments (id TEXT PRIMARY KEY, type TEXT, scope TEXT, collection TEXT);
            CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT, seq_id INTEGER, created_at REAL);
            CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT, int_value INTEGER, float_value REAL, bool_value INTEGER);
            INSERT INTO collections VALUES ('collection-1', 'mempalace_drawers', 384, 'db', '{}', '{}');
            INSERT INTO segments VALUES ('segment-1', 'urn:chroma:segment/vector hnsw:local', 'VECTOR', 'collection-1');
            """
        )
        rows = [
            (1, "drawer-1", 10, 1000.0, "first imported memory", "docs/a.md", 0, 2),
            (2, "drawer-2", 11, 1001.0, "second imported memory", "docs/a.md", 1, 2),
        ]
        for row_id, memory_id, seq, created, document, source_file, index, total in rows:
            connection.execute(
                "INSERT INTO embeddings VALUES (?, 'segment-1', ?, ?, ?)",
                (row_id, memory_id, seq, created),
            )
            metadata = [
                (row_id, "chroma:document", document, None, None, None),
                (row_id, "source_file", source_file, None, None, None),
                (row_id, "chunk_index", None, index, None, None),
                (row_id, "chunk_total", None, total, None, None),
                (row_id, "added_by", "claude-code", None, None, None),
                (row_id, "content_hash", content_hash(document), None, None, None),
                (row_id, "wing", "projects", None, None, None),
            ]
            if incomplete and row_id == 2:
                metadata = [item for item in metadata if item[1] != "chunk_index"]
            connection.executemany("INSERT INTO embedding_metadata VALUES (?, ?, ?, ?, ?, ?)", metadata)
        connection.commit()
        connection.close()
        return source

    def test_export_import_and_parity_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.make_chroma_fixture(root)
            artifact = export_chroma(source, root / "export", collection_name="mempalace_drawers")
            self.assertEqual(artifact.manifest["record_count"], 2)
            self.assertEqual(artifact.manifest["discrepancies"], [])
            manifest, records = load_export(artifact.directory)
            self.assertEqual(manifest["source_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual([record["memory_id"] for record in records], ["drawer-1", "drawer-2"])
            self.assertEqual(records[0]["metadata"]["added_by"], "claude-code")

            store = InMemoryPostgres()
            report_path = self.write_disposition_report(artifact, root / "disposition.json")
            first = import_export(artifact.directory, store, disposition_report_path=report_path)
            second = import_export(artifact.directory, store, disposition_report_path=report_path)
            self.assertEqual(first["imported"], 2)
            self.assertEqual(first["replayed"], 0)
            self.assertEqual(second["imported"], 0)
            self.assertEqual(second["replayed"], 2)
            self.assertEqual(len(store.current_records()), 2)
            report = parity_report(artifact.directory, store, disposition_report_path=report_path)
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["canonical_record_count"], 2)

    def test_import_uses_a_bounded_maintenance_budget_for_large_sealed_sets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = export_chroma(self.make_chroma_fixture(root), root / "export")
            report_path = self.write_disposition_report(artifact, root / "disposition.json")
            store = InMemoryPostgres(
                queue_limits=QueueLimits(max_records=1, max_bytes=1024, max_age_seconds=1)
            )

            result = import_export(artifact.directory, store, disposition_report_path=report_path)

            self.assertEqual(result["imported"], 2)
            self.assertEqual(store.queue_limits.max_records, 1)
            self.assertEqual(store.queue_limits.max_bytes, 1024)

    def test_import_requires_matching_disposition_report_and_quarantines_incomplete_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.make_chroma_fixture(root, incomplete=True)
            artifact = export_chroma(source, root / "export")
            store = InMemoryPostgres()

            with self.assertRaises(MigrationError):
                import_export(artifact.directory, store)

            report_path = self.write_disposition_report(artifact, root / "disposition.json")
            result = import_export(artifact.directory, store, disposition_report_path=report_path)
            self.assertEqual(result["imported"], 1)
            self.assertEqual(result["quarantined"], 1)
            self.assertEqual(result["lineage_review"], 0)
            self.assertEqual({record.memory_id for record in store.current_records()}, {"drawer-1"})
            self.assertEqual(store.migration_disposition_count(), 2)

            tampered = json.loads(report_path.read_text(encoding="utf-8"))
            tampered["counts"]["affected_records"] = 0
            report_path.write_text(canonical_json(tampered) + "\n", encoding="utf-8")
            with self.assertRaises(MigrationError):
                import_export(artifact.directory, InMemoryPostgres(), disposition_report_path=report_path)

    def test_reimport_clears_record_copy_only_for_proven_accepted_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = export_chroma(self.make_chroma_fixture(root, incomplete=True), root / "export")
            report_path = self.write_disposition_report(artifact, root / "disposition.json")
            export_sha256 = artifact.manifest["source_sha256"]
            store = InMemoryPostgres()

            import_export(artifact.directory, store, disposition_report_path=report_path)
            first = {item["source_row_id"]: item for item in store.migration_dispositions(export_sha256)}
            self.assertTrue(first["1"]["record"])
            self.assertTrue(first["2"]["record"])

            second = import_export(artifact.directory, store, disposition_report_path=report_path)
            self.assertEqual(second["replayed"], 1)
            reimported = {item["source_row_id"]: item for item in store.migration_dispositions(export_sha256)}
            self.assertEqual(reimported["1"]["disposition"], "accept")
            self.assertEqual(reimported["1"]["record"], {})
            self.assertEqual(reimported["2"]["disposition"], "quarantine")
            self.assertEqual(reimported["2"]["record"], first["2"]["record"])
            for key in ("memory_id", "reasons", "evidence", "report_sha256", "policy_version"):
                self.assertEqual(reimported["1"][key], first["1"][key])

            # drawer-1 exists, but not through this row's import operation.
            other_export = "e" * 64
            store.record_migration_disposition(
                export_sha256=other_export, report_sha256="f" * 64, policy_version=2,
                source_row_id="1", memory_id="drawer-1", disposition="accept",
                reasons=[], evidence={}, record={"copy": "unproven"},
            )
            self.assertEqual(store.migration_dispositions(other_export)[0]["record"], {"copy": "unproven"})

            parity = parity_report(artifact.directory, store, disposition_report_path=report_path)
            self.assertTrue(parity["canonical_ok"], parity)

    def test_export_reports_chunk_discrepancy_without_silent_drop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.make_chroma_fixture(root, incomplete=True)
            artifact = export_chroma(source, root / "export")
            codes = {item["code"] for item in artifact.manifest["discrepancies"]}
            self.assertIn("missing_chunk_metadata", codes)
            self.assertEqual(artifact.manifest["record_count"], 2)

    def test_unimportable_record_is_quarantined_instead_of_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.make_chroma_fixture(root)
            connection = sqlite3.connect(source)
            connection.execute("DELETE FROM embedding_metadata WHERE id = 2 AND key = 'chroma:document'")
            connection.commit()
            connection.close()
            artifact = export_chroma(source, root / "export")
            report = migration_disposition_report(artifact.directory)
            dispositions = {item["source_row_id"]: item for item in report["records"]}
            self.assertEqual(dispositions["2"]["disposition"], "quarantine")
            self.assertIn("unimportable_record", dispositions["2"]["reasons"])
            report_path = self.write_disposition_report(artifact, root / "disposition.json")
            result = import_export(
                artifact.directory,
                InMemoryPostgres(),
                disposition_report_path=report_path,
            )
            self.assertEqual(result["skipped"], 0)
            self.assertEqual(result["quarantined"], 1)

    def test_recomputed_content_hash_mismatch_is_quarantined(self) -> None:
        manifest = {"source_sha256": "sealed-source", "record_count": 1}
        records = [
            {
                "source_row_id": "1",
                "memory_id": "drawer-1",
                "content": "verified payload",
                "metadata": {},
                "content_hash": "0" * 64,
            }
        ]
        with patch("mempalace_atrium.migration.load_export", return_value=(manifest, records)):
            report = migration_disposition_report("ignored")
        disposition = report["records"][0]
        self.assertEqual(disposition["disposition"], "quarantine")
        self.assertIn("record_content_hash_mismatch", disposition["reasons"])
        self.assertEqual(report["counts"]["recomputed_hash_mismatches"], 1)

    def test_tampered_records_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = export_chroma(self.make_chroma_fixture(root), root / "export")
            records_path = artifact.directory / "records.jsonl"
            records_path.write_text(records_path.read_text().replace("first imported", "tampered"), encoding="utf-8")
            with self.assertRaises(MigrationError):
                load_export(artifact.directory)

    def test_manifest_path_traversal_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = export_chroma(self.make_chroma_fixture(root), root / "export")
            manifest_path = artifact.directory / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["records_filename"] = "../records.jsonl"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(MigrationError):
                load_export(artifact.directory)

    def test_export_refuses_overwrite_and_live_path_without_explicit_flag(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.make_chroma_fixture(root)
            output = root / "export"
            export_chroma(source, output)
            with self.assertRaises(MigrationError):
                export_chroma(source, output)
        with self.assertRaises(MigrationError):
            export_chroma(Path.home() / ".mempalace" / "palace" / "chroma.sqlite3", "/tmp/never-write-atrium-export")

    def test_disposition_report_quarantines_ambiguous_legacy_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.make_chroma_fixture(root)
            connection = sqlite3.connect(source)
            connection.execute(
                "UPDATE embedding_metadata SET string_value = ? WHERE id = 1 AND key = 'content_hash'",
                (content_hash("the original conversation"),),
            )
            connection.execute("DELETE FROM embedding_metadata WHERE id = 2 AND key = 'content_hash'")
            connection.executemany(
                "INSERT INTO embedding_metadata VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (1, "ingest_mode", "convos", None, None, None),
                    (1, "extract_mode", "exchange", None, None, None),
                    (1, "normalize_version", "2", None, None, None),
                    (1, "id_recipe", "v3", None, None, None),
                ],
            )
            connection.execute("INSERT INTO embeddings VALUES (3, 'segment-1', 'drawer-3', 12, 1002.0)")
            connection.executemany(
                "INSERT INTO embedding_metadata VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (3, "chroma:document", "exceptional record", None, None, None),
                    (3, "source_file", "docs/b.md", None, None, None),
                    (3, "chunk_index", None, 0, None, None),
                    (3, "chunk_total", None, 1, None, None),
                    (3, "content_hash", "b" * 64, None, None, None),
                    (4, "chroma:document", "incomplete record", None, None, None),
                    (4, "source_file", "docs/c.md", None, None, None),
                    (4, "chunk_index", None, 0, None, None),
                    (4, "content_hash", content_hash("incomplete record"), None, None, None),
                ],
            )
            connection.execute("INSERT INTO embeddings VALUES (4, 'segment-1', 'drawer-4', 13, 1003.0)")
            connection.commit()
            connection.close()

            artifact = export_chroma(source, root / "export")
            report = migration_disposition_report(artifact.directory)

            self.assertEqual(report["status"], "blocked_pending_quarantine_review")
            self.assertEqual(report["counts"]["legacy_source_hash_pattern_records"], 1)
            self.assertEqual(report["counts"]["legacy_noncanonical_source_hash_records"], 1)
            self.assertEqual(report["counts"]["legacy_source_hash_review_records"], 0)
            self.assertEqual(report["counts"]["exceptional_hash_mismatch_records"], 1)
            self.assertEqual(report["counts"]["incomplete_metadata_records"], 1)
            self.assertEqual(report["counts"]["quarantine_records"], 2)
            self.assertEqual(report["counts"]["affected_records"], 2)
            self.assertFalse(report["proof"]["source_lineage_proven"])
            self.assertTrue(report["proof"]["legacy_source_hash_is_noncanonical_metadata"])
            self.assertFalse(report["proof"]["source_lineage_evidence_required"])
            dispositions = {item["source_row_id"]: item for item in report["records"]}
            self.assertEqual(dispositions["1"]["disposition"], "accept")
            self.assertIn("legacy_noncanonical_source_hash", dispositions["1"]["reasons"])
            self.assertEqual(dispositions["2"]["disposition"], "accept")
            self.assertEqual(dispositions["3"]["disposition"], "quarantine")
            self.assertEqual(dispositions["4"]["disposition"], "quarantine")

            report_path = self.write_disposition_report(artifact, root / "disposition.json")
            store = InMemoryPostgres()
            imported = import_export(artifact.directory, store, disposition_report_path=report_path)
            self.assertEqual(imported["imported"], 2)
            self.assertEqual(imported["quarantined"], 2)
            self.assertEqual(imported["lineage_review"], 0)
            parity = parity_report(artifact.directory, store, disposition_report_path=report_path)
            self.assertTrue(parity["canonical_ok"], parity)
            self.assertFalse(parity["ok"], parity)
            self.assertTrue(parity["source_discrepancies"], parity)
            self.assertNotIn(
                {"code": "source_content_hash_not_chunk_hash", "source_row_id": "1"},
                parity["source_discrepancies"],
            )
            self.assertEqual(parity["canonical_discrepancies"], [])

    def test_noncanonical_legacy_source_hash_does_not_block_parity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.make_chroma_fixture(root)
            connection = sqlite3.connect(source)
            connection.execute(
                "UPDATE embedding_metadata SET string_value = ? WHERE id = 1 AND key = 'content_hash'",
                (content_hash("the original conversation"),),
            )
            connection.execute("DELETE FROM embedding_metadata WHERE id = 2 AND key = 'content_hash'")
            connection.executemany(
                "INSERT INTO embedding_metadata VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (1, "ingest_mode", "convos", None, None, None),
                    (1, "extract_mode", "exchange", None, None, None),
                    (1, "normalize_version", "2", None, None, None),
                    (1, "id_recipe", "v3", None, None, None),
                ],
            )
            connection.commit()
            connection.close()

            artifact = export_chroma(source, root / "export")
            report = migration_disposition_report(artifact.directory)
            self.assertEqual(report["status"], "accepted_noncanonical_source_metadata")
            self.assertEqual(report["counts"]["affected_records"], 0)
            self.assertEqual(report["counts"]["legacy_noncanonical_source_hash_records"], 1)

            report_path = self.write_disposition_report(artifact, root / "disposition.json")
            store = InMemoryPostgres()
            import_export(artifact.directory, store, disposition_report_path=report_path)
            parity = parity_report(artifact.directory, store, disposition_report_path=report_path)
            self.assertTrue(parity["ok"], parity)

    def test_source_hash_pattern_without_conversation_signature_is_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.make_chroma_fixture(root)
            connection = sqlite3.connect(source)
            connection.execute(
                "UPDATE embedding_metadata SET string_value = ? WHERE id = 1 AND key = 'content_hash'",
                (content_hash("not a verified conversation source"),),
            )
            connection.execute("DELETE FROM embedding_metadata WHERE id = 2 AND key = 'content_hash'")
            connection.commit()
            connection.close()

            artifact = export_chroma(source, root / "export")
            report = migration_disposition_report(artifact.directory)
            self.assertEqual(report["status"], "blocked_pending_quarantine_review")
            self.assertEqual(report["counts"]["legacy_source_hash_pattern_records"], 1)
            self.assertEqual(report["counts"]["legacy_noncanonical_source_hash_records"], 0)
            self.assertEqual(report["counts"]["quarantine_records"], 1)
            self.assertEqual(report["counts"]["legacy_source_hash_review_records"], 0)
            disposition = next(item for item in report["records"] if item["source_row_id"] == "1")
            self.assertEqual(disposition["disposition"], "quarantine")
            self.assertIn("exceptional_source_hash_mismatch", disposition["reasons"])

    def test_conversation_signature_without_legacy_version_markers_is_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self.make_chroma_fixture(root)
            connection = sqlite3.connect(source)
            connection.execute(
                "UPDATE embedding_metadata SET string_value = ? WHERE id = 1 AND key = 'content_hash'",
                (content_hash("an unversioned conversation source"),),
            )
            connection.execute("DELETE FROM embedding_metadata WHERE id = 2 AND key = 'content_hash'")
            connection.executemany(
                "INSERT INTO embedding_metadata VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (1, "ingest_mode", "convos", None, None, None),
                    (1, "extract_mode", "exchange", None, None, None),
                ],
            )
            connection.commit()
            connection.close()

            artifact = export_chroma(source, root / "export")
            report = migration_disposition_report(artifact.directory)
            self.assertEqual(report["counts"]["legacy_noncanonical_source_hash_records"], 0)
            disposition = next(item for item in report["records"] if item["source_row_id"] == "1")
            self.assertEqual(disposition["disposition"], "quarantine")
            self.assertIn("exceptional_source_hash_mismatch", disposition["reasons"])

    def test_disposition_report_hashes_each_record_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = export_chroma(self.make_chroma_fixture(root), root / "export")
            with patch(
                "mempalace_atrium.migration.content_hash",
                wraps=content_hash,
            ) as mocked_hash:
                migration_disposition_report(artifact.directory)
            self.assertEqual(mocked_hash.call_count, artifact.manifest["record_count"])


if __name__ == "__main__":
    unittest.main()
