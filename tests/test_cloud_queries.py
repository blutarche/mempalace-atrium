from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from mempalace_atrium.api import MemoryAPI
from mempalace_atrium.projection import ProjectionManager
from mempalace_atrium.postgres import PostgresStore
from mempalace_atrium.store import InMemoryPostgres


class _Cursor:
    def __init__(self, connection):
        self.connection = connection
        self.rows = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, query, args=()):
        self.connection.queries.append((query, args))
        if query.startswith("SELECT COUNT(*)"):
            self.rows = [(1,)]
        elif "COALESCE(metadata_json->'filed_at'" in query:
            self.rows = [("two", "2026-01-03T00:00:00Z", "", 2)]
        else:
            self.rows = [
                ("two", 1, None, "second record", {"wing": "alpha", "room": "b", "source_file": "two.md"}, "hash", False, "op-two", 2, 1.0, "test", None, None)
            ]

    def fetchone(self):
        return self.rows[0]

    def fetchall(self):
        return self.rows


class _Connection:
    def __init__(self):
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self):
        return _Cursor(self)

    def close(self):
        pass


class CloudQueryCompatibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryPostgres()
        self.api = MemoryAPI(self.store, ProjectionManager())
        for memory_id, content, metadata in (
            ("one", "first record", {"wing": "alpha", "room": "a", "source_file": "one.md", "filed_at": "2026-01-02T00:00:00Z"}),
            ("two", "second record", {"wing": "alpha", "room": "b", "source_file": "two.md", "filed_at": "2026-01-03T00:00:00Z"}),
            ("three", "third record", {"wing": "beta", "room": "a", "source_file": "one.md", "filed_at": "2026-01-04T00:00:00Z"}),
        ):
            self.api.memory_submit(
                operation_id=f"op-{memory_id}",
                memory_id=memory_id,
                content=content,
                metadata=metadata,
                principal="test",
                producer="test",
                extractor_version="test",
            )

    def test_status_wings_rooms_and_taxonomy_do_not_fetch_all_records(self) -> None:
        with patch.object(self.store, "current_records", side_effect=AssertionError("full record fetch")):
            status = self.api.call_tool("mempalace_status", {})
            wings = self.api.call_tool("mempalace_list_wings", {})
            rooms = self.api.call_tool("mempalace_list_rooms", {"wing": "alpha"})
            taxonomy = self.api.call_tool("mempalace_get_taxonomy", {})

        self.assertEqual(status["total_drawers"], 3)
        self.assertEqual(status["wings"], {"alpha": 2, "beta": 1})
        self.assertEqual(wings["wings"], status["wings"])
        self.assertEqual(rooms, {"wing": "alpha", "rooms": {"a": 1, "b": 1}})
        self.assertEqual(taxonomy["taxonomy"], {"alpha": {"a": 1, "b": 1}, "beta": {"a": 1}})

    def test_drawer_list_filters_counts_orders_and_paginates_without_full_fetch(self) -> None:
        with patch.object(self.store, "current_records", side_effect=AssertionError("full record fetch")):
            result = self.api.call_tool(
                "mempalace_list_drawers",
                {"wing": "alpha", "since": "2026-01-03", "source_file": "two.md", "limit": 1},
            )

        self.assertEqual(result["total"], 1)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["drawers"][0]["drawer_id"], "two")
        self.assertEqual(result["drawers"][0]["content"], "second record")

    def test_exact_content_duplicate_check_does_not_fetch_all_records(self) -> None:
        with patch.object(self.store, "current_records", side_effect=AssertionError("full record fetch")):
            result = self.api.call_tool(
                "mempalace_add_drawer",
                {"wing": "other", "room": "room", "content": "second record"},
            )

        self.assertEqual(result, {"success": True, "reason": "already_exists", "drawer_id": "two"})

    def test_auxiliary_memory_reads_do_not_fetch_the_corpus(self) -> None:
        self.api.call_tool("mempalace_diary_write", {"agent_name": "tester", "entry": "recent diary"})
        with patch.object(self.store, "current_records", side_effect=AssertionError("full record fetch")):
            duplicate = self.api.call_tool("mempalace_check_duplicate", {"content": "second record"})
            diary = self.api.call_tool("mempalace_diary_read", {"agent_name": "TESTER", "last_n": 1})
            source = self.api.call_tool("mempalace_delete_by_source", {"source_file": "one.md"})
            reconnected = self.api.call_tool("mempalace_reconnect", {})
            graph = self.api.call_tool("mempalace_graph_stats", {})
        self.assertTrue(duplicate["is_duplicate"])
        self.assertEqual(diary["entries"][0]["content"], "recent diary")
        self.assertEqual(source["match_count"], 2)
        self.assertEqual(reconnected["drawers"], 4)
        self.assertNotIn("error", graph)

    def test_postgres_drawer_query_filters_and_pages_in_sql(self) -> None:
        connection = _Connection()
        store = PostgresStore(connection_factory=lambda: connection)
        records, total = store.compatibility_list_records(
            wing="alpha",
            source_file="two.md",
            limit=3,
            offset=4,
        )

        self.assertEqual((len(records), total), (1, 1))
        self.assertEqual(records[0].memory_id, "two")
        page_query, page_args = connection.queries[-1]
        self.assertIn("metadata_json->'wing' = to_jsonb(%s::text)", page_query)
        self.assertIn("metadata_json->'source_file' = to_jsonb(%s::text)", page_query)
        self.assertIn("ORDER BY canonical_sequence DESC, memory_id DESC LIMIT %s OFFSET %s", page_query)
        self.assertEqual(page_args[-2:], (3, 4))

    def test_date_filter_fetches_content_only_for_the_selected_page(self) -> None:
        connection = _Connection()
        store = PostgresStore(connection_factory=lambda: connection)
        records, total = store.compatibility_list_records(
            since=datetime(2026, 1, 1, tzinfo=timezone.utc), limit=1,
        )
        self.assertEqual((len(records), total), (1, 1))
        selector, _args = connection.queries[-2]
        self.assertNotIn("content,", selector)
        self.assertNotIn("metadata_json,", selector)
        _query, page_args = connection.queries[-1]
        self.assertEqual(page_args, (["two"], ["two"]))


if __name__ == "__main__":
    unittest.main()
