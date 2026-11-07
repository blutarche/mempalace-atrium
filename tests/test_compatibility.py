from __future__ import annotations

import builtins
import importlib
import sys
import unittest
from unittest.mock import patch

from mempalace_atrium.api import MemoryAPI
from mempalace_atrium.compatibility import (
    COMPATIBILITY_TOOL_NAMES,
    MEMORY_TOOL_NAMES,
)
from mempalace_atrium.errors import QueueFull
from mempalace_atrium.models import SearchHit, SearchResult
from mempalace_atrium.projection import ProjectionManager
from mempalace_atrium.store import InMemoryPostgres


class CompatibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.api = MemoryAPI(InMemoryPostgres(), ProjectionManager())

    def test_tool_list_contains_memory_and_all_live_mempalace_names(self) -> None:
        names = {tool["name"] for tool in self.api.compatibility.tool_specs()}
        self.assertEqual(names, set(MEMORY_TOOL_NAMES) | set(COMPATIBILITY_TOOL_NAMES))
        self.assertEqual(len(COMPATIBILITY_TOOL_NAMES), 45)
        self.assertTrue(all(name.startswith("mempalace_") for name in COMPATIBILITY_TOOL_NAMES))

    def test_search_filters_apply_before_ranking(self) -> None:
        for index in range(30):
            self.api.call_tool(
                "mempalace_add_drawer",
                {
                    "wing": "w",
                    "room": "technical",
                    "content": f"filterterm filterterm filterterm filterterm technical {index}",
                    "source_file": "t.md",
                },
            )
        decision_ids = set()
        for index in range(3):
            added = self.api.call_tool(
                "mempalace_add_drawer",
                {"wing": "w", "room": "decisions", "content": f"filterterm decision {index}", "source_file": "d.md"},
            )
            decision_ids.add(added["drawer_id"])

        searched = self.api.call_tool(
            "mempalace_search", {"query": "filterterm", "room": "decisions", "limit": 5}
        )
        self.assertEqual({hit["drawer_id"] for hit in searched["results"]}, decision_ids)

        by_source = self.api.call_tool(
            "mempalace_search", {"query": "filterterm", "source_file": "d.md", "limit": 5}
        )
        self.assertEqual(by_source["count"], 3)

    def test_search_ranks_curated_above_close_raw_and_mined_hits(self) -> None:
        def hit(memory_id, room, score, **extra):
            return SearchHit(memory_id, 1, f"2026-11-08 {memory_id}", {"room": room, "wing": "w", **extra}, score, 1, "qdrant")

        hits = [
            hit("raw", "technical", 0.80),
            hit("mined", "decisions", 0.79, ingest_mode="convos"),
            hit("curated", "decisions", 0.75),
            hit("far-raw", "technical", 0.99),
        ]
        hits.append(SearchHit("undated", 1, "undated", {"room": "decisions", "wing": "w"}, 0.76, 1, "qdrant"))
        result = SearchResult(hits, 1, 1, "g", 0.0, False, False)
        with patch.object(self.api, "memory_search", return_value=result) as search:
            found = self.api.call_tool("mempalace_search", {"query": "q", "limit": 4})
        self.assertEqual(search.call_args.kwargs["limit"], 100)
        self.assertEqual(
            [h["drawer_id"] for h in found["results"]], ["far-raw", "curated", "undated", "mined"]
        )

    def test_backpressure_returns_retryable_queue_full(self) -> None:
        added = self.api.call_tool("mempalace_add_drawer", {"wing": "w", "room": "r", "content": "c"})
        with patch.object(self.api, "memory_submit", side_effect=QueueFull("projection outbox age limit reached")):
            result = self.api.call_tool("mempalace_delete_drawer", {"drawer_id": added["drawer_id"]})
        self.assertEqual(result["error"]["code"], "QUEUE_FULL")

    def test_memory_search_rejects_unknown_filter_key(self) -> None:
        with self.assertRaises(ValueError):
            self.api.memory_search("x", filters={"metadata_json": "y"})

    def test_unknown_and_unsafe_operations_return_stable_errors(self) -> None:
        unknown = self.api.call_tool("mempalace_execute_sql", {})
        self.assertEqual(unknown["ok"], False)
        self.assertEqual(unknown["error"]["code"], "UNKNOWN_TOOL")
        self.assertEqual(unknown["error"]["tool"], "mempalace_execute_sql")

        unsupported = self.api.call_tool(
            "mempalace_mine",
            {"source": "/tmp/should-not-be-read"},
        )
        self.assertEqual(unsupported["ok"], False)
        self.assertEqual(unsupported["error"]["code"], "UNSUPPORTED_OPERATION")
        self.assertEqual(unsupported["error"]["tool"], "mempalace_mine")

    def test_drawer_write_read_update_delete_dispatches_through_canonical_memory(self) -> None:
        added = self.api.call_tool(
            "mempalace_add_drawer",
            {
                "wing": "project_atrium",
                "room": "compatibility",
                "content": "canonical compatibility content",
                "source_file": "tests/compatibility.md",
                "added_by": "test-agent",
            },
        )
        self.assertTrue(added["success"])
        drawer_id = added["drawer_id"]

        fetched = self.api.call_tool("mempalace_get_drawer", {"drawer_id": drawer_id})
        self.assertEqual(fetched["content"], "canonical compatibility content")
        self.assertEqual(fetched["metadata"]["wing"], "project_atrium")

        listed = self.api.call_tool(
            "mempalace_list_drawers",
            {"wing": "project_atrium", "room": "compatibility"},
        )
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["drawers"][0]["drawer_id"], drawer_id)

        searched = self.api.call_tool(
            "mempalace_search",
            {"query": "canonical compatibility", "limit": 5},
        )
        self.assertEqual(searched["count"], 1)
        self.assertEqual(searched["results"][0]["drawer_id"], drawer_id)

        updated = self.api.call_tool(
            "mempalace_update_drawer",
            {"drawer_id": drawer_id, "content": "updated canonical content"},
        )
        self.assertTrue(updated["success"])
        self.assertEqual(
            self.api.call_tool("mempalace_get_drawer", {"drawer_id": drawer_id})["content"],
            "updated canonical content",
        )

        deleted = self.api.call_tool("mempalace_delete_drawer", {"drawer_id": drawer_id})
        self.assertTrue(deleted["success"])
        self.assertEqual(
            self.api.call_tool("mempalace_list_drawers", {})["total"],
            0,
        )

    def test_coordination_knowledge_graph_and_tunnel_metadata_dispatch(self) -> None:
        event = self.api.call_tool(
            "mempalace_event_append",
            {
                "type": "task.reply",
                "stream": "project/atrium",
                "room": "status",
                "from_agent": "test-agent",
                "body": "compatibility is live",
            },
        )
        self.assertTrue(event["success"])
        event_id = event["event"]["event_id"]
        events = self.api.call_tool("mempalace_event_list", {"stream": "project/atrium"})
        self.assertEqual(events["count"], 1)
        self.assertEqual(events["events"][0]["event_id"], event_id)

        artifact = self.api.call_tool(
            "mempalace_artifact_put",
            {"kind": "note", "content": "exact artifact", "created_by": "test-agent"},
        )
        self.assertTrue(artifact["success"])
        fetched_artifact = self.api.call_tool(
            "mempalace_artifact_get",
            {"artifact_id": artifact["artifact"]["artifact_id"]},
        )
        self.assertEqual(fetched_artifact["artifact"]["content"], "exact artifact")

        triple = self.api.call_tool(
            "mempalace_kg_add",
            {"subject": "Atrium", "predicate": "uses", "object": "PostgreSQL"},
        )
        self.assertTrue(triple["success"])
        facts = self.api.call_tool("mempalace_kg_query", {"entity": "Atrium"})
        self.assertEqual(facts["count"], 1)
        self.assertEqual(facts["facts"][0]["object"], "PostgreSQL")

        tunnel = self.api.call_tool(
            "mempalace_create_tunnel",
            {
                "source_wing": "project_atrium",
                "source_room": "compatibility",
                "target_wing": "project_ops",
                "target_room": "deployment",
                "label": "deployment follows compatibility",
            },
        )
        self.assertTrue(tunnel["success"])
        tunnels = self.api.call_tool("mempalace_list_tunnels", {})
        self.assertEqual(len(tunnels), 1)
        self.assertEqual(
            self.api.call_tool(
                "mempalace_follow_tunnels",
                {"wing": "project_atrium", "room": "compatibility"},
            )[0]["connected_room"],
            "deployment",
        )

    def test_compatibility_module_does_not_import_legacy_palace_storage(self) -> None:
        forbidden = {"chromadb", "sqlite3", "mempalace"}
        original_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.split(".", 1)[0] in forbidden:
                raise AssertionError(f"legacy storage import attempted: {name}")
            return original_import(name, globals, locals, fromlist, level)

        sys.modules.pop("mempalace_atrium.compatibility", None)
        with patch("builtins.__import__", side_effect=guarded_import):
            importlib.import_module("mempalace_atrium.compatibility")


if __name__ == "__main__":
    unittest.main()
