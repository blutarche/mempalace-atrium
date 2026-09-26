from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import date, datetime, timezone
from typing import Any, Mapping

from .errors import MemoryNotFound
from .hashing import canonical_json, content_hash


MEMORY_TOOL_NAMES = (
    "memory_submit",
    "memory_submit_batch",
    "memory_operation",
    "memory_get",
    "memory_search",
    "memory_health",
    "memory_service_identity",
)

# This is the live MemPalace MCP tool surface.  Keep this list explicit: a
# generic "call whatever method exists" bridge would make an unsafe operation
# reachable and would let the two MCP surfaces drift silently.
COMPATIBILITY_TOOL_NAMES = (
    "mempalace_status",
    "mempalace_list_wings",
    "mempalace_list_rooms",
    "mempalace_get_taxonomy",
    "mempalace_get_aaak_spec",
    "mempalace_kg_query",
    "mempalace_kg_add",
    "mempalace_kg_invalidate",
    "mempalace_kg_supersede",
    "mempalace_kg_timeline",
    "mempalace_kg_stats",
    "mempalace_traverse",
    "mempalace_find_tunnels",
    "mempalace_graph_stats",
    "mempalace_mesh_peers",
    "mempalace_create_tunnel",
    "mempalace_list_tunnels",
    "mempalace_delete_tunnel",
    "mempalace_list_hallways",
    "mempalace_delete_hallway",
    "mempalace_follow_tunnels",
    "mempalace_search",
    "mempalace_check_duplicate",
    "mempalace_add_drawer",
    "mempalace_checkpoint",
    "mempalace_delete_drawer",
    "mempalace_mine",
    "mempalace_delete_by_source",
    "mempalace_sync",
    "mempalace_get_drawer",
    "mempalace_list_drawers",
    "mempalace_update_drawer",
    "mempalace_diary_write",
    "mempalace_diary_read",
    "mempalace_hook_settings",
    "mempalace_memories_filed_away",
    "mempalace_reconnect",
    "mempalace_event_append",
    "mempalace_task_create",
    "mempalace_event_list",
    "mempalace_event_wait",
    "mempalace_event_ack",
    "mempalace_artifact_put",
    "mempalace_artifact_get",
    "mempalace_patch_submit",
)


class CompatibilityCallError(ValueError):
    """A stable, client-facing compatibility error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _schema(
    properties: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    required: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": dict(properties or {}),
        "required": list(required),
        "additionalProperties": True,
    }


def _string(description: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {"type": "string"}
    if description:
        result["description"] = description
    return result


def _integer(description: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {"type": "integer"}
    if description:
        result["description"] = description
    return result


_MEMORY_TOOL_SPECS = [
    {
        "name": "memory_submit",
        "description": "Durably submit one canonical memory mutation",
        "inputSchema": _schema(),
    },
    {
        "name": "memory_submit_batch",
        "description": "Durably submit a bounded batch of canonical memory mutations",
        "inputSchema": _schema(),
    },
    {
        "name": "memory_operation",
        "description": "Resolve a canonical mutation by operation ID",
        "inputSchema": _schema(),
    },
    {
        "name": "memory_get",
        "description": "Read canonical memory content",
        "inputSchema": _schema(),
    },
    {
        "name": "memory_search",
        "description": "Search canonical memory with freshness status",
        "inputSchema": _schema(),
    },
    {
        "name": "memory_health",
        "description": "Read canonical and projection health",
        "inputSchema": _schema(),
    },
    {
        "name": "memory_service_identity",
        "description": "Read authenticated configured and observed service identity",
        "inputSchema": _schema(),
    },
]


_COMPATIBILITY_DESCRIPTIONS = {
    "mempalace_status": "PostgreSQL canonical palace overview",
    "mempalace_list_wings": "List wings with canonical drawer counts",
    "mempalace_list_rooms": "List rooms within a wing",
    "mempalace_get_taxonomy": "Return the canonical wing to room taxonomy",
    "mempalace_get_aaak_spec": "Return the AAAK compatibility specification",
    "mempalace_kg_query": "Query temporal knowledge-graph facts",
    "mempalace_kg_add": "Add a temporal knowledge-graph fact",
    "mempalace_kg_invalidate": "End an open knowledge-graph fact",
    "mempalace_kg_supersede": "Replace a knowledge-graph fact at one boundary",
    "mempalace_kg_timeline": "List knowledge-graph facts chronologically",
    "mempalace_kg_stats": "Return knowledge-graph counts",
    "mempalace_traverse": "Traverse rooms connected by shared wings",
    "mempalace_find_tunnels": "Find rooms shared by two wings",
    "mempalace_graph_stats": "Return graph connectivity statistics",
    "mempalace_mesh_peers": "Return the local replacement mesh snapshot",
    "mempalace_create_tunnel": "Create a PostgreSQL-backed cross-wing tunnel",
    "mempalace_list_tunnels": "List PostgreSQL-backed cross-wing tunnels",
    "mempalace_delete_tunnel": "Delete a cross-wing tunnel",
    "mempalace_list_hallways": "List PostgreSQL-backed hallway metadata",
    "mempalace_delete_hallway": "Delete a hallway metadata record",
    "mempalace_follow_tunnels": "Follow cross-wing tunnels from a room",
    "mempalace_search": "Search canonical memory with compatibility filters",
    "mempalace_check_duplicate": "Check canonical content for an exact duplicate",
    "mempalace_add_drawer": "File verbatim content as canonical memory",
    "mempalace_checkpoint": "File a batch of canonical memories and an optional diary entry",
    "mempalace_delete_drawer": "Tombstone one canonical drawer",
    "mempalace_mine": "Directory mining is not enabled by the replacement",
    "mempalace_delete_by_source": "Preview or tombstone canonical drawers by source",
    "mempalace_sync": "Filesystem synchronization is not enabled by the replacement",
    "mempalace_get_drawer": "Fetch one canonical drawer",
    "mempalace_list_drawers": "List canonical drawers with pagination",
    "mempalace_update_drawer": "Append a canonical revision for one drawer",
    "mempalace_diary_write": "Append a canonical diary drawer",
    "mempalace_diary_read": "Read canonical diary drawers",
    "mempalace_hook_settings": "Read or update replacement-local hook settings",
    "mempalace_memories_filed_away": "Read the replacement checkpoint acknowledgement",
    "mempalace_reconnect": "Refresh the stateless replacement view",
    "mempalace_event_append": "Append an immutable coordination event",
    "mempalace_task_create": "Create a coordination task.request event",
    "mempalace_event_list": "List coordination events with filters",
    "mempalace_event_wait": "Read matching coordination events without legacy storage",
    "mempalace_event_ack": "Append an acknowledgement coordination event",
    "mempalace_artifact_put": "Store exact coordination artifact content",
    "mempalace_artifact_get": "Fetch exact coordination artifact content",
    "mempalace_patch_submit": "Store a patch artifact and patch.ready event",
}


_COMPATIBILITY_PROPERTIES: dict[str, dict[str, Mapping[str, Any]]] = {
    "mempalace_list_rooms": {"wing": _string("Optional wing filter")},
    "mempalace_kg_query": {"entity": _string(), "as_of": _string(), "direction": _string()},
    "mempalace_kg_add": {
        "subject": _string(), "predicate": _string(), "object": _string(),
        "valid_from": _string(), "valid_to": _string(), "source_closet": _string(),
        "source_file": _string(), "source_drawer_id": _string(),
    },
    "mempalace_kg_invalidate": {
        "subject": _string(), "predicate": _string(), "object": _string(), "ended": _string(),
    },
    "mempalace_kg_supersede": {
        "subject": _string(), "predicate": _string(), "old_object": _string(),
        "new_object": _string(), "at": _string(),
    },
    "mempalace_kg_timeline": {"entity": _string()},
    "mempalace_traverse": {"start_room": _string(), "max_hops": _integer()},
    "mempalace_find_tunnels": {"wing_a": _string(), "wing_b": _string()},
    "mempalace_create_tunnel": {
        "source_wing": _string(), "source_room": _string(), "target_wing": _string(),
        "target_room": _string(), "label": _string(), "source_drawer_id": _string(),
        "target_drawer_id": _string(),
    },
    "mempalace_list_tunnels": {"wing": _string()},
    "mempalace_delete_tunnel": {"tunnel_id": _string()},
    "mempalace_list_hallways": {"wing": _string()},
    "mempalace_delete_hallway": {"hallway_id": _string()},
    "mempalace_follow_tunnels": {"wing": _string(), "room": _string()},
    "mempalace_search": {
        "query": _string(), "limit": _integer(), "wing": _string(), "room": _string(),
        "source_file": _string(), "since": _string(), "before": _string(),
        "max_distance": {"type": "number"}, "min_similarity": {"type": "number"},
        "candidate_strategy": _string(), "cli_compatible": {"type": "boolean"},
        "context": _string(),
    },
    "mempalace_check_duplicate": {"content": _string(), "threshold": {"type": "number"}},
    "mempalace_add_drawer": {
        "wing": _string(), "room": _string(), "content": _string(),
        "source_file": _string(), "added_by": _string(),
    },
    "mempalace_checkpoint": {"items": {"type": "array"}, "diary": {"type": "object"}, "dedup_threshold": {"type": "number"}, "added_by": _string()},
    "mempalace_delete_drawer": {"drawer_id": _string()},
    "mempalace_mine": {"source": _string(), "mode": _string(), "wing": _string(), "dry_run": {"type": "boolean"}},
    "mempalace_delete_by_source": {"source_file": _string(), "dry_run": {"type": "boolean"}},
    "mempalace_sync": {"project_dir": _string(), "wing": _string(), "apply": {"type": "boolean"}},
    "mempalace_get_drawer": {"drawer_id": _string()},
    "mempalace_list_drawers": {
        "wing": _string(), "room": _string(), "since": _string(), "before": _string(),
        "limit": _integer(), "offset": _integer(),
    },
    "mempalace_update_drawer": {"drawer_id": _string(), "content": _string(), "wing": _string(), "room": _string()},
    "mempalace_diary_write": {"agent_name": _string(), "entry": _string(), "content": _string(), "topic": _string(), "wing": _string()},
    "mempalace_diary_read": {"agent_name": _string(), "last_n": _integer(), "wing": _string()},
    "mempalace_hook_settings": {"silent_save": {"type": "boolean"}, "desktop_toast": {"type": "boolean"}},
    "mempalace_event_append": {
        "type": _string(), "stream": _string(), "room": _string(), "topic": _string(),
        "from_agent": _string(), "to_agent": _string(), "correlation_id": _string(),
        "branch": _string(), "base_commit": _string(), "status": _string(),
        "body": _string(), "metadata": {"type": "object"}, "artifact_ids": {"type": "array"},
    },
    "mempalace_task_create": {
        "project": _string(), "from_agent": _string(), "to_agent": _string(), "goal": _string(),
        "branch": _string(), "base_commit": _string(), "done": _string(),
    },
    "mempalace_event_list": {
        "stream": _string(), "room": _string(), "topic": _string(), "type": _string(),
        "to_agent": _string(), "from_agent": _string(), "correlation_id": _string(),
        "status": _string(), "since_event_id": _string(), "before_event_id": _string(),
        "since_created_at": _string(), "limit": _integer(), "order": _string(), "preview": {"type": "boolean"},
    },
    "mempalace_event_wait": {
        "stream": _string(), "room": _string(), "topic": _string(), "type": _string(),
        "to_agent": _string(), "from_agent": _string(), "correlation_id": _string(),
        "status": _string(), "since_event_id": _string(), "since_created_at": _string(),
        "timeout_ms": _integer(), "limit": _integer(),
    },
    "mempalace_event_ack": {"event_id": _string(), "from_agent": _string(), "status": _string(), "body": _string(), "topic": _string()},
    "mempalace_artifact_put": {"kind": _string(), "content": _string(), "created_by": _string(), "metadata": {"type": "object"}},
    "mempalace_artifact_get": {"artifact_id": _string()},
    "mempalace_patch_submit": {
        "content": _string(), "from_agent": _string(), "stream": _string(), "room": _string(),
        "topic": _string(), "to_agent": _string(), "correlation_id": _string(),
        "branch": _string(), "base_commit": _string(), "body": _string(), "metadata": {"type": "object"},
    },
}

_COMPATIBILITY_REQUIRED: dict[str, tuple[str, ...]] = {
    "mempalace_list_rooms": (),
    "mempalace_kg_query": ("entity",),
    "mempalace_kg_add": ("subject", "predicate", "object"),
    "mempalace_kg_invalidate": ("subject", "predicate", "object"),
    "mempalace_kg_supersede": ("subject", "predicate", "old_object", "new_object"),
    "mempalace_traverse": ("start_room",),
    "mempalace_follow_tunnels": ("wing", "room"),
    "mempalace_check_duplicate": ("content",),
    "mempalace_add_drawer": ("wing", "room", "content"),
    "mempalace_delete_drawer": ("drawer_id",),
    "mempalace_delete_by_source": ("source_file",),
    "mempalace_get_drawer": ("drawer_id",),
    "mempalace_update_drawer": ("drawer_id",),
    "mempalace_diary_write": ("agent_name",),
    "mempalace_diary_read": ("agent_name",),
    "mempalace_create_tunnel": ("source_wing", "source_room", "target_wing", "target_room"),
    "mempalace_event_append": ("type", "stream", "room", "from_agent"),
    "mempalace_task_create": ("project", "from_agent", "to_agent", "goal", "branch", "base_commit", "done"),
    "mempalace_event_ack": ("event_id", "from_agent"),
    "mempalace_artifact_put": ("kind", "content", "created_by"),
    "mempalace_artifact_get": ("artifact_id",),
    "mempalace_patch_submit": ("content", "from_agent", "stream"),
}


def compatibility_tool_specs() -> list[dict[str, Any]]:
    """Return MCP tool definitions for the exact 45 legacy names."""
    specs = []
    for name in COMPATIBILITY_TOOL_NAMES:
        specs.append(
            {
                "name": name,
                "description": _COMPATIBILITY_DESCRIPTIONS[name],
                "inputSchema": _schema(
                    _COMPATIBILITY_PROPERTIES.get(name),
                    required=_COMPATIBILITY_REQUIRED.get(name, ()),
                ),
            }
        )
    return specs


def all_tool_specs() -> list[dict[str, Any]]:
    return copy.deepcopy(_MEMORY_TOOL_SPECS + compatibility_tool_specs())


class InMemoryCompatibilityMetadataStore:
    """Test-only coordination metadata store with PostgreSQL-like semantics."""

    def __init__(self, *, clock: Any | None = None) -> None:
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._sequence = 0
        self._records: dict[tuple[str, str], dict[str, Any]] = {}

    def put(self, record_type: str, record_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        now = float(self._clock())
        key = (record_type, record_id)
        with self._lock:
            previous = self._records.get(key)
            if previous is None:
                self._sequence += 1
                sequence = self._sequence
                created_at = now
            else:
                sequence = previous["sequence"]
                created_at = previous["created_at"]
            record = {
                "record_type": record_type,
                "record_id": record_id,
                "sequence": sequence,
                "created_at": created_at,
                "updated_at": now,
                "payload": copy.deepcopy(dict(payload)),
            }
            self._records[key] = record
            return copy.deepcopy(record)

    def get(self, record_type: str, record_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._records.get((record_type, record_id))
            return None if record is None else copy.deepcopy(record)

    def list(self, record_type: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            records = [
                record
                for record in self._records.values()
                if record_type is None or record["record_type"] == record_type
            ]
            return copy.deepcopy(sorted(records, key=lambda item: (item["sequence"], item["record_id"])))

    def delete(self, record_type: str, record_id: str) -> bool:
        with self._lock:
            return self._records.pop((record_type, record_id), None) is not None


class PostgresCompatibilityMetadataStore:
    """Small PostgreSQL metadata repository for compatibility/coordination data.

    Memory content and revisions never use this table: they stay in the
    canonical ``memory_*`` tables.  This repository is only for graph, diary,
    event, artifact, and compatibility bookkeeping records.
    """

    def __init__(self, postgres_store: Any) -> None:
        self.postgres_store = postgres_store

    def _connect(self) -> Any:
        return self.postgres_store._connect()

    @staticmethod
    def _decode(value: Any) -> Any:
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    @classmethod
    def _record(cls, row: Any) -> dict[str, Any]:
        return {
            "record_type": row[0],
            "record_id": row[1],
            "sequence": int(row[2]),
            "created_at": _epoch(row[3]),
            "updated_at": _epoch(row[4]),
            "payload": cls._decode(row[5]),
        }

    def put(self, record_type: str, record_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO mempalace_compatibility_records
                            (record_type, record_id, payload_json)
                        VALUES (%s, %s, %s::jsonb)
                        ON CONFLICT (record_type, record_id) DO UPDATE SET
                            payload_json = EXCLUDED.payload_json,
                            updated_at = now()
                        RETURNING record_type, record_id, record_sequence,
                                  created_at, updated_at, payload_json
                        """,
                        (record_type, record_id, json.dumps(dict(payload), ensure_ascii=False)),
                    )
                    return self._record(cur.fetchone())
        finally:
            conn.close()

    def get(self, record_type: str, record_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT record_type, record_id, record_sequence,
                               created_at, updated_at, payload_json
                        FROM mempalace_compatibility_records
                        WHERE record_type = %s AND record_id = %s
                        """,
                        (record_type, record_id),
                    )
                    row = cur.fetchone()
                    return None if row is None else self._record(row)
        finally:
            conn.close()

    def list(self, record_type: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    if record_type is None:
                        cur.execute(
                            """
                            SELECT record_type, record_id, record_sequence,
                                   created_at, updated_at, payload_json
                            FROM mempalace_compatibility_records
                            ORDER BY record_sequence, record_id
                            """
                        )
                    else:
                        cur.execute(
                            """
                            SELECT record_type, record_id, record_sequence,
                                   created_at, updated_at, payload_json
                            FROM mempalace_compatibility_records
                            WHERE record_type = %s
                            ORDER BY record_sequence, record_id
                            """,
                            (record_type,),
                        )
                    return [self._record(row) for row in cur.fetchall()]
        finally:
            conn.close()

    def delete(self, record_type: str, record_id: str) -> bool:
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM mempalace_compatibility_records WHERE record_type = %s AND record_id = %s",
                        (record_type, record_id),
                    )
                    return cur.rowcount == 1
        finally:
            conn.close()


def _epoch(value: Any) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    return float(value)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _copy_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    payload = copy.deepcopy(dict(record.get("payload") or {}))
    payload.setdefault("_record_id", record.get("record_id"))
    payload.setdefault("_record_type", record.get("record_type"))
    payload.setdefault("_sequence", record.get("sequence"))
    return payload


def _require_text(arguments: Mapping[str, Any], name: str, *, optional: bool = False) -> str | None:
    value = arguments.get(name)
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise CompatibilityCallError("INVALID_ARGUMENT", f"{name} must be a non-empty string")
    return value.strip()


def _optional_text(arguments: Mapping[str, Any], name: str) -> str | None:
    value = arguments.get(name)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise CompatibilityCallError("INVALID_ARGUMENT", f"{name} must be a string")
    return value.strip()


def _bounded_int(value: Any, name: str, *, default: int, low: int, high: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise CompatibilityCallError("INVALID_ARGUMENT", f"{name} must be an integer")
    try:
        integer = int(value)
    except (TypeError, ValueError) as exc:
        raise CompatibilityCallError("INVALID_ARGUMENT", f"{name} must be an integer") from exc
    return max(low, min(integer, high))


def _parse_time(value: Any, name: str) -> datetime | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise CompatibilityCallError("INVALID_ARGUMENT", f"{name} must be an ISO date or datetime")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CompatibilityCallError("INVALID_ARGUMENT", f"{name} must be an ISO date or datetime") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _filed_at_matches(value: Any, since: datetime | None, before: datetime | None) -> bool:
    if since is None and before is None:
        return True
    try:
        parsed = _parse_time(value, "filed_at") if value else None
    except CompatibilityCallError:
        return False
    if parsed is None:
        return False
    return (since is None or parsed >= since) and (before is None or parsed < before)


def _temporal_key(value: str | None, *, end: bool = False) -> str | None:
    if value is None:
        return None
    if len(value) == 10 and value[4] == "-" and value[7] == "-":
        return f"{value}T23:59:59Z" if end else f"{value}T00:00:00Z"
    return value


def _valid_at(payload: Mapping[str, Any], as_of: str | None) -> bool:
    if as_of is None:
        return True
    point = _temporal_key(as_of)
    if point is None:
        return False
    start = _temporal_key(payload.get("valid_from"))
    finish = _temporal_key(payload.get("valid_to"), end=True)
    return (start is None or start <= point) and (finish is None or finish > point)


class MCPCompatibilityAdapter:
    """Explicit adapter for the legacy 45-tool MemPalace MCP contract.

    Canonical memory writes call :class:`MemoryAPI`; all non-memory state is
    written to a separate PostgreSQL metadata table (or its test-only in-memory
    double).  There is no dynamic dispatch, Chroma import, SQLite access, or
    filesystem palace fallback in this module.
    """

    def __init__(
        self,
        api: Any,
        *,
        metadata_store: Any | None = None,
        replica_id: str = "atrium-local",
        clock: Any | None = None,
    ) -> None:
        self.api = api
        self.store = api.store
        self._clock = clock or time.time
        if metadata_store is not None:
            self.metadata = metadata_store
        elif hasattr(self.store, "_connect") and hasattr(self.store, "dsn"):
            self.metadata = PostgresCompatibilityMetadataStore(self.store)
        else:
            self.metadata = InMemoryCompatibilityMetadataStore(clock=self._clock)
        self.replica_id = replica_id
        self._handlers = {
            "mempalace_status": self._status,
            "mempalace_list_wings": self._list_wings,
            "mempalace_list_rooms": self._list_rooms,
            "mempalace_get_taxonomy": self._get_taxonomy,
            "mempalace_get_aaak_spec": self._get_aaak_spec,
            "mempalace_kg_query": self._kg_query,
            "mempalace_kg_add": self._kg_add,
            "mempalace_kg_invalidate": self._kg_invalidate,
            "mempalace_kg_supersede": self._kg_supersede,
            "mempalace_kg_timeline": self._kg_timeline,
            "mempalace_kg_stats": self._kg_stats,
            "mempalace_traverse": self._traverse,
            "mempalace_find_tunnels": self._find_tunnels,
            "mempalace_graph_stats": self._graph_stats,
            "mempalace_mesh_peers": self._mesh_peers,
            "mempalace_create_tunnel": self._create_tunnel,
            "mempalace_list_tunnels": self._list_tunnels,
            "mempalace_delete_tunnel": self._delete_tunnel,
            "mempalace_list_hallways": self._list_hallways,
            "mempalace_delete_hallway": self._delete_hallway,
            "mempalace_follow_tunnels": self._follow_tunnels,
            "mempalace_search": self._search,
            "mempalace_check_duplicate": self._check_duplicate,
            "mempalace_add_drawer": self._add_drawer,
            "mempalace_checkpoint": self._checkpoint,
            "mempalace_delete_drawer": self._delete_drawer,
            "mempalace_mine": self._mine,
            "mempalace_delete_by_source": self._delete_by_source,
            "mempalace_sync": self._sync,
            "mempalace_get_drawer": self._get_drawer,
            "mempalace_list_drawers": self._list_drawers,
            "mempalace_update_drawer": self._update_drawer,
            "mempalace_diary_write": self._diary_write,
            "mempalace_diary_read": self._diary_read,
            "mempalace_hook_settings": self._hook_settings,
            "mempalace_memories_filed_away": self._memories_filed_away,
            "mempalace_reconnect": self._reconnect,
            "mempalace_event_append": self._event_append,
            "mempalace_task_create": self._task_create,
            "mempalace_event_list": self._event_list,
            "mempalace_event_wait": self._event_wait,
            "mempalace_event_ack": self._event_ack,
            "mempalace_artifact_put": self._artifact_put,
            "mempalace_artifact_get": self._artifact_get,
            "mempalace_patch_submit": self._patch_submit,
        }

    def tool_specs(self) -> list[dict[str, Any]]:
        return all_tool_specs()

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch only an explicitly registered compatibility name."""
        if name not in self._handlers and name not in MEMORY_TOOL_NAMES:
            return self._error("UNKNOWN_TOOL", "tool is not part of the compatibility surface", name)
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            return self._error("INVALID_ARGUMENT", "tool arguments must be an object", name)
        try:
            if name in MEMORY_TOOL_NAMES:
                result = getattr(self.api, name)(**dict(arguments))
            else:
                result = self._handlers[name](dict(arguments))
            return _jsonable(result)
        except CompatibilityCallError as exc:
            return self._error(exc.code, exc.message, name)
        except MemoryNotFound:
            return self._error("NOT_FOUND", "requested canonical record was not found", name)
        except (KeyError, TypeError, ValueError) as exc:
            # Argument errors never expose SQL, endpoints, or source content.
            return self._error("INVALID_ARGUMENT", str(exc), name)
        except Exception:
            return self._error("INTERNAL_ERROR", "compatibility operation failed", name)

    @staticmethod
    def _error(code: str, message: str, tool: str) -> dict[str, Any]:
        return {
            "ok": False,
            "success": False,
            "error": {"code": code, "message": message, "tool": tool},
        }

    def _records(self, *, include_tombstones: bool = False) -> list[Any]:
        records = list(self.store.current_records())
        if include_tombstones:
            return records
        return [record for record in records if not record.tombstone]

    @staticmethod
    def _drawer_payload(record: Any, *, preview: bool = False) -> dict[str, Any]:
        metadata = dict(record.metadata)
        content = record.content
        if preview and len(content) > 200:
            content = content[:200] + "..."
        return {
            "drawer_id": record.memory_id,
            "content": content,
            "wing": metadata.get("wing", ""),
            "room": metadata.get("room", ""),
            "metadata": metadata,
            "revision": record.revision,
            "canonical_sequence": record.canonical_sequence,
            "content_hash": record.content_hash,
            "tombstone": record.tombstone,
        }

    def _status(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        records = self._records()
        wings: dict[str, int] = defaultdict(int)
        rooms: dict[str, int] = defaultdict(int)
        for record in records:
            metadata = dict(record.metadata)
            wings[str(metadata.get("wing") or "unknown")] += 1
            rooms[str(metadata.get("room") or "unknown")] += 1
        health = self.api.memory_health()
        return {
            "total_drawers": len(records),
            "wings": dict(sorted(wings.items())),
            "rooms": dict(sorted(rooms.items())),
            "protocol": "mempalace-atrium-postgresql-compat-v1",
            "backend": "postgresql",
            "canonical_head_seq": health["canonical_head_seq"],
            "indexed_through_seq": health["indexed_through_seq"],
            "serving_generation_id": health["serving_generation_id"],
        }

    def _list_wings(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {"wings": self._status({})["wings"]}

    def _list_rooms(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        wing = _optional_text(arguments, "wing")
        rooms: dict[str, int] = defaultdict(int)
        for record in self._records():
            metadata = dict(record.metadata)
            if wing and metadata.get("wing") != wing:
                continue
            rooms[str(metadata.get("room") or "unknown")] += 1
        return {"wing": wing or "all", "rooms": dict(sorted(rooms.items()))}

    def _get_taxonomy(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        taxonomy: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for record in self._records():
            metadata = dict(record.metadata)
            wing = str(metadata.get("wing") or "unknown")
            room = str(metadata.get("room") or "unknown")
            taxonomy[wing][room] += 1
        return {"taxonomy": {wing: dict(sorted(rooms.items())) for wing, rooms in sorted(taxonomy.items())}}

    def _filtered_records(self, arguments: Mapping[str, Any]) -> list[Any]:
        wing = _optional_text(arguments, "wing")
        room = _optional_text(arguments, "room")
        since = _parse_time(arguments.get("since"), "since")
        before = _parse_time(arguments.get("before"), "before")
        if since is not None and before is not None and since >= before:
            raise CompatibilityCallError("INVALID_ARGUMENT", "since must be earlier than before")
        result = []
        for record in self._records():
            metadata = dict(record.metadata)
            if wing and metadata.get("wing") != wing:
                continue
            if room and metadata.get("room") != room:
                continue
            if not _filed_at_matches(metadata.get("filed_at"), since, before):
                continue
            source_file = _optional_text(arguments, "source_file")
            if source_file and metadata.get("source_file") != source_file:
                continue
            result.append(record)
        return result

    def _list_drawers(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        limit = _bounded_int(arguments.get("limit"), "limit", default=20, low=1, high=100)
        offset = _bounded_int(arguments.get("offset"), "offset", default=0, low=0, high=10**9)
        records = self._filtered_records(arguments)
        records.sort(key=lambda item: (item.canonical_sequence, item.memory_id), reverse=True)
        page = records[offset : offset + limit]
        return {
            "drawers": [self._drawer_payload(record, preview=True) for record in page],
            "total": len(records),
            "count": len(page),
            "offset": offset,
            "limit": limit,
        }

    def _get_drawer(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        drawer_id = _require_text(arguments, "drawer_id")
        record = self.store.get_memory(drawer_id)
        if record.tombstone:
            raise MemoryNotFound(drawer_id)
        return self._drawer_payload(record)

    def _search(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        query = _require_text(arguments, "query")
        assert query is not None
        if len(query) > 250:
            raise CompatibilityCallError("INVALID_ARGUMENT", "query cannot exceed 250 characters")
        limit = _bounded_int(arguments.get("limit"), "limit", default=5, low=1, high=100)
        result = self.api.memory_search(query, limit=limit)
        wing = _optional_text(arguments, "wing")
        room = _optional_text(arguments, "room")
        source_file = _optional_text(arguments, "source_file")
        since = _parse_time(arguments.get("since"), "since")
        before = _parse_time(arguments.get("before"), "before")
        if since is not None and before is not None and since >= before:
            raise CompatibilityCallError("INVALID_ARGUMENT", "since must be earlier than before")
        hits = []
        for hit in result.hits:
            metadata = dict(hit.metadata)
            if wing and metadata.get("wing") != wing:
                continue
            if room and metadata.get("room") != room:
                continue
            if source_file and metadata.get("source_file") != source_file:
                continue
            if not _filed_at_matches(metadata.get("filed_at"), since, before):
                continue
            hits.append(
                {
                    "drawer_id": hit.memory_id,
                    "content": hit.content,
                    "wing": metadata.get("wing", ""),
                    "room": metadata.get("room", ""),
                    "metadata": metadata,
                    "score": hit.score,
                    "similarity": hit.score,
                    "revision": hit.revision,
                    "canonical_sequence": hit.canonical_sequence,
                    "source": hit.source,
                }
            )
        hits = hits[:limit]
        return {
            "query": query,
            "results": hits,
            "count": len(hits),
            "canonical_head_seq": result.canonical_head_seq,
            "indexed_through_seq": result.indexed_through_seq,
            "serving_generation_id": result.serving_generation_id,
            "freshness_status": result.freshness_status,
            "degraded": result.degraded,
            "fallback_used": result.fallback_used,
            "error_code": result.error_code,
        }

    def _check_duplicate(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        content = arguments.get("content")
        if not isinstance(content, str):
            raise CompatibilityCallError("INVALID_ARGUMENT", "content must be a string")
        threshold = arguments.get("threshold", 0.9)
        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as exc:
            raise CompatibilityCallError("INVALID_ARGUMENT", "threshold must be a number") from exc
        if not 0 <= threshold <= 1:
            raise CompatibilityCallError("INVALID_ARGUMENT", "threshold must be between 0 and 1")
        digest = content_hash(content)
        matches = []
        for record in self._records():
            if record.content_hash != digest:
                continue
            metadata = dict(record.metadata)
            matches.append(
                {
                    "id": record.memory_id,
                    "drawer_id": record.memory_id,
                    "wing": metadata.get("wing", "?"),
                    "room": metadata.get("room", "?"),
                    "similarity": 1.0,
                    "content": record.content[:200] + ("..." if len(record.content) > 200 else ""),
                }
            )
        return {"is_duplicate": bool(matches), "matches": matches, "mode": "canonical_exact"}

    @staticmethod
    def _drawer_ids(wing: str, room: str, content: str) -> tuple[str, str]:
        digest = hashlib.sha256(canonical_json({"wing": wing, "room": room, "content": content}).encode()).hexdigest()
        return f"drawer_{digest[:32]}", f"mempalace-compat-add-{digest}"

    def _add_drawer(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        wing = _require_text(arguments, "wing")
        room = _require_text(arguments, "room")
        content = arguments.get("content")
        if not isinstance(content, str):
            raise CompatibilityCallError("INVALID_ARGUMENT", "content must be a string")
        source_file = _optional_text(arguments, "source_file") or ""
        added_by = _optional_text(arguments, "added_by") or "mcp"
        assert wing is not None and room is not None
        drawer_id, operation_id = self._drawer_ids(wing, room, content)
        duplicate = next((record for record in self._records() if record.content_hash == content_hash(content)), None)
        if duplicate is not None:
            return {"success": True, "reason": "already_exists", "drawer_id": duplicate.memory_id}
        metadata = {
            "wing": wing,
            "room": room,
            "source_file": source_file,
            "added_by": added_by,
            "filed_at": _now_iso(),
            "compatibility": "mempalace-v1",
        }
        result = self.api.memory_submit(
            operation_id=operation_id,
            memory_id=drawer_id,
            content=content,
            metadata=metadata,
            principal="mcp",
            producer="mempalace-compat",
            extractor_version="mempalace-compat-v1",
        )
        return {
            "success": True,
            "drawer_id": result.memory_id,
            "wing": wing,
            "room": room,
            "chunks": 1,
            "revision": result.revision,
            "canonical_sequence": result.canonical_sequence,
        }

    def _checkpoint(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        items = arguments.get("items")
        if not isinstance(items, list):
            raise CompatibilityCallError("INVALID_ARGUMENT", "items must be a list")
        diary = arguments.get("diary")
        added_by = _optional_text(arguments, "added_by")
        if added_by is None and isinstance(diary, Mapping):
            added_by = _optional_text(diary, "agent_name")
        added_by = added_by or "checkpoint"
        output: dict[str, Any] = {"added": [], "duplicates": [], "errors": []}
        for item in items:
            if not isinstance(item, Mapping):
                output["errors"].append({"item": item, "error": "item must be an object"})
                continue
            try:
                result = self._add_drawer({**dict(item), "added_by": added_by})
            except CompatibilityCallError as exc:
                output["errors"].append({"item": dict(item), "error": exc.message})
                continue
            if result.get("reason") == "already_exists":
                output["duplicates"].append(result)
            elif result.get("success"):
                output["added"].append(result)
            else:
                output["errors"].append(result)
        if diary is not None:
            if not isinstance(diary, Mapping):
                output["errors"].append({"diary": diary, "error": "diary must be an object"})
            else:
                try:
                    output["diary"] = self._diary_write(dict(diary))
                except CompatibilityCallError as exc:
                    output["errors"].append({"diary": dict(diary), "error": exc.message})
        checkpoint_id = f"checkpoint-{uuid.uuid4().hex}"
        self.metadata.put("checkpoint", checkpoint_id, {"added": len(output["added"]), "duplicates": len(output["duplicates"]), "timestamp": _now_iso()})
        return output

    def _update_drawer(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        drawer_id = _require_text(arguments, "drawer_id")
        assert drawer_id is not None
        if all(arguments.get(key) is None for key in ("content", "wing", "room")):
            return {"success": True, "drawer_id": drawer_id, "noop": True}
        current = self.store.get_memory(drawer_id)
        if current.tombstone:
            raise MemoryNotFound(drawer_id)
        new_content = current.content
        if "content" in arguments and arguments["content"] is not None:
            if not isinstance(arguments["content"], str):
                raise CompatibilityCallError("INVALID_ARGUMENT", "content must be a string")
            new_content = arguments["content"]
        metadata = dict(current.metadata)
        for key in ("wing", "room"):
            if key in arguments and arguments[key] is not None:
                value = arguments[key]
                if not isinstance(value, str) or not value.strip():
                    raise CompatibilityCallError("INVALID_ARGUMENT", f"{key} must be a non-empty string")
                metadata[key] = value.strip()
        if new_content == current.content and metadata == dict(current.metadata):
            return {"success": True, "drawer_id": drawer_id, "noop": True}
        operation_id = "mempalace-compat-update-" + hashlib.sha256(
            canonical_json({"drawer_id": drawer_id, "revision": current.revision, "content": new_content, "metadata": metadata}).encode()
        ).hexdigest()
        result = self.api.memory_submit(
            operation_id=operation_id,
            memory_id=drawer_id,
            content=new_content,
            metadata=metadata,
            principal="mcp",
            producer="mempalace-compat",
            expected_revision=current.revision,
            extractor_version="mempalace-compat-v1",
        )
        return {
            "success": True,
            "drawer_id": drawer_id,
            "wing": metadata.get("wing", ""),
            "room": metadata.get("room", ""),
            "revision": result.revision,
            "canonical_sequence": result.canonical_sequence,
        }

    def _delete_drawer(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        drawer_id = _require_text(arguments, "drawer_id")
        assert drawer_id is not None
        current = self.store.get_memory(drawer_id)
        if current.tombstone:
            raise MemoryNotFound(drawer_id)
        operation_id = f"mempalace-compat-delete-{drawer_id}-r{current.revision}"
        result = self.api.memory_submit(
            operation_id=operation_id,
            memory_id=drawer_id,
            content="",
            metadata=dict(current.metadata),
            tombstone=True,
            principal="mcp",
            producer="mempalace-compat",
            expected_revision=current.revision,
            extractor_version="mempalace-compat-v1",
        )
        return {
            "success": True,
            "drawer_id": drawer_id,
            "deleted_ids": [drawer_id],
            "chunks_deleted": 1,
            "revision": result.revision,
            "canonical_sequence": result.canonical_sequence,
        }

    def _delete_by_source(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        source_file = _require_text(arguments, "source_file")
        assert source_file is not None
        dry_run = arguments.get("dry_run", True)
        if not isinstance(dry_run, bool):
            raise CompatibilityCallError("INVALID_ARGUMENT", "dry_run must be a boolean")
        matches = [record for record in self._records() if dict(record.metadata).get("source_file") == source_file]
        sample = []
        seen: set[tuple[str, str]] = set()
        for record in matches:
            metadata = dict(record.metadata)
            key = (str(metadata.get("wing", "")), str(metadata.get("room", "")))
            if key not in seen:
                seen.add(key)
                sample.append({"wing": key[0], "room": key[1]})
        if dry_run:
            return {
                "success": True,
                "dry_run": True,
                "source_file": source_file,
                "match_count": len(matches),
                "sample": sample[:5],
                "hint": "No drawers were deleted; pass dry_run=false to commit.",
            }
        for record in matches:
            self._delete_drawer({"drawer_id": record.memory_id})
        return {"success": True, "dry_run": False, "source_file": source_file, "deleted": len(matches)}

    def _diary_write(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        agent_name = _require_text(arguments, "agent_name")
        assert agent_name is not None
        agent_name = agent_name.lower()
        entry = arguments.get("entry")
        if entry is None:
            entry = arguments.get("content")
        if not isinstance(entry, str) or not entry:
            raise CompatibilityCallError("INVALID_ARGUMENT", "entry or content must be a non-empty string")
        topic = _optional_text(arguments, "topic") or "general"
        wing = _optional_text(arguments, "wing") or f"wing_{agent_name.replace(' ', '_')}"
        timestamp = _now_iso()
        digest = hashlib.sha256(f"{agent_name}|{timestamp}|{entry}".encode()).hexdigest()[:24]
        entry_id = f"diary_{digest}"
        metadata = {
            "wing": wing,
            "room": "diary",
            "hall": "hall_diary",
            "topic": topic,
            "type": "diary_entry",
            "agent": agent_name,
            "date": timestamp[:10],
            "filed_at": timestamp,
        }
        result = self.api.memory_submit(
            operation_id=f"mempalace-compat-diary-{entry_id}",
            memory_id=entry_id,
            content=entry,
            metadata=metadata,
            principal=agent_name,
            producer="mempalace-compat",
            extractor_version="mempalace-compat-v1",
        )
        return {
            "success": True,
            "entry_id": result.memory_id,
            "agent": agent_name,
            "topic": topic,
            "timestamp": timestamp,
            "chunks": 1,
        }

    def _diary_read(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        agent_name = _require_text(arguments, "agent_name")
        assert agent_name is not None
        agent_name = agent_name.lower()
        wing = _optional_text(arguments, "wing")
        last_n = _bounded_int(arguments.get("last_n"), "last_n", default=10, low=1, high=100)
        records = []
        for record in self._records():
            metadata = dict(record.metadata)
            if metadata.get("room") != "diary" or str(metadata.get("agent", "")).lower() != agent_name:
                continue
            if wing and metadata.get("wing") != wing:
                continue
            records.append(record)
        records.sort(key=lambda item: (dict(item.metadata).get("filed_at", ""), item.canonical_sequence), reverse=True)
        entries = []
        for record in records[:last_n]:
            metadata = dict(record.metadata)
            entries.append({"date": metadata.get("date", ""), "timestamp": metadata.get("filed_at", ""), "topic": metadata.get("topic", ""), "content": record.content})
        return {"agent": agent_name, "entries": entries, "total": len(records), "showing": len(entries)}

    def _mine(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        raise CompatibilityCallError("UNSUPPORTED_OPERATION", "directory mining is disabled; submit canonical records instead")

    def _sync(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        raise CompatibilityCallError("UNSUPPORTED_OPERATION", "filesystem synchronization is disabled; use canonical tombstones instead")

    def _get_aaak_spec(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "aaak_spec": (
                "AAAK is a readable compressed memory dialect. Use ISO dates, "
                "pipe-separated fields, uppercase entity codes, ★ importance, "
                "and preserve the original verbatim drawer in PostgreSQL."
            )
        }

    def _hook_settings(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        record = self.metadata.get("settings", "hooks")
        settings = {"silent_save": True, "desktop_toast": False}
        if record is not None:
            settings.update(dict(record.get("payload") or {}))
        changed = []
        for key in ("silent_save", "desktop_toast"):
            if key in arguments:
                if not isinstance(arguments[key], bool):
                    raise CompatibilityCallError("INVALID_ARGUMENT", f"{key} must be a boolean")
                settings[key] = arguments[key]
                changed.append(key)
        if changed:
            self.metadata.put("settings", "hooks", settings)
        result: dict[str, Any] = {"success": True, "settings": settings}
        if changed:
            result["updated"] = changed
        return result

    def _memories_filed_away(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        checkpoints = self.metadata.list("checkpoint")
        if not checkpoints:
            return {"status": "quiet", "message": "No recent journal entry", "count": 0, "timestamp": None}
        latest = checkpoints[-1]["payload"]
        count = int(latest.get("added", 0))
        return {"status": "ok", "message": f"{count} memories filed in PostgreSQL", "count": count, "timestamp": latest.get("timestamp")}

    def _reconnect(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "success": True,
            "message": "Replacement view refreshed; PostgreSQL remains canonical",
            "drawers": len(self._records()),
            "qdrant": "optional-derived",
        }

    @staticmethod
    def _tunnel_id(source_wing: str, source_room: str, target_wing: str, target_room: str) -> str:
        endpoints = sorted((f"{source_wing}/{source_room}", f"{target_wing}/{target_room}"))
        return hashlib.sha256("↔".join(endpoints).encode()).hexdigest()[:16]

    def _create_tunnel(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        source_wing = _require_text(arguments, "source_wing")
        source_room = _require_text(arguments, "source_room")
        target_wing = _require_text(arguments, "target_wing")
        target_room = _require_text(arguments, "target_room")
        assert source_wing and source_room and target_wing and target_room
        tunnel_id = self._tunnel_id(source_wing, source_room, target_wing, target_room)
        previous = self.metadata.get("tunnel", tunnel_id)
        timestamp = _now_iso()
        payload = {
            "id": tunnel_id,
            "source": {"wing": source_wing, "room": source_room},
            "target": {"wing": target_wing, "room": target_room},
            "label": _optional_text(arguments, "label") or "",
            "kind": "explicit",
            "created_at": (previous or {}).get("payload", {}).get("created_at", timestamp),
            "updated_at": timestamp if previous else None,
        }
        for endpoint, prefix in (("source", "source_drawer_id"), ("target", "target_drawer_id")):
            value = _optional_text(arguments, prefix)
            if value:
                payload[endpoint]["drawer_id"] = value
        self.metadata.put("tunnel", tunnel_id, payload)
        return {"success": True, **payload}

    def _list_tunnels(self, arguments: Mapping[str, Any]) -> list[dict[str, Any]]:
        wing = _optional_text(arguments, "wing")
        tunnels = []
        for record in self.metadata.list("tunnel"):
            payload = _copy_payload(record)
            if wing and wing not in {payload.get("source", {}).get("wing"), payload.get("target", {}).get("wing")}:
                continue
            tunnels.append(payload)
        return tunnels

    def _delete_tunnel(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        tunnel_id = _require_text(arguments, "tunnel_id")
        assert tunnel_id is not None
        self.metadata.delete("tunnel", tunnel_id)
        return {"deleted": tunnel_id}

    def _list_hallways(self, arguments: Mapping[str, Any]) -> list[dict[str, Any]]:
        wing = _optional_text(arguments, "wing")
        hallways = []
        for record in self.metadata.list("hallway"):
            payload = _copy_payload(record)
            if wing and payload.get("wing") != wing:
                continue
            hallways.append(payload)
        return hallways

    def _delete_hallway(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        hallway_id = _require_text(arguments, "hallway_id")
        assert hallway_id is not None
        return {"deleted": self.metadata.delete("hallway", hallway_id)}

    def _graph_nodes(self) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        room_data: dict[str, dict[str, Any]] = defaultdict(lambda: {"wings": set(), "halls": set(), "count": 0})
        for record in self._records():
            metadata = dict(record.metadata)
            room = metadata.get("room")
            wing = metadata.get("wing")
            if not room or not wing:
                continue
            node = room_data[str(room)]
            node["wings"].add(str(wing))
            if metadata.get("hall"):
                node["halls"].add(str(metadata["hall"]))
            node["count"] += 1
        nodes = {
            room: {"wings": sorted(data["wings"]), "halls": sorted(data["halls"]), "count": data["count"], "dates": []}
            for room, data in room_data.items()
        }
        edges = []
        for room, data in nodes.items():
            for index, wing_a in enumerate(data["wings"]):
                for wing_b in data["wings"][index + 1 :]:
                    for hall in data["halls"]:
                        edges.append({"room": room, "wing_a": wing_a, "wing_b": wing_b, "hall": hall, "count": data["count"]})
        return nodes, edges

    def _find_tunnels(self, arguments: Mapping[str, Any]) -> list[dict[str, Any]]:
        wing_a = _optional_text(arguments, "wing_a")
        wing_b = _optional_text(arguments, "wing_b")
        nodes, _edges = self._graph_nodes()
        result = []
        for room, data in nodes.items():
            if len(data["wings"]) < 2:
                continue
            if wing_a and wing_a not in data["wings"]:
                continue
            if wing_b and wing_b not in data["wings"]:
                continue
            result.append({"room": room, "wings": data["wings"], "halls": data["halls"], "count": data["count"], "recent": ""})
        return sorted(result, key=lambda item: item["count"], reverse=True)[:50]

    def _graph_stats(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        nodes, edges = self._graph_nodes()
        passive = sum(len(data["wings"]) >= 2 for data in nodes.values())
        explicit = len(self.metadata.list("tunnel"))
        rooms_per_wing: dict[str, int] = defaultdict(int)
        for data in nodes.values():
            for wing in data["wings"]:
                rooms_per_wing[wing] += 1
        return {
            "total_rooms": len(nodes),
            "total_room_instances": sum(len(data["wings"]) for data in nodes.values()),
            "tunnel_rooms": passive,
            "passive_tunnel_rooms": passive,
            "explicit_tunnels": explicit,
            "total_edges": len(edges),
            "total_connections": len(edges) + explicit,
            "rooms_per_wing": dict(sorted(rooms_per_wing.items())),
            "top_tunnels": [
                {"room": room, "wings": data["wings"], "count": data["count"]}
                for room, data in sorted(nodes.items(), key=lambda item: -len(item[1]["wings"]))[:10]
                if len(data["wings"]) >= 2
            ],
        }

    def _traverse(self, arguments: Mapping[str, Any]) -> Any:
        start_room = _require_text(arguments, "start_room")
        assert start_room is not None
        max_hops = _bounded_int(arguments.get("max_hops"), "max_hops", default=2, low=1, high=10)
        nodes, _edges = self._graph_nodes()
        if start_room not in nodes:
            suggestions = [room for room in nodes if start_room.lower() in room.lower()][:5]
            return {"error": f"Room '{start_room}' not found", "suggestions": suggestions}
        visited = {start_room}
        queue: deque[tuple[str, int]] = deque([(start_room, 0)])
        results = []
        while queue:
            room, depth = queue.popleft()
            data = nodes[room]
            item: dict[str, Any] = {"room": room, "wings": data["wings"], "halls": data["halls"], "count": data["count"], "hop": depth}
            results.append(item)
            if depth >= max_hops:
                continue
            current_wings = set(data["wings"])
            for other, other_data in nodes.items():
                if other in visited or not current_wings.intersection(other_data["wings"]):
                    continue
                visited.add(other)
                queue.append((other, depth + 1))
        return sorted(results, key=lambda item: (item["hop"], -item["count"]))[:50]

    def _follow_tunnels(self, arguments: Mapping[str, Any]) -> list[dict[str, Any]]:
        wing = _require_text(arguments, "wing")
        room = _require_text(arguments, "room")
        assert wing and room
        connections = []
        for record in self.metadata.list("tunnel"):
            tunnel = _copy_payload(record)
            source = tunnel.get("source") or {}
            target = tunnel.get("target") or {}
            if source.get("wing") == wing and source.get("room") == room:
                connections.append({"direction": "outgoing", "connected_wing": target.get("wing"), "connected_room": target.get("room"), "label": tunnel.get("label", ""), "drawer_id": target.get("drawer_id"), "tunnel_id": tunnel.get("id")})
            elif target.get("wing") == wing and target.get("room") == room:
                connections.append({"direction": "incoming", "connected_wing": source.get("wing"), "connected_room": source.get("room"), "label": tunnel.get("label", ""), "drawer_id": source.get("drawer_id"), "tunnel_id": tunnel.get("id")})
        return connections

    def _mesh_peers(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "replica_id": self.replica_id,
            "version_vector": {self.replica_id: self.store.head_seq()},
            "node_profile": {"backend": "postgresql", "qdrant": "optional-derived"},
            "peers": [],
            "origin_profiles": {self.replica_id: {"backend": "postgresql"}},
            "estate_source": "local",
        }

    def _kg_records(self) -> list[dict[str, Any]]:
        return [_copy_payload(record) for record in self.metadata.list("kg_triple")]

    def _kg_add(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        subject = _require_text(arguments, "subject")
        predicate = _require_text(arguments, "predicate")
        obj = _require_text(arguments, "object")
        assert subject and predicate and obj
        valid_from = _optional_text(arguments, "valid_from")
        valid_to = _optional_text(arguments, "valid_to")
        if valid_from is not None:
            _parse_time(valid_from, "valid_from")
        if valid_to is not None:
            _parse_time(valid_to, "valid_to")
        if valid_from and valid_to and (_temporal_key(valid_to, end=True) or "") < (_temporal_key(valid_from) or ""):
            raise CompatibilityCallError("INVALID_ARGUMENT", "valid_to cannot precede valid_from")
        for payload in self._kg_records():
            if payload.get("subject") == subject and payload.get("predicate") == predicate and payload.get("object") == obj and payload.get("valid_to") is None:
                return {"success": True, "triple_id": payload["triple_id"], "fact": f"{subject} → {predicate} → {obj}"}
        triple_id = "triple_" + hashlib.sha256(canonical_json({"subject": subject, "predicate": predicate, "object": obj, "valid_from": valid_from, "nonce": uuid.uuid4().hex}).encode()).hexdigest()[:24]
        payload = {
            "triple_id": triple_id,
            "subject": subject,
            "predicate": predicate,
            "object": obj,
            "valid_from": valid_from,
            "valid_to": valid_to,
            "confidence": 1.0,
            "source_closet": _optional_text(arguments, "source_closet"),
            "source_file": _optional_text(arguments, "source_file"),
            "source_drawer_id": _optional_text(arguments, "source_drawer_id"),
            "created_at": _now_iso(),
        }
        self.metadata.put("kg_triple", triple_id, payload)
        return {"success": True, "triple_id": triple_id, "fact": f"{subject} → {predicate} → {obj}"}

    def _kg_query(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        entity = _require_text(arguments, "entity")
        assert entity is not None
        as_of = _optional_text(arguments, "as_of")
        if as_of is not None:
            _parse_time(as_of, "as_of")
        direction = arguments.get("direction", "both")
        if direction not in {"outgoing", "incoming", "both"}:
            raise CompatibilityCallError("INVALID_ARGUMENT", "direction must be outgoing, incoming, or both")
        facts = []
        for payload in self._kg_records():
            outgoing = payload.get("subject") == entity
            incoming = payload.get("object") == entity
            if not ((direction in {"outgoing", "both"} and outgoing) or (direction in {"incoming", "both"} and incoming)):
                continue
            if not _valid_at(payload, as_of):
                continue
            facts.append({
                "direction": "outgoing" if outgoing and not incoming else "incoming" if incoming and not outgoing else "outgoing",
                "subject": payload.get("subject"), "predicate": payload.get("predicate"), "object": payload.get("object"),
                "valid_from": payload.get("valid_from"), "valid_to": payload.get("valid_to"),
                "confidence": payload.get("confidence", 1.0), "source_closet": payload.get("source_closet"),
                "current": payload.get("valid_to") is None,
            })
        return {"entity": entity, "as_of": as_of, "facts": facts, "count": len(facts)}

    def _kg_invalidate(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        subject = _require_text(arguments, "subject")
        predicate = _require_text(arguments, "predicate")
        obj = _require_text(arguments, "object")
        assert subject and predicate and obj
        ended = _optional_text(arguments, "ended") or date.today().isoformat()
        _parse_time(ended, "ended")
        count = 0
        for record in self.metadata.list("kg_triple"):
            payload = _copy_payload(record)
            if payload.get("subject") == subject and payload.get("predicate") == predicate and payload.get("object") == obj and payload.get("valid_to") is None:
                payload["valid_to"] = ended
                self.metadata.put("kg_triple", str(payload["triple_id"]), payload)
                count += 1
        return {"success": True, "fact": f"{subject} → {predicate} → {obj}", "ended": ended, "updated": count}

    def _kg_supersede(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        subject = _require_text(arguments, "subject")
        predicate = _require_text(arguments, "predicate")
        old_object = _require_text(arguments, "old_object")
        new_object = _require_text(arguments, "new_object")
        assert subject and predicate and old_object and new_object
        boundary = _optional_text(arguments, "at") or _now_iso()
        _parse_time(boundary, "at")
        for record in self.metadata.list("kg_triple"):
            payload = _copy_payload(record)
            if payload.get("subject") == subject and payload.get("predicate") == predicate and payload.get("object") == old_object and payload.get("valid_to") is None:
                payload["valid_to"] = boundary
                self.metadata.put("kg_triple", str(payload["triple_id"]), payload)
        added = self._kg_add({"subject": subject, "predicate": predicate, "object": new_object, "valid_from": boundary})
        return {"success": True, "triple_id": added["triple_id"], "fact": f"{subject} → {predicate} → {new_object}", "superseded": old_object}

    def _kg_timeline(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        entity = _optional_text(arguments, "entity")
        facts = []
        for payload in self._kg_records():
            if entity and entity not in {payload.get("subject"), payload.get("object")}:
                continue
            facts.append({"subject": payload.get("subject"), "predicate": payload.get("predicate"), "object": payload.get("object"), "valid_from": payload.get("valid_from"), "valid_to": payload.get("valid_to"), "current": payload.get("valid_to") is None})
        facts.sort(key=lambda item: (item.get("valid_from") is None, item.get("valid_from") or ""))
        return {"entity": entity or "all", "timeline": facts, "count": len(facts)}

    def _kg_stats(self, _arguments: Mapping[str, Any]) -> dict[str, Any]:
        records = self._kg_records()
        entities = {value for payload in records for value in (payload.get("subject"), payload.get("object")) if value}
        predicates = sorted({str(payload.get("predicate")) for payload in records if payload.get("predicate")})
        current = sum(payload.get("valid_to") is None for payload in records)
        return {"entities": len(entities), "triples": len(records), "current_facts": current, "expired_facts": len(records) - current, "relationship_types": predicates}

    def _event_append(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        event_type = _require_text(arguments, "type")
        stream = _require_text(arguments, "stream")
        room = _require_text(arguments, "room")
        from_agent = _require_text(arguments, "from_agent")
        assert event_type and stream and room and from_agent
        body = arguments.get("body", "")
        if not isinstance(body, str):
            raise CompatibilityCallError("INVALID_ARGUMENT", "body must be a string")
        event_id = f"event_{uuid.uuid4().hex}"
        payload = {
            "event_id": event_id,
            "type": event_type,
            "stream": stream,
            "room": room,
            "topic": _optional_text(arguments, "topic"),
            "from_agent": from_agent,
            "to_agent": _optional_text(arguments, "to_agent"),
            "correlation_id": _optional_text(arguments, "correlation_id"),
            "branch": _optional_text(arguments, "branch"),
            "base_commit": _optional_text(arguments, "base_commit"),
            "status": _optional_text(arguments, "status"),
            "body": body,
            "metadata": dict(arguments.get("metadata") or {}) if isinstance(arguments.get("metadata") or {}, Mapping) else {},
            "artifact_ids": list(arguments.get("artifact_ids") or []),
            "created_at": _now_iso(),
        }
        self.metadata.put("event", event_id, payload)
        return {"success": True, "event": payload}

    def _event_matches(self, payload: Mapping[str, Any], arguments: Mapping[str, Any]) -> bool:
        for key in ("stream", "room", "topic", "type", "from_agent", "correlation_id", "status"):
            value = _optional_text(arguments, key)
            if value and payload.get(key) != value:
                return False
        target = _optional_text(arguments, "to_agent")
        if target and payload.get("to_agent") not in {target, "*"}:
            return False
        since_created_at = _parse_time(arguments.get("since_created_at"), "since_created_at")
        if since_created_at is not None:
            created = _parse_time(payload.get("created_at"), "created_at")
            if created is None or created < since_created_at:
                return False
        return True

    def _event_list(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        events = [
            _copy_payload(record)
            for record in self.metadata.list("event")
            if self._event_matches(_copy_payload(record), arguments)
        ]
        by_id = {event.get("event_id"): event for event in events}
        since_id = _optional_text(arguments, "since_event_id")
        before_id = _optional_text(arguments, "before_event_id")
        all_records = self.metadata.list("event")
        sequence_by_id = {_copy_payload(record).get("event_id"): record["sequence"] for record in all_records}
        if since_id:
            if since_id not in sequence_by_id:
                raise CompatibilityCallError("INVALID_ARGUMENT", "since_event_id was not found")
            anchor = sequence_by_id[since_id]
            events = [event for event in events if sequence_by_id.get(event.get("event_id"), 0) > anchor]
        if before_id:
            if before_id not in sequence_by_id:
                raise CompatibilityCallError("INVALID_ARGUMENT", "before_event_id was not found")
            anchor = sequence_by_id[before_id]
            events = [event for event in events if sequence_by_id.get(event.get("event_id"), 0) < anchor]
        order = arguments.get("order", "asc")
        if order not in {"asc", "desc"}:
            raise CompatibilityCallError("INVALID_ARGUMENT", "order must be asc or desc")
        events.sort(key=lambda event: sequence_by_id.get(event.get("event_id"), 0), reverse=order == "desc")
        limit = _bounded_int(arguments.get("limit"), "limit", default=50, low=1, high=500)
        preview = arguments.get("preview", False)
        if not isinstance(preview, bool):
            raise CompatibilityCallError("INVALID_ARGUMENT", "preview must be a boolean")
        events = events[:limit]
        if preview:
            events = [_preview_event(event) for event in events]
        return {"events": events, "count": len(events)}

    def _event_wait(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        # The replacement has no process-global SQLite wait primitive. A
        # bounded immediate read is safe for HTTP workers and keeps the normal
        # timeout contract; callers can repeat with since_event_id.
        result = self._event_list(arguments)
        return {"timed_out": not bool(result["events"]), "events": result["events"], "count": result["count"]}

    def _event_ack(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        event_id = _require_text(arguments, "event_id")
        from_agent = _require_text(arguments, "from_agent")
        assert event_id and from_agent
        record = self.metadata.get("event", event_id)
        if record is None:
            raise MemoryNotFound(event_id)
        target = _copy_payload(record)
        ack = self._event_append(
            {
                "type": "event.ack",
                "stream": target.get("stream") or "shared_agent_brain",
                "room": target.get("room") or "status",
                "from_agent": from_agent,
                "to_agent": target.get("from_agent"),
                "correlation_id": target.get("correlation_id"),
                "topic": _optional_text(arguments, "topic") or target.get("topic"),
                "status": _optional_text(arguments, "status"),
                "body": arguments.get("body", ""),
            }
        )
        return ack

    def _task_create(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        project = _require_text(arguments, "project")
        from_agent = _require_text(arguments, "from_agent")
        to_agent = _require_text(arguments, "to_agent")
        goal = _require_text(arguments, "goal")
        branch = _require_text(arguments, "branch")
        base_commit = _require_text(arguments, "base_commit")
        done = _require_text(arguments, "done")
        assert project and from_agent and to_agent and goal and branch and base_commit and done
        if not re.fullmatch(r"[0-9a-fA-F]{7,64}", base_commit):
            raise CompatibilityCallError("INVALID_ARGUMENT", "base_commit must be an immutable hexadecimal Git object id")
        correlation_id = f"task_{re.sub(r'[^a-z0-9]+', '_', goal.lower()).strip('_')[:40] or 'work'}_{uuid.uuid4().hex[:8]}"
        event_result = self._event_append(
            {
                "type": "task.request",
                "stream": f"project/{re.sub(r'[^a-z0-9]+', '_', project.lower()).strip('_') or 'project'}",
                "room": "delegation",
                "from_agent": from_agent,
                "to_agent": to_agent,
                "correlation_id": correlation_id,
                "branch": branch,
                "base_commit": base_commit.lower(),
                "status": "open",
                "body": f"Goal:\n{goal}\n\nDefinition of done:\n{done}",
            }
        )
        return {"success": True, "task": event_result["event"], "handoff": f"Open MemPalace task {correlation_id} as {to_agent}."}

    def _artifact_put(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        kind = _require_text(arguments, "kind")
        content = arguments.get("content")
        created_by = _require_text(arguments, "created_by")
        assert kind and created_by
        if kind not in {"patch", "file", "log", "json", "note"}:
            raise CompatibilityCallError("INVALID_ARGUMENT", "kind must be patch, file, log, json, or note")
        if not isinstance(content, str):
            raise CompatibilityCallError("INVALID_ARGUMENT", "content must be a UTF-8 string")
        if len(content.encode("utf-8")) > 4 * 1024 * 1024:
            raise CompatibilityCallError("INVALID_ARGUMENT", "artifact content exceeds 4 MiB")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        artifact_id = f"artifact_{digest[:40]}"
        existing = self.metadata.get("artifact", artifact_id)
        payload = {
            "artifact_id": artifact_id,
            "kind": kind,
            "content": content,
            "created_by": created_by,
            "metadata": dict(arguments.get("metadata") or {}) if isinstance(arguments.get("metadata") or {}, Mapping) else {},
            "sha256": digest,
            "size_bytes": len(content.encode("utf-8")),
            "created_at": (existing or {}).get("payload", {}).get("created_at", _now_iso()),
        }
        self.metadata.put("artifact", artifact_id, payload)
        return {"success": True, "artifact": payload}

    def _artifact_get(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        artifact_id = _require_text(arguments, "artifact_id")
        assert artifact_id is not None
        record = self.metadata.get("artifact", artifact_id)
        if record is None:
            raise MemoryNotFound(artifact_id)
        return {"artifact": _copy_payload(record)}

    def _patch_submit(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        artifact_result = self._artifact_put({"kind": "patch", "content": arguments.get("content"), "created_by": arguments.get("from_agent"), "metadata": arguments.get("metadata")})
        event_result = self._event_append({
            "type": "patch.ready",
            "stream": arguments.get("stream"),
            "room": arguments.get("room", "patches"),
            "topic": arguments.get("topic"),
            "from_agent": arguments.get("from_agent"),
            "to_agent": arguments.get("to_agent"),
            "correlation_id": arguments.get("correlation_id"),
            "branch": arguments.get("branch"),
            "base_commit": arguments.get("base_commit"),
            "body": arguments.get("body", ""),
            "metadata": arguments.get("metadata"),
            "artifact_ids": [artifact_result["artifact"]["artifact_id"]],
        })
        return {"success": True, "artifact": artifact_result["artifact"], "event": event_result["event"]}


def _preview_event(event: Mapping[str, Any]) -> dict[str, Any]:
    output = dict(event)
    body = str(output.get("body") or "")
    if len(body) > 200:
        output["body"] = body[:200]
        output["body_truncated"] = True
        output["body_length"] = len(body)
    return output


def _jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: _jsonable(getattr(value, key)) for key in value.__dataclass_fields__}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


# A more discoverable spelling for callers that do not know the historical
# class name yet.  Both names intentionally refer to the same implementation.
MemPalaceCompatibilityAdapter = MCPCompatibilityAdapter
