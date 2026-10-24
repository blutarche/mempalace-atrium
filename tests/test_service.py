from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from mempalace_atrium.api import MemoryAPI
from mempalace_atrium.models import SubmitRequest
from mempalace_atrium.projection import ProjectionManager
from mempalace_atrium.service import build_api, ensure_loopback_host, main, make_server
from mempalace_atrium.store import InMemoryPostgres
from mempalace_atrium.worker import IndexWorker


class _IdentityQdrantBackend:
    alias = "mempalace-atrium-stage--serving"
    collection_prefix = "mempalace-atrium--generation"
    name = "qdrant-rest"
    requires_durable_projection_state = True

    def serving_collection_name(self, *, deadline_seconds: float) -> str:
        del deadline_seconds
        return "mempalace-atrium--generation-verified"


class _RecordingStore(InMemoryPostgres):
    last_principal: str | None = None
    last_producer: str | None = None

    def submit(self, request, **kwargs):
        self.last_principal = request.principal
        self.last_producer = request.producer
        return super().submit(request, **kwargs)

    def serving_projection_state(self, alias: str):
        if alias != "mempalace-atrium-stage--serving":
            return None
        return {
            "alias": alias,
            "checkpoint_generation_id": "checkpoint-generation",
            "collection_name": "mempalace-atrium--generation-verified",
            "checkpoint_source_sequence": 41,
            "applied_through_sequence": 43,
        }


class CloudStartupTests(unittest.TestCase):
    def test_qdrant_startup_does_not_restore_a_local_corpus(self) -> None:
        store = MagicMock()
        store.serving_generation_candidate_metadata.side_effect = AssertionError("bulk manifest read")
        store.current_records.side_effect = AssertionError("bulk corpus read")
        store.serving_projection_state.return_value = {
            "collection_name": "verified-collection",
        }
        with (
            patch("mempalace_atrium.service.PostgresStore", return_value=store),
            patch("mempalace_atrium.service.QdrantProjectionBackend"),
        ):
            api = build_api("postgresql://test", qdrant_url="http://qdrant.test", qdrant_api_key="test")
        self.assertIsNone(api.projection.serving_generation())
        store.serving_generation_candidate_metadata.assert_not_called()
        store.current_records.assert_not_called()

    def test_qdrant_failure_after_lightweight_startup_keeps_canonical_search(self) -> None:
        store = InMemoryPostgres()
        result = store.submit(SubmitRequest(operation_id="startup-op", content="canonical fallback"))
        store.apply_migrations = lambda: None
        store.serving_generation_candidate_metadata = MagicMock(side_effect=AssertionError("bulk manifest read"))
        store.serving_projection_state = lambda alias: {
            "alias": alias,
            "checkpoint_generation_id": "checkpoint",
            "collection_name": "verified-collection",
            "checkpoint_source_sequence": result.canonical_sequence,
            "applied_through_sequence": result.canonical_sequence,
        }
        backend = MagicMock()
        backend.requires_durable_projection_state = True
        backend.alias = "mempalace-atrium--serving"
        backend.search.side_effect = RuntimeError("unavailable")
        with (
            patch("mempalace_atrium.service.PostgresStore", return_value=store),
            patch("mempalace_atrium.service.QdrantProjectionBackend", return_value=backend),
        ):
            api = build_api("postgresql://test", qdrant_url="http://qdrant.test", qdrant_api_key="test")
        found = api.memory_search("fallback")
        self.assertEqual([hit.memory_id for hit in found.hits], [result.memory_id])
        self.assertEqual(found.indexed_through_seq, result.canonical_sequence)
        self.assertEqual(found.serving_generation_id, "checkpoint")
        self.assertEqual(found.error_code, "QDRANT_UNAVAILABLE")

    def test_without_qdrant_startup_still_restores_the_verified_local_projection(self) -> None:
        store = MagicMock()
        with (
            patch("mempalace_atrium.service.PostgresStore", return_value=store),
            patch("mempalace_atrium.service.ProjectionManager") as projection,
        ):
            build_api("postgresql://test")
        projection.return_value.restore_serving_generation.assert_called_once_with(
            store, store.serving_generation_candidate_metadata.return_value,
        )


class ServiceTests(unittest.TestCase):
    def test_build_api_binds_scoped_qdrant_to_the_durable_cursor_collection(self) -> None:
        store = MagicMock()
        store.serving_generation_candidate_metadata.return_value = None
        store.serving_projection_state.return_value = {
            "alias": "mempalace-atrium-stage--serving",
            "collection_name": "mempalace-atrium-stage--generation-verified",
        }
        with (
            patch("mempalace_atrium.service.PostgresStore", return_value=store),
            patch("mempalace_atrium.service.QdrantProjectionBackend") as backend_type,
        ):
            build_api(
                "postgresql://test",
                qdrant_url="http://127.0.0.1:6339",
                qdrant_alias="mempalace-atrium-stage--serving",
                qdrant_collection_prefix="mempalace-atrium-stage--generation",
                qdrant_api_key="synthetic-qdrant-api-key-for-tests",
            )

        backend_type.assert_called_once_with(
            "http://127.0.0.1:6339",
            alias="mempalace-atrium-stage--serving",
            collection_prefix="mempalace-atrium-stage--generation",
            api_key="synthetic-qdrant-api-key-for-tests",
            serving_collection="mempalace-atrium-stage--generation-verified",
            vectorizer=None,
        )

    def setUp(self) -> None:
        self.store = _RecordingStore()
        self.projection = ProjectionManager()
        self.api = MemoryAPI(
            self.store,
            self.projection,
            semantic_backend=_IdentityQdrantBackend(),
            service_identity={"tenant": "mempalace-atrium", "environment": "core-stage"},
        )
        self.server = make_server(
            self.api,
            port=0,
            bearer_token="unit-token",
            bearer_principal="unit-mcp",
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.connection = http.client.HTTPConnection(*self.server.server_address, timeout=2)

    def tearDown(self) -> None:
        self.connection.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, method: str, path: str, body=None, authorized: bool = True):
        headers = {"Content-Type": "application/json"}
        if authorized:
            headers["Authorization"] = "Bearer unit-token"
        encoded = None if body is None else json.dumps(body).encode()
        self.connection.request(method, path, encoded, headers)
        response = self.connection.getresponse()
        raw = response.read()
        return response.status, json.loads(raw) if raw else None

    def test_healthz_is_public_liveness_only(self) -> None:
        status, body = self.request("GET", "/healthz", authorized=False)
        self.assertEqual(status, 200)
        self.assertEqual(body, {"liveness": "ok"})

    def test_mcp_requires_bearer_token(self) -> None:
        status, body = self.request(
            "POST",
            "/mcp",
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            authorized=False,
        )
        self.assertEqual(status, 401)
        self.assertEqual(body["error"], "unauthorized")

    def test_mcp_rejects_malformed_json(self) -> None:
        self.connection.request(
            "POST",
            "/mcp",
            b"{not-json",
            {"Content-Type": "application/json", "Authorization": "Bearer unit-token"},
        )
        response = self.connection.getresponse()
        self.assertEqual(response.status, 400)
        self.assertEqual(json.loads(response.read())["error"]["code"], -32700)

    def test_tools_list_and_call_are_jsonrpc_mapped(self) -> None:
        status, body = self.request(
            "POST",
            "/mcp",
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        self.assertEqual(status, 200)
        self.assertIn("memory_submit", {tool["name"] for tool in body["result"]["tools"]})

        status, body = self.request(
            "POST",
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_submit",
                    "arguments": {"operation_id": "http-op", "content": "http canonical"},
                },
            },
        )
        self.assertEqual(status, 200)
        self.assertFalse(body["result"]["isError"])
        self.assertEqual(body["result"]["structuredContent"]["state"], "accepted")

    def test_authenticated_service_identity_uses_observed_runtime_state(self) -> None:
        status, body = self.request(
            "POST",
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": "identity",
                "method": "tools/call",
                "params": {"name": "memory_service_identity", "arguments": {}},
            },
        )
        self.assertEqual(status, 200)
        identity = body["result"]["structuredContent"]
        self.assertEqual(identity["tenant"], "mempalace-atrium")
        self.assertEqual(identity["environment"], "core-stage")
        self.assertEqual(identity["postgres"], {"database": "in-memory", "user": "in-memory"})
        self.assertEqual(identity["qdrant"]["alias"], "mempalace-atrium-stage--serving")
        self.assertEqual(identity["qdrant"]["collection_name"], "mempalace-atrium--generation-verified")
        self.assertEqual(identity["qdrant"]["checkpoint_generation_id"], "checkpoint-generation")
        self.assertEqual(identity["qdrant"]["checkpoint_source_sequence"], 41)
        self.assertEqual(identity["qdrant"]["applied_through_sequence"], 43)

    def test_authenticated_transport_overrides_caller_provenance(self) -> None:
        status, body = self.request(
            "POST",
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": "forged-provenance",
                "method": "tools/call",
                "params": {
                    "name": "memory_submit",
                    "arguments": {
                        "operation_id": "forged-provenance-op",
                        "content": "canonical content",
                        "principal": "forged-principal",
                        "producer": "forged-producer",
                    },
                },
            },
        )
        self.assertEqual(status, 200)
        self.assertFalse(body["result"]["isError"])
        self.assertEqual(self.store.last_principal, "unit-mcp")
        self.assertEqual(self.store.last_producer, "mcp:unit-mcp")

    def test_authenticated_transport_binds_compatibility_tool_provenance(self) -> None:
        status, body = self.request(
            "POST",
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": "compat-provenance",
                "method": "tools/call",
                "params": {
                    "name": "mempalace_add_drawer",
                    "arguments": {
                        "wing": "security",
                        "room": "provenance",
                        "content": "canonical content",
                        "added_by": "forged-display-name",
                    },
                },
            },
        )
        self.assertEqual(status, 200)
        self.assertFalse(body["result"]["isError"])
        self.assertEqual(self.store.last_principal, "unit-mcp")
        self.assertEqual(self.store.last_producer, "mcp:unit-mcp")

    def test_loopback_binding_is_required(self) -> None:
        with self.assertRaises(ValueError):
            ensure_loopback_host("0.0.0.0")

    def test_persisted_serving_generation_is_validated_before_restore(self) -> None:
        submitted = self.store.submit(
            SubmitRequest(operation_id="restore-op", content="restore me")
        )
        IndexWorker(self.store, self.projection, worker_id="restore-worker").run_once()
        serving = self.projection.serving_generation()
        if serving is None:
            self.fail("worker did not produce a serving generation")
        metadata = {
            "generation_id": serving.generation_id,
            "source_sequence": submitted.canonical_sequence,
            "manifest": serving.manifest,
            "manifest_hash": __import__("hashlib").sha256(
                __import__("mempalace_atrium.hashing", fromlist=["canonical_json"])
                .canonical_json(serving.manifest)
                .encode("utf-8")
            ).hexdigest(),
            "collection_name": "collection-restored",
        }
        restored_projection = ProjectionManager()
        restored = restored_projection.restore_serving_generation(self.store, metadata)
        self.assertEqual(restored.generation_id, serving.generation_id)
        self.assertEqual(restored_projection.serving_generation().source_sequence, submitted.canonical_sequence)

        metadata["manifest_hash"] = "0" * 64
        self.assertIsNone(ProjectionManager().restore_serving_generation(self.store, metadata))


class WorkerWakeFileWiringTests(unittest.TestCase):
    def test_build_api_gives_the_store_a_hook_that_touches_the_wake_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wake_file = Path(tmp) / "wake"
            with patch("mempalace_atrium.service.PostgresStore") as store_type:
                build_api("postgresql://test", worker_wake_file=str(wake_file))

            after_commit = store_type.call_args.kwargs["after_commit"]
            self.assertFalse(wake_file.exists())
            after_commit()
            self.assertTrue(wake_file.exists())
            os.utime(wake_file, ns=(1_000_000_000, 1_000_000_000))
            after_commit()
            self.assertGreater(wake_file.stat().st_mtime_ns, 1_000_000_000)

    def test_build_api_without_a_wake_file_installs_no_hook(self) -> None:
        with patch("mempalace_atrium.service.PostgresStore") as store_type:
            build_api("postgresql://test")

        self.assertIsNone(store_type.call_args.kwargs.get("after_commit"))

    def test_touching_a_wake_file_in_a_missing_directory_raises_for_the_store_to_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("mempalace_atrium.service.PostgresStore") as store_type:
                build_api("postgresql://test", worker_wake_file=str(Path(tmp) / "missing" / "wake"))
            with self.assertRaises(OSError):
                store_type.call_args.kwargs["after_commit"]()

    def _serve(self, argv: list[str], env: dict[str, str]):
        base = {
            "MEMPALACE_ATRIUM_DSN": "postgresql://test",
            "MEMPALACE_ATRIUM_TOKEN": "unit-token",
            "MEMPALACE_ATRIUM_TENANT": "unit-tenant",
            "MEMPALACE_ATRIUM_ENVIRONMENT": "unit",
            "MEMPALACE_ATRIUM_PRINCIPAL": "unit-principal",
        }
        with (
            patch.dict(os.environ, {**base, **env}),
            patch("mempalace_atrium.service.build_api") as build,
            patch("mempalace_atrium.service.make_server"),
        ):
            if "MEMPALACE_ATRIUM_WORKER_WAKE_FILE" not in env:
                os.environ.pop("MEMPALACE_ATRIUM_WORKER_WAKE_FILE", None)
            self.assertEqual(main(argv), 0)
        return build

    def test_wake_file_defaults_from_the_environment(self) -> None:
        build = self._serve([], {"MEMPALACE_ATRIUM_WORKER_WAKE_FILE": "/run/atrium/wake"})

        self.assertEqual(build.call_args.kwargs["worker_wake_file"], "/run/atrium/wake")

    def test_wake_file_argument_overrides_the_environment(self) -> None:
        build = self._serve(
            ["--worker-wake-file", "/run/atrium/arg-wake"],
            {"MEMPALACE_ATRIUM_WORKER_WAKE_FILE": "/run/atrium/env-wake"},
        )

        self.assertEqual(build.call_args.kwargs["worker_wake_file"], "/run/atrium/arg-wake")

    def test_wake_file_is_off_by_default(self) -> None:
        build = self._serve([], {})

        self.assertIsNone(build.call_args.kwargs["worker_wake_file"])


if __name__ == "__main__":
    unittest.main()
