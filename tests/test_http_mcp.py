from __future__ import annotations

import json
import threading
import unittest
from dataclasses import replace
from decimal import Decimal
from http.client import HTTPConnection
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from mempalace_atrium.api import MemoryAPI
from mempalace_atrium.compatibility import COMPATIBILITY_TOOL_NAMES, MEMORY_TOOL_NAMES
from mempalace_atrium.http import create_server
from mempalace_atrium.projection import ProjectionManager
from mempalace_atrium.store import InMemoryPostgres


class HTTPMCPTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryPostgres()
        self.projection = ProjectionManager()
        self.api = MemoryAPI(self.store, self.projection)
        self.server = create_server(
            self.api,
            port=0,
            bearer_token="t" * 32,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: object | None = None,
        token: str | None = "t" * 32,
    ) -> tuple[int, dict]:
        headers = {}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(
            self.base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        with urlopen(request, timeout=2) as response:
            return response.status, json.loads(response.read())

    def _error_request(self, method: str, path: str, **kwargs) -> tuple[int, dict]:
        try:
            self._request(method, path, **kwargs)
        except HTTPError as error:
            return error.code, json.loads(error.read())
        self.fail("request unexpectedly succeeded")

    def test_healthz_is_unauthenticated_liveness(self) -> None:
        status, body = self._request("GET", "/healthz", token=None)

        self.assertEqual(status, 200)
        self.assertEqual(body, {"liveness": "ok"})

    def test_mcp_requires_bearer_token_without_echoing_it(self) -> None:
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {},
        }

        status, body = self._error_request("POST", "/mcp", payload=request, token=None)
        self.assertEqual(status, 401)
        self.assertEqual(body, {"error": "unauthorized"})
        self.assertNotIn("t" * 32, json.dumps(body))

        status, body = self._error_request("POST", "/mcp", payload=request, token="wrong")
        self.assertEqual(status, 401)
        self.assertEqual(body, {"error": "unauthorized"})

    def test_mcp_returns_json_rpc_parse_error_for_malformed_json(self) -> None:
        request = Request(
            self.base_url + "/mcp",
            data=b'{"jsonrpc":"2.0"',
            headers={
                "Authorization": "Bearer " + "t" * 32,
                "Content-Type": "application/json",
            },
            method="POST",
        )

        with self.assertRaises(HTTPError) as raised:
            urlopen(request, timeout=2)
        self.assertEqual(raised.exception.code, 400)
        body = json.loads(raised.exception.read())
        self.assertEqual(body["jsonrpc"], "2.0")
        self.assertEqual(body["id"], None)
        self.assertEqual(body["error"]["code"], -32700)

    def test_initialize_returns_mcp_server_capabilities(self) -> None:
        status, body = self._request(
            "POST",
            "/mcp",
            payload={
                "jsonrpc": "2.0",
                "id": "init",
                "method": "initialize",
                "params": {},
            },
        )

        self.assertEqual(status, 200)
        self.assertEqual(body["result"]["serverInfo"]["name"], "mempalace-atrium")
        self.assertIn("tools", body["result"]["capabilities"])

    def test_tools_list_exposes_memory_api_tools(self) -> None:
        status, body = self._request(
            "POST",
            "/mcp",
            payload={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {},
            },
        )

        self.assertEqual(status, 200)
        names = {tool["name"] for tool in body["result"]["tools"]}
        self.assertEqual(
            names,
            set(MEMORY_TOOL_NAMES) | set(COMPATIBILITY_TOOL_NAMES),
        )

    def test_tools_call_maps_to_memory_api(self) -> None:
        status, body = self._request(
            "POST",
            "/mcp",
            payload={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_submit",
                    "arguments": {
                        "operation_id": "http-tool-op",
                        "content": "loopback adapter content",
                    },
                },
            },
        )

        self.assertEqual(status, 200)
        self.assertEqual(body["result"]["structuredContent"]["state"], "accepted")
        text_result = json.loads(body["result"]["content"][0]["text"])
        self.assertEqual(text_result["operation_id"], "http-tool-op")

    def test_operation_readback_serializes_decimal_timestamps(self) -> None:
        result = self.api.memory_submit(
            operation_id="decimal-timestamp-op",
            content="synthetic readback fixture",
        )
        get_operation = self.store.get_operation
        self.store.get_operation = lambda operation_id: replace(
            get_operation(operation_id),
            created_at=Decimal("1735689600.25"),
            updated_at=Decimal("1735689601.5"),
        )

        status, body = self._request(
            "POST",
            "/mcp",
            payload={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_operation",
                    "arguments": {"operation_id": result.operation_id},
                },
            },
        )

        self.assertEqual(status, 200)
        structured = body["result"]["structuredContent"]
        self.assertEqual(structured["created_at"], 1735689600.25)
        self.assertEqual(structured["updated_at"], 1735689601.5)

    def test_non_loopback_binding_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            create_server(
                self.api,
                host="0.0.0.0",
                port=0,
                bearer_token="t" * 32,
            )


class ServingGenerationRestorationTests(unittest.TestCase):
    def test_startup_restores_serving_generation_after_manifest_verification(self) -> None:
        source_store = InMemoryPostgres()
        source_store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="restore-op",
                memory_id="restore-memory",
                content="restored serving content",
            )
        )
        builder = ProjectionManager()
        candidate = builder.build_candidate(source_store)
        metadata = {
            "generation_id": candidate.generation_id,
            "source_sequence": candidate.source_sequence,
            "collection_name": "restore-collection",
            "manifest": candidate.manifest,
            "manifest_hash": __import__("hashlib").sha256(
                __import__("mempalace_atrium.hashing", fromlist=["canonical_json"])
                .canonical_json(candidate.manifest)
                .encode("utf-8")
            ).hexdigest(),
            "created_at": candidate.created_at,
            "validated_at": candidate.created_at,
            "promoted_at": candidate.created_at,
        }

        restored = ProjectionManager()
        self.assertTrue(restored.restore_serving_generation(source_store, metadata=metadata))
        serving = restored.serving_generation()
        self.assertIsNotNone(serving)
        self.assertEqual(serving.generation_id, candidate.generation_id)
        self.assertEqual(serving.source_sequence, candidate.source_sequence)
        self.assertEqual(serving.records, candidate.records)

    def test_manifest_mismatch_keeps_projection_degraded(self) -> None:
        store = InMemoryPostgres()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="restore-mismatch-op",
                memory_id="restore-mismatch-memory",
                content="canonical content",
            )
        )
        candidate = ProjectionManager().build_candidate(store)
        metadata = {
            "generation_id": candidate.generation_id,
            "source_sequence": candidate.source_sequence,
            "manifest": {},
            "manifest_hash": "0" * 64,
        }

        restored = ProjectionManager()
        self.assertFalse(restored.restore_serving_generation(store, metadata=metadata))
        self.assertIsNone(restored.serving_generation())
        api = MemoryAPI(store, restored)
        self.assertTrue(api.memory_search("canonical").degraded)
        self.assertEqual(api.memory_search("canonical").freshness_status, "unavailable")

    def test_manifest_hash_mismatch_is_not_restored(self) -> None:
        store = InMemoryPostgres()
        store.submit(
            __import__("mempalace_atrium.models", fromlist=["SubmitRequest"]).SubmitRequest(
                operation_id="restore-hash-mismatch-op",
                memory_id="restore-hash-mismatch-memory",
                content="canonical content",
            )
        )
        candidate = ProjectionManager().build_candidate(store)
        metadata = {
            "generation_id": candidate.generation_id,
            "source_sequence": candidate.source_sequence,
            "manifest": candidate.manifest,
            "manifest_hash": "0" * 64,
        }

        self.assertIsNone(ProjectionManager().restore_serving_generation(store, metadata))


if __name__ == "__main__":
    unittest.main()
