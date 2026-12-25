from __future__ import annotations

import argparse
import hmac
import json
import os
import socket
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping

from .api import MemoryAPI
from .compatibility import all_tool_specs
from .embedding import EMBEDDING_SPECS, embedding_spec, load_embedding
from .errors import ProjectionValidationError
from .postgres import PostgresStore
from .projection import ProjectionManager
from .qdrant import (
    DEFAULT_ATRIUM_QDRANT_ALIAS,
    DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
    QdrantProjectionBackend,
    verify_embedding_fingerprint,
)
from .secret_files import read_owner_secret_file


MAX_REQUEST_BYTES = 2 * 1024 * 1024


def touch_wake_file(path: str) -> None:
    """Advance the worker wake file's mtime, creating the file if needed.

    The worker only compares the mtime for inequality, so the value is set
    explicitly from the ns clock rather than left to the filesystem's coarser
    implicit timestamp.
    """
    with open(path, "a"):
        pass
    now = time.time_ns()
    os.utime(path, ns=(now, now))


class AtriumHTTPServer(ThreadingHTTPServer):
    """Private HTTP server carrying a stateless MCP adapter."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        api: MemoryAPI,
        bearer_token: str,
        bearer_principal: str,
        *,
        max_request_bytes: int = MAX_REQUEST_BYTES,
    ) -> None:
        if not bearer_token:
            raise ValueError("a bearer token is required")
        if not bearer_principal:
            raise ValueError("a bearer principal is required")
        self.api = api
        self.bearer_token = bearer_token
        self.bearer_principal = bearer_principal
        self.max_request_bytes = max_request_bytes
        super().__init__(address, _RequestHandler)


def ensure_loopback_host(host: str) -> None:
    """Reject public binds until a separately reviewed private gateway exists."""
    if host == "localhost":
        return
    try:
        address = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)[0][4][0]
    except (OSError, IndexError) as exc:
        raise ValueError("service host must resolve to loopback") from exc
    if address not in {"127.0.0.1", "::1"}:
        raise ValueError("service host must be loopback-only")


def make_server(
    api: MemoryAPI,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    bearer_token: str,
    bearer_principal: str = "mcp",
    max_request_bytes: int = MAX_REQUEST_BYTES,
) -> AtriumHTTPServer:
    ensure_loopback_host(host)
    return AtriumHTTPServer(
        (host, port),
        api,
        bearer_token,
        bearer_principal,
        max_request_bytes=max_request_bytes,
    )


_EMBEDDING_MODEL_CHOICES = ("deterministic", *EMBEDDING_SPECS)


def build_api(
    dsn: str,
    *,
    qdrant_url: str | None = None,
    qdrant_alias: str = DEFAULT_ATRIUM_QDRANT_ALIAS,
    qdrant_collection_prefix: str = DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
    qdrant_api_key: str | None = None,
    embedding_model: str = "deterministic",
    embedding_device: str = "cpu",
    embedding_model_dir: str | None = None,
    tenant_id: str = "mempalace-atrium",
    environment: str = "unspecified",
    worker_wake_file: str | None = None,
) -> MemoryAPI:
    """Build the facade using the configured serving backend's watermark."""
    after_commit = (lambda: touch_wake_file(worker_wake_file)) if worker_wake_file else None
    store = PostgresStore(dsn, after_commit=after_commit)
    store.apply_migrations()
    projection = ProjectionManager()
    if not qdrant_url:
        try:
            metadata = store.serving_generation_candidate_metadata()
            projection.restore_serving_generation(store, metadata)
        except ProjectionValidationError:
            # Canonical reads remain available when the local projection is invalid.
            pass
    if embedding_model != "deterministic" and embedding_model not in EMBEDDING_SPECS:
        raise ValueError(f"embedding_model must be one of {_EMBEDDING_MODEL_CHOICES}")
    if embedding_model_dir and embedding_model == "deterministic":
        raise ValueError("embedding_model_dir requires a real embedding_model")
    semantic_backend = None
    default_embedding_model_version = None
    default_preprocessing_version = None
    if qdrant_url:
        if not qdrant_api_key:
            raise ValueError("a Qdrant collection-scoped token is required")
        serving_state = store.serving_projection_state(qdrant_alias)
        serving_collection = (
            serving_state.get("collection_name") if isinstance(serving_state, dict) else None
        )
        if not isinstance(serving_collection, str) or not serving_collection:
            raise ValueError("a durable Qdrant serving cursor is required")
        vectorizer = None
        if embedding_model != "deterministic":
            verify_embedding_fingerprint(
                serving_state, embedding_spec(embedding_model).model_version
            )
            vectorizer = load_embedding(
                embedding_model, device=embedding_device, model_dir=embedding_model_dir
            )
            default_embedding_model_version = vectorizer.spec.model_version
            default_preprocessing_version = vectorizer.spec.preprocessing_version
        semantic_backend = QdrantProjectionBackend(
            qdrant_url,
            alias=qdrant_alias,
            collection_prefix=qdrant_collection_prefix,
            api_key=qdrant_api_key,
            serving_collection=serving_collection,
            vectorizer=vectorizer,
        )
    return MemoryAPI(
        store,
        projection,
        semantic_backend=semantic_backend,
        default_embedding_model_version=default_embedding_model_version,
        default_preprocessing_version=default_preprocessing_version,
        service_identity={"tenant": tenant_id, "environment": environment},
    )


class _RequestHandler(BaseHTTPRequestHandler):
    server: Any

    def log_message(self, format: str, *args: Any) -> None:
        # Never write authorization headers, request bodies, DSNs, or source
        # content to a default process log.
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/healthz":
            self._send_json(HTTPStatus.OK, {"liveness": "ok"})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/mcp":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        if not self._authorized():
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
            return
        length_header = self.headers.get("Content-Length")
        try:
            length = int(length_header or "-1")
        except ValueError:
            length = -1
        if length < 0 or length > self.server.max_request_bytes:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request_too_large"})
            return
        try:
            request = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, _rpc_error(None, -32700, "Parse error"))
            return
        response = _jsonrpc_response(
            self.server.api,
            request,
            authenticated_principal=self.server.bearer_principal,
        )
        self._send_json(HTTPStatus.OK, response)

    def _authorized(self) -> bool:
        supplied = self.headers.get("Authorization", "")
        expected = f"Bearer {self.server.bearer_token}"
        return hmac.compare_digest(supplied, expected)

    def _send_json(self, status: HTTPStatus, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _jsonrpc_response(
    api: MemoryAPI,
    request: Any,
    *,
    authenticated_principal: str | None = None,
) -> dict[str, Any]:
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return _rpc_error(request.get("id") if isinstance(request, dict) else None, -32600, "Invalid Request")
    request_id = request.get("id")
    method = request.get("method")
    params = request.get("params") or {}
    if not isinstance(method, str) or not isinstance(params, dict):
        return _rpc_error(request_id, -32600, "Invalid Request")
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mempalace-atrium", "version": "0.1.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": _tool_specs()}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return _rpc_error(request_id, -32602, "Invalid tool arguments")
        try:
            result = api.call_tool(
                name,
                arguments,
                authenticated_principal=authenticated_principal,
            )
        except (KeyError, TypeError, ValueError):
            return _rpc_error(request_id, -32602, "Invalid tool arguments")
        except Exception:
            return _rpc_error(request_id, -32000, "Memory service unavailable")
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                "structuredContent": result,
                "isError": bool(isinstance(result, dict) and result.get("ok") is False),
            },
        }
    return _rpc_error(request_id, -32601, "Method not found")


def _tool_specs() -> list[dict[str, Any]]:
    """Return both the current memory API and legacy MemPalace tools."""
    return all_tool_specs()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the private MemPalace Atrium MCP adapter")
    parser.add_argument("--qdrant-url")
    parser.add_argument("--qdrant-alias", default=DEFAULT_ATRIUM_QDRANT_ALIAS)
    parser.add_argument(
        "--qdrant-collection-prefix",
        default=os.environ.get(
            "MEMPALACE_ATRIUM_QDRANT_COLLECTION_PREFIX",
            DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
        ),
    )
    parser.add_argument("--qdrant-api-key-file")
    parser.add_argument("--tenant-id", default=os.environ.get("MEMPALACE_ATRIUM_TENANT"))
    parser.add_argument("--environment", default=os.environ.get("MEMPALACE_ATRIUM_ENVIRONMENT"))
    parser.add_argument(
        "--authenticated-principal",
        default=os.environ.get("MEMPALACE_ATRIUM_PRINCIPAL"),
    )
    parser.add_argument(
        "--embedding-model",
        choices=_EMBEDDING_MODEL_CHOICES,
        default=os.environ.get("MEMPALACE_ATRIUM_EMBEDDING_MODEL", "deterministic"),
    )
    parser.add_argument(
        "--embedding-device",
        default=os.environ.get("MEMPALACE_ATRIUM_EMBEDDING_DEVICE", "cpu"),
    )
    parser.add_argument(
        "--embedding-model-dir",
        default=os.environ.get("MEMPALACE_ATRIUM_EMBEDDING_MODEL_DIR") or None,
    )
    parser.add_argument(
        "--worker-wake-file",
        default=os.environ.get("MEMPALACE_ATRIUM_WORKER_WAKE_FILE"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    dsn = os.environ.get("MEMPALACE_ATRIUM_DSN")
    if not dsn:
        parser.error("MEMPALACE_ATRIUM_DSN must be set in the service environment")
    token = os.environ.get("MEMPALACE_ATRIUM_TOKEN")
    if not token:
        parser.error("MEMPALACE_ATRIUM_TOKEN must be set in the service environment")
    if not args.tenant_id:
        parser.error("--tenant-id or MEMPALACE_ATRIUM_TENANT is required")
    if not args.environment:
        parser.error("--environment or MEMPALACE_ATRIUM_ENVIRONMENT is required")
    if not args.authenticated_principal:
        parser.error("--authenticated-principal or MEMPALACE_ATRIUM_PRINCIPAL is required")
    qdrant_api_key = None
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
    api = build_api(
        dsn,
        qdrant_url=args.qdrant_url,
        qdrant_alias=args.qdrant_alias,
        qdrant_collection_prefix=args.qdrant_collection_prefix,
        qdrant_api_key=qdrant_api_key,
        embedding_model=args.embedding_model,
        embedding_device=args.embedding_device,
        embedding_model_dir=args.embedding_model_dir,
        tenant_id=args.tenant_id,
        environment=args.environment,
        worker_wake_file=args.worker_wake_file,
    )
    server = make_server(
        api,
        host=args.host,
        port=args.port,
        bearer_token=token,
        bearer_principal=args.authenticated_principal,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
