from __future__ import annotations

import json
import socket
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from mempalace_atrium.qdrant import QdrantProjectionBackend, _QdrantNotFound


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "_Server"

    def setup(self) -> None:
        super().setup()
        with self.server.lock:
            self.server.client_ports.append(self.client_address[1])
            self.server.sockets.append(self.connection)

    def log_message(self, *args: Any) -> None:
        pass

    def _reply(self, status: int, payload: dict[str, Any], location: str | None = None) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if location:
            self.send_header("Location", location)
        self.end_headers()
        self.wfile.write(body)

    def _handle(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        with self.server.lock:
            self.server.paths.append(self.path)
        if self.path.endswith("/missing"):
            self._reply(404, {"status": "not found"})
        elif self.path.endswith("/boom"):
            self._reply(500, {"status": "boom"})
        elif self.path.endswith("/redirect"):
            self._reply(302, {}, location="/prefix/ok")
        elif self.path.endswith("/echo"):
            self._reply(200, {"result": json.loads(body)})
        else:
            self._reply(200, {"result": "ok"})

    do_GET = do_POST = do_PUT = _handle


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # The default backlog of 5 lets macOS reset connections under 8 parallel clients.
    request_queue_size = 64

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.lock = threading.Lock()
        self.client_ports: list[int] = []
        self.sockets: list[socket.socket] = []
        self.paths: list[str] = []

    def drop_connections(self) -> None:
        with self.lock:
            sockets, self.sockets = self.sockets, []
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class QdrantConnectionPoolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _Server()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        port = self.server.server_address[1]
        self.backend = QdrantProjectionBackend(f"http://127.0.0.1:{port}/prefix", api_key="k")
        self.addCleanup(self.backend.close)

    def test_sequential_requests_reuse_one_connection(self) -> None:
        self.backend._request("GET", "/ok")
        self.backend._request("POST", "/echo", body={"a": 1})
        self.assertEqual(len(set(self.server.client_ports)), 1)
        self.assertEqual(self.server.paths, ["/prefix/ok", "/prefix/echo"])

    def test_stale_idle_connection_is_retried_once(self) -> None:
        self.backend._request("GET", "/ok")
        self.server.drop_connections()
        time.sleep(0.1)
        self.assertEqual(self.backend._request("GET", "/ok"), {"result": "ok"})
        self.assertEqual(len(set(self.server.client_ports)), 2)

    def test_error_statuses(self) -> None:
        with self.assertRaises(_QdrantNotFound):
            self.backend._request("GET", "/missing")
        with self.assertRaises(RuntimeError) as boom:
            self.backend._request("GET", "/boom")
        self.assertEqual(str(boom.exception), "Qdrant request GET /boom failed")
        with self.assertRaises(RuntimeError) as redirect:
            self.backend._request("GET", "/redirect")
        self.assertNotIsInstance(redirect.exception, _QdrantNotFound)
        self.assertEqual(str(redirect.exception), "Qdrant request GET /redirect failed")
        self.assertEqual(self.server.paths.count("/prefix/ok"), 0)

    def test_connection_refused_is_runtime_error(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        backend = QdrantProjectionBackend(f"http://127.0.0.1:{port}")
        with self.assertRaisesRegex(RuntimeError, "Qdrant request GET /ok failed: "):
            backend._request("GET", "/ok")

    def test_concurrent_requests_do_not_cross_talk(self) -> None:
        def call(i: int) -> dict[str, Any]:
            return self.backend._request("POST", "/echo", body={"i": i})

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(call, range(64)))
        self.assertEqual(results, [{"result": {"i": i}} for i in range(64)])
        self.assertLessEqual(len(self.backend._idle_connections), 4)

    def test_injected_opener_uses_urlopen_path(self) -> None:
        calls: list[Any] = []

        class _Response:
            def __enter__(self) -> "_Response":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def read(self) -> bytes:
                return b'{"result": "custom"}'

        def opener(request: Any, timeout: float) -> _Response:
            calls.append((request.full_url, timeout))
            return _Response()

        backend = QdrantProjectionBackend("http://127.0.0.1:1/prefix", opener=opener, timeout_seconds=3)
        self.assertEqual(backend._request("GET", "/x"), {"result": "custom"})
        self.assertEqual(calls, [("http://127.0.0.1:1/prefix/x", 3)])
        self.assertEqual(self.server.paths, [])


if __name__ == "__main__":
    unittest.main()
