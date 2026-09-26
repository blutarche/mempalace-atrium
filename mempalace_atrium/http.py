"""Compatibility import path for the private HTTP/MCP adapter."""

from .service import AtriumHTTPServer, build_api, ensure_loopback_host, main, make_server


create_server = make_server

__all__ = [
    "AtriumHTTPServer",
    "build_api",
    "create_server",
    "ensure_loopback_host",
    "main",
    "make_server",
]
