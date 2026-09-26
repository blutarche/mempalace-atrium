from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .miner import (
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_MAX_CHUNKS_PER_FILE,
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_ROOM,
    ProjectMiner,
    ProjectScanner,
)
from .secret_files import read_owner_secret_file


class AtriumClientError(RuntimeError):
    """Safe, source-content-free CLI transport error."""


class AtriumClient:
    """Small authenticated JSON-RPC client for the Atrium MCP adapter."""

    def __init__(
        self,
        endpoint: str,
        *,
        token_file: str | os.PathLike[str],
        timeout_seconds: float = 30.0,
    ) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("endpoint must be an HTTP or HTTPS URL")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.endpoint = endpoint.rstrip("/") + "/mcp"
        self.token_file = Path(token_file).expanduser()
        self.timeout_seconds = timeout_seconds

    def submit_batch(self, items: list[Mapping[str, Any]]) -> Mapping[str, Any]:
        return self.call_tool("memory_submit_batch", {"items": items})

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        token = read_owner_secret_file(self.token_file, label="Atrium MCP token")
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": "atrium-miner",
                "method": "tools/call",
                "params": {"name": name, "arguments": dict(arguments)},
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        request = Request(
            self.endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read())
        except HTTPError as exc:
            exc.read()
            if exc.code == 401:
                raise AtriumClientError("Atrium authentication failed") from exc
            raise AtriumClientError(f"Atrium HTTP request failed ({exc.code})") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise AtriumClientError("Atrium endpoint is unavailable") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AtriumClientError("Atrium returned invalid JSON") from exc
        if not isinstance(body, dict):
            raise AtriumClientError("Atrium returned an invalid JSON-RPC response")
        if "error" in body:
            raise AtriumClientError("Atrium returned a JSON-RPC error")
        result = body.get("result")
        if not isinstance(result, dict):
            raise AtriumClientError("Atrium returned no tool result")
        structured = result.get("structuredContent")
        if not isinstance(structured, dict):
            raise AtriumClientError("Atrium returned an invalid tool result")
        return structured


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value cannot be negative")
    return parsed


def _include_values(values: list[str]) -> list[str]:
    included: list[str] = []
    for value in values:
        included.extend(part.strip() for part in value.split(",") if part.strip())
    return included


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mine a project into MemPalace Atrium")
    parser.add_argument("root", type=Path, help="project directory to mine")
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("MEMPALACE_ATRIUM_ENDPOINT", "http://127.0.0.1:8765"),
    )
    parser.add_argument("--token-file", default=os.environ.get("MEMPALACE_ATRIUM_MCP_TOKEN_FILE"))
    parser.add_argument("--project-id")
    parser.add_argument("--wing")
    parser.add_argument("--room", default=DEFAULT_ROOM)
    parser.add_argument("--state-file", type=Path)
    parser.add_argument("--batch-size", type=_positive_int, default=32)
    parser.add_argument("--max-chunk-chars", type=_positive_int, default=DEFAULT_MAX_CHUNK_CHARS)
    parser.add_argument("--max-file-bytes", type=_positive_int, default=DEFAULT_MAX_FILE_BYTES)
    parser.add_argument(
        "--max-chunks-per-file",
        type=_nonnegative_int,
        default=DEFAULT_MAX_CHUNKS_PER_FILE,
    )
    parser.add_argument("--include-ignored", action="append", default=[])
    parser.add_argument("--no-gitignore", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        root = args.root.expanduser().resolve()
        state_file = args.state_file or root / ".mempalace" / "atrium-miner-manifest.json"
        scanner = ProjectScanner(
            root,
            project_id=args.project_id,
            wing=args.wing,
            room=args.room,
            respect_gitignore=not args.no_gitignore,
            include_ignored=_include_values(args.include_ignored),
            max_chunk_chars=args.max_chunk_chars,
            max_file_bytes=args.max_file_bytes,
            max_chunks_per_file=args.max_chunks_per_file,
        )
        if args.dry_run:
            submit_batch = lambda _items: {
                "accepted": 0,
                "replayed": 0,
                "results": [],
                "errors": [],
            }
        else:
            if not args.token_file:
                parser.error("--token-file or MEMPALACE_ATRIUM_MCP_TOKEN_FILE is required")
            submit_batch = AtriumClient(
                args.endpoint,
                token_file=args.token_file,
            ).submit_batch
        result = ProjectMiner(
            scanner,
            submit_batch,
            state_path=state_file,
            batch_size=args.batch_size,
            on_progress=lambda message: print(message, file=sys.stderr),
        ).mine(dry_run=args.dry_run)
        print(json.dumps(asdict(result), ensure_ascii=False, sort_keys=True))
        return 0 if not result.errors else 1
    except (AtriumClientError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
