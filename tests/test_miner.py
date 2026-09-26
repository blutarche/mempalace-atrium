from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from mempalace_atrium.api import MemoryAPI
from mempalace_atrium.http import create_server
from mempalace_atrium.miner import ProjectMiner, ProjectScanner
from mempalace_atrium.miner_cli import AtriumClient, main as miner_main
from mempalace_atrium.projection import ProjectionManager
from mempalace_atrium.store import InMemoryPostgres


def test_scanner_respects_gitignore_and_secret_boundaries(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("ignored/\n*.generated\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("keep me", encoding="utf-8")
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored" / "no.md").write_text("skip me", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / ".gitignore").write_text("drafts/\n", encoding="utf-8")
    (tmp_path / "docs" / "keep.md").write_text("keep me too", encoding="utf-8")
    (tmp_path / "docs" / "drafts").mkdir()
    (tmp_path / "docs" / "drafts" / "no.md").write_text("skip me", encoding="utf-8")
    (tmp_path / "skip.env").write_text("TOKEN=secret", encoding="utf-8")
    (tmp_path / "notes.generated").write_text("skip me", encoding="utf-8")
    (tmp_path / ".runtime").mkdir()
    (tmp_path / ".runtime" / "state.json").write_text("skip me", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "package.js").write_text("skip me", encoding="utf-8")

    if hasattr(os, "symlink"):
        outside = tmp_path.parent / "atrium-miner-outside.md"
        outside.write_text("outside", encoding="utf-8")
        (tmp_path / "link.md").symlink_to(outside)
        outside.unlink()

    files = list(ProjectScanner(tmp_path).scan())

    assert [item.relative_path for item in files] == ["README.md", "docs/keep.md"]
    assert files[0].content == "keep me"
    assert len(files[0].source_sha256) == 64


def test_scanner_chunks_are_stable_and_bounded(tmp_path: Path) -> None:
    source = tmp_path / "doc.md"
    source.write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")

    first = list(ProjectScanner(tmp_path, max_chunk_chars=8).scan())
    second = list(ProjectScanner(tmp_path, max_chunk_chars=8).scan())

    assert [item.chunk_index for item in first] == list(range(len(first)))
    assert all(len(item.content) <= 8 for item in first)
    assert [(item.memory_id, item.operation_id, item.content) for item in first] == [
        (item.memory_id, item.operation_id, item.content) for item in second
    ]
    assert all(item.chunk_count == len(first) for item in first)


def test_scanner_rejects_root_file_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "atrium-miner-outside.md"
    outside.write_text("outside", encoding="utf-8")
    link = tmp_path / "escape.md"
    link.symlink_to(outside)

    assert list(ProjectScanner(tmp_path).scan()) == []

    outside.unlink()


def test_batch_submit_accepts_explicit_miner_ids_and_replays_safely(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("one\ntwo\n", encoding="utf-8")
    chunks = ProjectScanner(tmp_path, max_chunk_chars=4).scan()
    api = MemoryAPI(InMemoryPostgres(), ProjectionManager())

    first = api.memory_submit_batch([chunk.memory_item() for chunk in chunks])
    second = api.memory_submit_batch([chunk.memory_item() for chunk in chunks])

    assert first["accepted"] == 2
    assert first["replayed"] == 0
    assert first["errors"] == []
    assert second["accepted"] == 0
    assert second["replayed"] == 2
    assert second["errors"] == []


def test_batch_submit_rejects_an_oversized_batch_before_writing() -> None:
    api = MemoryAPI(InMemoryPostgres(), ProjectionManager())
    items = [
        {
            "operation_id": f"operation-{index}",
            "memory_id": f"memory-{index}",
            "content": "content",
        }
        for index in range(65)
    ]

    with pytest.raises(ValueError, match="batch size"):
        api.memory_submit_batch(items)
    assert api.store.current_records() == []


def test_project_miner_is_idempotent_and_tombstones_deleted_files(tmp_path: Path) -> None:
    source = tmp_path / "README.md"
    source.write_text("first version\n", encoding="utf-8")
    state_path = tmp_path / ".mempalace" / "manifest.json"
    api = MemoryAPI(InMemoryPostgres(), ProjectionManager())

    first = ProjectMiner(
        ProjectScanner(tmp_path, max_chunk_chars=100),
        api.memory_submit_batch,
        state_path=state_path,
    ).mine()
    second = ProjectMiner(
        ProjectScanner(tmp_path, max_chunk_chars=100),
        api.memory_submit_batch,
        state_path=state_path,
    ).mine()
    first_memory_id = ProjectScanner(tmp_path, max_chunk_chars=100).scan()[0].memory_id

    assert first.files_changed == 1
    assert first.chunks_accepted == 1
    assert second.files_unchanged == 1
    assert second.chunks_accepted == 0
    assert second.chunks_replayed == 0

    source.write_text("second version\n", encoding="utf-8")
    changed = ProjectMiner(
        ProjectScanner(tmp_path, max_chunk_chars=100),
        api.memory_submit_batch,
        state_path=state_path,
    ).mine()
    assert changed.files_changed == 1
    assert changed.chunks_accepted == 1
    assert api.store.get_memory(first_memory_id).revision == 2

    source.unlink()
    deleted = ProjectMiner(
        ProjectScanner(tmp_path, max_chunk_chars=100),
        api.memory_submit_batch,
        state_path=state_path,
    ).mine()
    assert deleted.files_removed == 1
    assert deleted.tombstones == 1
    assert api.store.get_memory(first_memory_id).tombstone is True


def test_project_miner_dry_run_does_not_write_or_create_manifest(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("preview only", encoding="utf-8")
    state_path = tmp_path / ".mempalace" / "manifest.json"
    calls: list[list[dict[str, object]]] = []

    result = ProjectMiner(
        ProjectScanner(tmp_path),
        lambda items: calls.append(items) or {"accepted": len(items), "replayed": 0, "results": [], "errors": []},
        state_path=state_path,
    ).mine(dry_run=True)

    assert result.dry_run is True
    assert result.chunks_planned == 1
    assert calls == []
    assert not state_path.exists()


def test_project_miner_rejects_an_incomplete_success_response(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("must not checkpoint", encoding="utf-8")
    state_path = tmp_path / ".mempalace" / "manifest.json"

    result = ProjectMiner(
        ProjectScanner(tmp_path),
        lambda _items: {"accepted": 0, "replayed": 0, "results": [], "errors": []},
        state_path=state_path,
    ).mine()

    assert result.errors == [{"source_file": "README.md", "code": "INCOMPLETE_BATCH_RESPONSE"}]
    assert not state_path.exists()


def test_project_miner_does_not_tombstone_a_present_but_unscannable_file(tmp_path: Path) -> None:
    source = tmp_path / "README.md"
    source.write_text("small", encoding="utf-8")
    state_path = tmp_path / ".mempalace" / "manifest.json"
    api = MemoryAPI(InMemoryPostgres(), ProjectionManager())
    memory_id = ProjectScanner(tmp_path).scan()[0].memory_id
    ProjectMiner(
        ProjectScanner(tmp_path),
        api.memory_submit_batch,
        state_path=state_path,
    ).mine()

    source.write_bytes(b"x" * 100)
    result = ProjectMiner(
        ProjectScanner(tmp_path, max_file_bytes=10),
        api.memory_submit_batch,
        state_path=state_path,
    ).mine()

    assert result.files_removed == 0
    assert result.errors == [{"source_file": "README.md", "code": "SOURCE_NOT_SCANNED"}]
    assert api.store.get_memory(memory_id).tombstone is False


def test_project_miner_resumes_after_a_failed_batch(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("one\ntwo\n", encoding="utf-8")
    state_path = tmp_path / ".mempalace" / "manifest.json"
    api = MemoryAPI(InMemoryPostgres(), ProjectionManager())
    calls = 0

    def fail_once(items: list[dict[str, object]]) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 2:
            return {"accepted": 0, "replayed": 0, "results": [], "errors": [{"code": "QUEUE_FULL"}]}
        return api.memory_submit_batch(items)

    interrupted = ProjectMiner(
        ProjectScanner(tmp_path, max_chunk_chars=4),
        fail_once,
        state_path=state_path,
        batch_size=1,
    ).mine()
    assert interrupted.errors == [{"code": "QUEUE_FULL"}]
    assert not state_path.exists()

    resumed = ProjectMiner(
        ProjectScanner(tmp_path, max_chunk_chars=4),
        api.memory_submit_batch,
        state_path=state_path,
        batch_size=1,
    ).mine()
    assert resumed.errors == []
    assert resumed.chunks_accepted == 1
    assert resumed.chunks_replayed == 1


def test_atrium_client_submits_batches_over_authenticated_mcp(tmp_path: Path) -> None:
    api = MemoryAPI(InMemoryPostgres(), ProjectionManager())
    server = create_server(api, port=0, bearer_token="t" * 32)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = AtriumClient(
            f"http://127.0.0.1:{server.server_port}",
            token_file=tmp_path / "token",
        )
        (tmp_path / "token").write_text("t" * 32, encoding="utf-8")
        os.chmod(tmp_path / "token", 0o600)

        response = client.submit_batch(
            [
                {
                    "operation_id": "client-op",
                    "memory_id": "client-memory",
                    "content": "transport content",
                    "metadata": {"source_file": "README.md"},
                }
            ]
        )

        assert response["accepted"] == 1
        assert api.store.get_memory("client-memory").content == "transport content"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_miner_cli_runs_project_import_and_reports_json(tmp_path: Path, capsys) -> None:
    (tmp_path / "README.md").write_text("CLI content", encoding="utf-8")
    token_file = tmp_path.parent / "atrium-miner-test-token"
    token_file.write_text("t" * 32, encoding="utf-8")
    os.chmod(token_file, 0o600)
    api = MemoryAPI(InMemoryPostgres(), ProjectionManager())
    server = create_server(api, port=0, bearer_token="t" * 32)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        exit_code = miner_main(
            [
                str(tmp_path),
                "--endpoint",
                f"http://127.0.0.1:{server.server_port}",
                "--token-file",
                str(token_file),
            ]
        )
        report = capsys.readouterr()
        assert exit_code == 0
        assert '"chunks_accepted": 1' in report.out
        assert '"errors": []' in report.out
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        token_file.unlink()
