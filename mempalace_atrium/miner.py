from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping


MINER_VERSION = "atrium-project-miner-v1"
DEFAULT_ROOM = "project-files"
DEFAULT_MAX_CHUNK_CHARS = 4_000
DEFAULT_MAX_FILE_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_CHUNKS_PER_FILE = 50_000

_ALLOWED_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".css",
    ".csv",
    ".go",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".jsx",
    ".json",
    ".md",
    ".m",
    ".mm",
    ".py",
    ".r",
    ".rb",
    ".rs",
    ".rst",
    ".sh",
    ".sql",
    ".swift",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
    ".zsh",
}
_ALLOWED_FILENAMES = {
    "CHANGELOG",
    "CHANGELOG.md",
    "CONTRIBUTING",
    "CONTRIBUTING.md",
    "Dockerfile",
    "LICENSE",
    "LICENSE.md",
    "Makefile",
    "README",
    "README.md",
    "Taskfile",
    "Taskfile.yml",
}
_EXCLUDED_DIRECTORIES = {
    ".git",
    ".hg",
    ".mempalace",
    ".pytest_cache",
    ".runtime",
    ".svn",
    ".tox",
    ".tools",
    ".venv",
    ".vscode",
    "DerivedData",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
}
_SECRET_SUFFIXES = {".env", ".key", ".pem", ".p12", ".pfx", ".secret", ".secrets"}
_SECRET_NAMES = {
    "authorized_keys",
    "credentials",
    "credentials.json",
    "id_rsa",
    "id_rsa.pub",
    "known_hosts",
    "secrets",
}


@dataclass(frozen=True)
class FileChunk:
    """One deterministic, bounded memory candidate from a project file."""

    project_id: str
    relative_path: str
    content: str
    source_sha256: str
    file_size_bytes: int
    chunk_index: int
    chunk_count: int
    memory_id: str
    operation_id: str
    wing: str
    room: str
    miner_version: str = MINER_VERSION

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "wing": self.wing,
            "room": self.room,
            "source_file": self.relative_path,
            "source_sha256": self.source_sha256,
            "chunk_index": self.chunk_index,
            "chunk_count": self.chunk_count,
            "file_size_bytes": self.file_size_bytes,
            "project_id": self.project_id,
            "miner_version": self.miner_version,
        }

    def memory_item(self) -> dict[str, object]:
        """Return the explicit canonical-submit payload for this chunk."""
        return {
            "memory_id": self.memory_id,
            "operation_id": self.operation_id,
            "content": self.content,
            "metadata": self.metadata,
            "tombstone": False,
            "extractor_version": self.miner_version,
        }


@dataclass
class MineResult:
    """Counters and safe errors returned by one project-mining run."""

    files_scanned: int = 0
    files_changed: int = 0
    files_unchanged: int = 0
    files_removed: int = 0
    chunks_planned: int = 0
    chunks_accepted: int = 0
    chunks_replayed: int = 0
    tombstones: int = 0
    errors: list[dict[str, object]] = field(default_factory=list)
    dry_run: bool = False


@dataclass(frozen=True)
class _FilePlan:
    relative_path: str
    chunks: tuple[FileChunk, ...] = ()
    tombstones: tuple[dict[str, object], ...] = ()
    removed: bool = False

    @property
    def items(self) -> list[Mapping[str, Any]]:
        items: list[Mapping[str, Any]] = []
        items.extend(chunk.memory_item() for chunk in self.chunks)
        items.extend(self.tombstones)
        return items


class ProjectMiner:
    """Run a deterministic scanner against a canonical batch-submit seam."""

    def __init__(
        self,
        scanner: "ProjectScanner",
        submit_batch: Callable[[list[Mapping[str, Any]]], Mapping[str, Any]],
        *,
        state_path: str | os.PathLike[str],
        batch_size: int = 32,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.scanner = scanner
        self.submit_batch = submit_batch
        self.state_path = Path(state_path).expanduser()
        self.batch_size = batch_size
        self.on_progress = on_progress

    def mine(self, *, dry_run: bool = False) -> MineResult:
        chunks = self.scanner.scan()
        current_by_file: dict[str, list[FileChunk]] = {}
        for chunk in chunks:
            current_by_file.setdefault(chunk.relative_path, []).append(chunk)
        manifest = self._load_manifest()
        old_files = manifest["files"]
        plans: list[_FilePlan] = []
        result = MineResult(files_scanned=len(current_by_file), dry_run=dry_run)

        for relative_path in sorted(current_by_file):
            current_chunks = tuple(current_by_file[relative_path])
            previous = old_files.get(relative_path)
            if self._is_unchanged(previous, current_chunks):
                result.files_unchanged += 1
                continue
            result.files_changed += 1
            old_chunk_ids = self._chunk_ids(previous)
            tombstones = tuple(
                self._tombstone_item(relative_path, previous, memory_id, index)
                for index, memory_id in enumerate(old_chunk_ids[len(current_chunks) :], start=len(current_chunks))
            )
            plans.append(_FilePlan(relative_path, current_chunks, tombstones))

        for relative_path in sorted(set(old_files) - set(current_by_file)):
            previous = old_files[relative_path]
            source_path = self.scanner.root / Path(relative_path)
            if source_path.exists() or source_path.is_symlink():
                result.errors.append(
                    {"source_file": relative_path, "code": "SOURCE_NOT_SCANNED"}
                )
                continue
            old_chunk_ids = self._chunk_ids(previous)
            result.files_removed += 1
            plans.append(
                _FilePlan(
                    relative_path,
                    tombstones=tuple(
                        self._tombstone_item(relative_path, previous, memory_id, index)
                        for index, memory_id in enumerate(old_chunk_ids)
                    ),
                    removed=True,
                )
            )

        result.chunks_planned = sum(len(plan.items) for plan in plans)
        if result.errors:
            return result
        if dry_run:
            return result

        for plan in plans:
            self._progress(f"mining {plan.relative_path}")
            try:
                for start in range(0, len(plan.items), self.batch_size):
                    batch = plan.items[start : start + self.batch_size]
                    response = self.submit_batch(batch)
                    if not isinstance(response, Mapping):
                        raise ValueError("batch submit returned a non-object response")
                    errors = response.get("errors") or []
                    if errors:
                        if isinstance(errors, list):
                            result.errors.extend(
                                error for error in errors if isinstance(error, dict)
                            )
                        else:
                            result.errors.append({"code": "SUBMIT_FAILED"})
                        return result
                    accepted = _as_count(response.get("accepted"))
                    replayed = _as_count(response.get("replayed"))
                    if accepted + replayed != len(batch):
                        result.errors.append(
                            {
                                "source_file": plan.relative_path,
                                "code": "INCOMPLETE_BATCH_RESPONSE",
                            }
                        )
                        return result
                    result.chunks_accepted += accepted
                    result.chunks_replayed += replayed
            except Exception as exc:
                result.errors.append({"source_file": plan.relative_path, "code": type(exc).__name__})
                return result
            result.tombstones += len(plan.tombstones)
            if plan.removed:
                old_files.pop(plan.relative_path, None)
            else:
                old_files[plan.relative_path] = self._manifest_entry(plan.chunks)
            self._save_manifest(manifest)
        return result

    def _load_manifest(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"version": 1, "project_id": self.scanner.project_id, "files": {}}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid miner manifest: {self.state_path}") from exc
        if not isinstance(raw, dict) or raw.get("version") != 1:
            raise ValueError("unsupported miner manifest version")
        if raw.get("project_id") != self.scanner.project_id:
            raise ValueError("miner manifest belongs to a different project")
        files = raw.get("files")
        if not isinstance(files, dict):
            raise ValueError("miner manifest files must be an object")
        return raw

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.state_path.name}.",
            suffix=".tmp",
            dir=self.state_path.parent,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary_name, 0o600)
            os.replace(temporary_name, self.state_path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @staticmethod
    def _is_unchanged(previous: Any, chunks: tuple[FileChunk, ...]) -> bool:
        if not isinstance(previous, Mapping) or not chunks:
            return False
        return (
            previous.get("source_sha256") == chunks[0].source_sha256
            and previous.get("chunk_ids") == [chunk.memory_id for chunk in chunks]
        )

    @staticmethod
    def _chunk_ids(previous: Any) -> list[str]:
        if not isinstance(previous, Mapping):
            return []
        values = previous.get("chunk_ids")
        return [value for value in values if isinstance(value, str)] if isinstance(values, list) else []

    def _manifest_entry(self, chunks: tuple[FileChunk, ...]) -> dict[str, object]:
        first = chunks[0]
        return {
            "source_sha256": first.source_sha256,
            "file_size_bytes": first.file_size_bytes,
            "chunk_ids": [chunk.memory_id for chunk in chunks],
            "chunk_metadata": [chunk.metadata for chunk in chunks],
        }

    def _tombstone_item(
        self,
        relative_path: str,
        previous: Any,
        memory_id: str,
        chunk_index: int,
    ) -> dict[str, object]:
        old_metadata: dict[str, object] = {
            "wing": self.scanner.wing,
            "room": self.scanner.room,
            "source_file": relative_path,
            "project_id": self.scanner.project_id,
            "chunk_index": chunk_index,
            "tombstone": True,
            "miner_version": MINER_VERSION,
        }
        if isinstance(previous, Mapping):
            metadata_values = previous.get("chunk_metadata")
            if isinstance(metadata_values, list) and chunk_index < len(metadata_values):
                candidate = metadata_values[chunk_index]
                if isinstance(candidate, Mapping):
                    old_metadata.update(candidate)
        source_sha256 = str(old_metadata.get("source_sha256", ""))
        operation_key = "\0".join(
            [self.scanner.project_id, relative_path, str(chunk_index), memory_id, source_sha256]
        ).encode("utf-8")
        return {
            "memory_id": memory_id,
            "operation_id": "atrium-mine-tombstone-" + hashlib.sha256(operation_key).hexdigest(),
            "content": "",
            "metadata": old_metadata,
            "tombstone": True,
            "extractor_version": MINER_VERSION,
        }

    def _progress(self, message: str) -> None:
        if self.on_progress is not None:
            self.on_progress(message)


def _as_count(value: Any) -> int:
    return value if isinstance(value, int) and value >= 0 else 0


class ProjectScanner:
    """Scan safe project text files into stable, bounded chunks."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        project_id: str | None = None,
        wing: str | None = None,
        room: str = DEFAULT_ROOM,
        respect_gitignore: bool = True,
        include_ignored: Iterable[str] = (),
        max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        max_chunks_per_file: int = DEFAULT_MAX_CHUNKS_PER_FILE,
    ) -> None:
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError(f"project root is not a directory: {resolved}")
        if max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be positive")
        if max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be positive")
        if max_chunks_per_file < 0:
            raise ValueError("max_chunks_per_file cannot be negative")
        self.root = resolved
        self.project_id = project_id or resolved.name or "project"
        self.wing = wing or self.project_id
        self.room = room
        if not self.wing.strip() or not self.room.strip():
            raise ValueError("wing and room must be non-empty")
        self.respect_gitignore = respect_gitignore
        self.include_ignored = {
            self._normalize_relative(value)
            for value in include_ignored
            if str(value).strip()
        }
        self.max_chunk_chars = max_chunk_chars
        self.max_file_bytes = max_file_bytes
        self.max_chunks_per_file = max_chunks_per_file
        self._gitignore_rules = self._read_gitignore()

    def scan(self) -> list[FileChunk]:
        chunks: list[FileChunk] = []
        for path in sorted(self.root.rglob("*"), key=lambda item: item.as_posix()):
            if path.is_symlink() or not path.is_file():
                continue
            relative_path = self._normalize_relative(path.relative_to(self.root).as_posix())
            if not self._should_scan(relative_path):
                continue
            chunks.extend(self._scan_file(path, relative_path))
        return chunks

    def _scan_file(self, path: Path, relative_path: str) -> list[FileChunk]:
        try:
            data = path.read_bytes()
        except OSError:
            return []
        if len(data) > self.max_file_bytes or b"\x00" in data:
            return []
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError:
            return []
        pieces = _split_text(content, self.max_chunk_chars)
        if not pieces or (
            self.max_chunks_per_file and len(pieces) > self.max_chunks_per_file
        ):
            return []
        source_sha256 = hashlib.sha256(data).hexdigest()
        chunk_count = len(pieces)
        return [
            FileChunk(
                project_id=self.project_id,
                relative_path=relative_path,
                content=piece,
                source_sha256=source_sha256,
                file_size_bytes=len(data),
                chunk_index=index,
                chunk_count=chunk_count,
                memory_id=_memory_id(self.project_id, relative_path, index),
                operation_id=_operation_id(
                    self.project_id,
                    relative_path,
                    index,
                    source_sha256,
                    piece,
                ),
                wing=self.wing,
                room=self.room,
            )
            for index, piece in enumerate(pieces)
        ]

    def _should_scan(self, relative_path: str) -> bool:
        parts = Path(relative_path).parts
        if any(part in _EXCLUDED_DIRECTORIES for part in parts[:-1]):
            return False
        name = parts[-1]
        if name.startswith(".") or _is_secret_name(name):
            return False
        if not _is_text_filename(name):
            return False
        if self._is_ignored(relative_path) and not self._is_explicitly_included(relative_path):
            return False
        return True

    def _is_explicitly_included(self, relative_path: str) -> bool:
        return any(
            relative_path == candidate or relative_path.startswith(candidate + "/")
            for candidate in self.include_ignored
        )

    def _read_gitignore(self) -> list[tuple[str, bool, str]]:
        if not self.respect_gitignore:
            return []
        rules: list[tuple[str, bool, str]] = []
        ignore_files = sorted(self.root.rglob(".gitignore"), key=lambda item: item.as_posix())
        for path in ignore_files:
            if path.is_symlink() or not path.is_file():
                continue
            try:
                base = path.parent.relative_to(self.root).as_posix()
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError, ValueError):
                continue
            if base == ".":
                base = ""
            for raw_line in lines:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                negated = line.startswith("!")
                if negated:
                    line = line[1:]
                if line.endswith("/"):
                    line = line[:-1]
                if line:
                    rules.append((base, negated, line.lstrip("/")))
        return rules

    def _is_ignored(self, relative_path: str) -> bool:
        ignored = False
        for base, negated, pattern in self._gitignore_rules:
            if base:
                if not relative_path.startswith(base + "/"):
                    continue
                scoped_path = relative_path[len(base) + 1 :]
            else:
                scoped_path = relative_path
            if _gitignore_matches(pattern, scoped_path):
                ignored = not negated
        return ignored

    @staticmethod
    def _normalize_relative(value: str) -> str:
        normalized = value.replace("\\", "/")
        return normalized[2:] if normalized.startswith("./") else normalized


def _is_text_filename(name: str) -> bool:
    return name in _ALLOWED_FILENAMES or Path(name).suffix.lower() in _ALLOWED_SUFFIXES


def _is_secret_name(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered in _SECRET_NAMES
        or lowered.startswith(".env")
        or Path(lowered).suffix in _SECRET_SUFFIXES
    )


def _gitignore_matches(pattern: str, relative_path: str) -> bool:
    if pattern.startswith("**/"):
        pattern = pattern[3:]
    if "/" in pattern:
        return fnmatch.fnmatchcase(relative_path, pattern) or any(
            fnmatch.fnmatchcase("/".join(Path(relative_path).parts[:index]), pattern)
            for index in range(1, len(Path(relative_path).parts))
        )
    return any(fnmatch.fnmatchcase(part, pattern) for part in Path(relative_path).parts)


def _split_text(content: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for line in content.splitlines(keepends=True):
        if len(line) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(
                line[index : index + max_chars]
                for index in range(0, len(line), max_chars)
            )
            continue
        if current and len(current) + len(line) > max_chars:
            pieces.append(current)
            current = ""
        current += line
    if current:
        pieces.append(current)
    if not pieces and content:
        pieces = [content[index : index + max_chars] for index in range(0, len(content), max_chars)]
    return pieces


def _memory_id(project_id: str, relative_path: str, chunk_index: int) -> str:
    key = f"{project_id}\0{relative_path}\0{chunk_index}".encode("utf-8")
    return "drawer_" + hashlib.sha256(key).hexdigest()[:32]


def _operation_id(
    project_id: str,
    relative_path: str,
    chunk_index: int,
    source_sha256: str,
    content: str,
) -> str:
    content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
    key = "\0".join(
        [project_id, relative_path, str(chunk_index), source_sha256, content_sha256]
    ).encode("utf-8")
    return "atrium-mine-" + hashlib.sha256(key).hexdigest()
