from __future__ import annotations

import os
import stat
from pathlib import Path


def read_owner_secret_file(path: str | os.PathLike[str], *, label: str) -> str:
    """Read one nonempty, owner-only secret without exposing its value.

    Live entrypoints use a pathname rather than a command-line secret. The
    caller must pass a regular file owned by the current user with no group or
    other permissions.
    """

    secret_path = Path(path)
    try:
        metadata = secret_path.stat()
    except OSError as exc:
        raise ValueError(f"{label} file is unavailable") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{label} path must be a regular file")
    if metadata.st_uid != os.getuid():
        raise ValueError(f"{label} file must be owned by the current user")
    if stat.S_IMODE(metadata.st_mode) & 0o077:
        raise ValueError(f"{label} file must not grant group or other access")
    try:
        value = secret_path.read_text(encoding="utf-8").rstrip("\r\n")
    except OSError as exc:
        raise ValueError(f"{label} file is unreadable") from exc
    if not value:
        raise ValueError(f"{label} file is empty")
    return value
