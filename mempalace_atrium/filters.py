from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def filed_at_matches(value: Any, since: datetime | None, before: datetime | None) -> bool:
    if since is None and before is None:
        return True
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    parsed = parsed.astimezone(timezone.utc)
    return (since is None or parsed >= since) and (before is None or parsed < before)
