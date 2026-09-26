"""Production-shaped PostgreSQL + Qdrant canonical memory service foundation.

The package keeps PostgreSQL canonical and treats indexing as a replaceable
projection. The in-memory adapter is a deterministic test double; it is not a
persistence fallback for production.
"""

from .api import MemoryAPI
from .compatibility import (
    COMPATIBILITY_TOOL_NAMES,
    InMemoryCompatibilityMetadataStore,
    MCPCompatibilityAdapter,
    MEMORY_TOOL_NAMES,
    MemPalaceCompatibilityAdapter,
    PostgresCompatibilityMetadataStore,
)
from .models import (
    MemoryRecord,
    OperationStatus,
    QueueLimits,
    SearchHit,
    SearchResult,
    SubmitResult,
)
from .projection import ProjectionManager
from .store import InMemoryPostgres

__all__ = [
    "COMPATIBILITY_TOOL_NAMES",
    "InMemoryCompatibilityMetadataStore",
    "InMemoryPostgres",
    "MCPCompatibilityAdapter",
    "MEMORY_TOOL_NAMES",
    "MemPalaceCompatibilityAdapter",
    "MemoryAPI",
    "MemoryRecord",
    "OperationStatus",
    "PostgresCompatibilityMetadataStore",
    "ProjectionManager",
    "QueueLimits",
    "SearchHit",
    "SearchResult",
    "SubmitResult",
]

__version__ = "0.1.0"
