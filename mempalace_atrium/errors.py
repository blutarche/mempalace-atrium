class MemoryServiceError(Exception):
    """Base error for the disposable memory service."""


class OperationConflict(MemoryServiceError):
    """An operation ID was reused with a different canonical payload."""


class QueueFull(MemoryServiceError):
    """Admission was rejected before a canonical operation was committed."""


class ExpectedRevisionConflict(MemoryServiceError):
    """The caller's optimistic revision precondition no longer holds."""


class MemoryNotFound(MemoryServiceError):
    """The requested logical memory or revision does not exist."""


class AmbiguousResponse(MemoryServiceError):
    """The canonical commit happened but the caller did not receive its reply."""


class FencingError(MemoryServiceError):
    """A stale or expired worker lease attempted to mutate the queue."""


class ProjectionValidationError(MemoryServiceError):
    """A candidate generation failed exact manifest validation."""


class DeadlineExceeded(MemoryServiceError):
    """An isolated indexing process exceeded its hard deadline."""


class QdrantNotConfigured(MemoryServiceError):
    """Qdrant is an optional, explicitly unconfigured projection backend."""
