from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence


class EmbeddingConfigurationError(ValueError):
    """Raised when an embedding provider violates its pinned contract."""


@dataclass(frozen=True)
class EmbeddingSpec:
    alias: str
    model_id: str
    artifact_sha256: str
    dimension: int
    preprocessing_version: str
    normalized: bool = True

    @property
    def model_version(self) -> str:
        return f"{self.alias}/{self.model_id}@sha256:{self.artifact_sha256}"

    def with_dimension(self, dimension: int) -> "EmbeddingSpec":
        return replace(self, dimension=dimension)


# This is the model already used by the preserved Chroma palace. The artifact
# digest is the SHA-256 of Chroma's verified ONNX archive, not a network URL.
CHROMA_MINILM_SPEC = EmbeddingSpec(
    alias="minilm",
    model_id="all-MiniLM-L6-v2",
    artifact_sha256="913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3",
    dimension=384,
    preprocessing_version="chroma-onnx-minilm-meanpool-attention-mask-l2-v1",
)

# Weights live in the sibling model_quantized.onnx_data file; the digest below
# covers only the graph file the provider loads (onnx/model_quantized.onnx from
# onnx-community/embeddinggemma-300m-ONNX), with the provider's q8 build and
# MRL truncation to 384 dimensions.
EMBEDDINGGEMMA_SPEC = EmbeddingSpec(
    alias="embeddinggemma",
    model_id="embeddinggemma_300m",
    artifact_sha256="172efde319fe1542dc41f31be6154910b05b78f7a861c265c4600eec906bd6d8",
    dimension=384,
    preprocessing_version="mempalace-onnx-embeddinggemma-300m-q8-mrl384-l2-v1",
)

EMBEDDING_SPECS: dict[str, EmbeddingSpec] = {
    spec.alias: spec for spec in (CHROMA_MINILM_SPEC, EMBEDDINGGEMMA_SPEC)
}


def embedding_spec(alias: str) -> EmbeddingSpec:
    """Return the pinned spec for a real embedding alias."""
    try:
        return EMBEDDING_SPECS[alias]
    except KeyError:
        raise EmbeddingConfigurationError(
            f"unknown embedding model {alias!r}; expected one of {sorted(EMBEDDING_SPECS)}"
        ) from None


class ValidatedEmbeddingProvider:
    """Adapt a Chroma-shaped batch provider to the Qdrant vector contract."""

    def __init__(
        self,
        provider: Callable[[list[str]], Sequence[Sequence[float]]],
        *,
        dimension: int,
        spec: EmbeddingSpec,
        norm_tolerance: float = 1e-4,
    ) -> None:
        if dimension <= 0 or spec.dimension != dimension:
            raise EmbeddingConfigurationError("embedding dimension does not match its spec")
        self._provider = provider
        self.dimension = dimension
        self.spec = spec
        self.norm_tolerance = norm_tolerance

    def _validate(self, texts: list[str], vectors: Sequence[Sequence[float]]) -> list[list[float]]:
        if len(vectors) != len(texts):
            raise EmbeddingConfigurationError(
                f"provider returned {len(vectors)} vectors for {len(texts)} texts"
            )
        validated: list[list[float]] = []
        for index, vector in enumerate(vectors):
            values = [float(value) for value in vector]
            if len(values) != self.dimension:
                raise EmbeddingConfigurationError(
                    f"provider returned dimension {len(values)} for row {index}; expected {self.dimension}"
                )
            if not all(math.isfinite(value) for value in values):
                raise EmbeddingConfigurationError(f"provider returned non-finite values for row {index}")
            norm = math.sqrt(sum(value * value for value in values))
            if norm <= 0.0:
                raise EmbeddingConfigurationError(f"provider returned a zero vector for row {index}")
            if self.spec.normalized and abs(norm - 1.0) > self.norm_tolerance:
                raise EmbeddingConfigurationError(
                    f"provider returned an unnormalized vector for row {index}"
                )
            validated.append(values)
        return validated

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        batch = [str(text) for text in texts]
        return self._validate(batch, self._provider(batch))

    def embed_query(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    def __call__(self, text: str | Sequence[str]) -> list[float] | list[list[float]]:
        if isinstance(text, str):
            return self.embed_documents([text])[0]
        return self.embed_documents(text)


def load_embedding(alias: str, *, device: str = "cpu") -> ValidatedEmbeddingProvider:
    """Load a pinned MemPalace embedding provider lazily.

    The optional MemPalace dependency owns model download/cache and ONNX
    execution. This project owns the pinned contract and validates every batch
    before it can reach Qdrant.
    """
    spec = embedding_spec(alias)
    try:
        from mempalace.embedding import get_embedding_function
    except ImportError as exc:
        raise EmbeddingConfigurationError(
            f"real {alias} embeddings require the optional 'embedding' extra"
        ) from exc
    embedder: Any = get_embedding_function(device=device, model=spec.alias)
    return ValidatedEmbeddingProvider(
        lambda texts: embedder(texts),
        dimension=spec.dimension,
        spec=spec,
    )


def load_chroma_minilm(*, device: str = "cpu") -> ValidatedEmbeddingProvider:
    """Load the existing Chroma-compatible MiniLM provider."""
    return load_embedding(CHROMA_MINILM_SPEC.alias, device=device)
