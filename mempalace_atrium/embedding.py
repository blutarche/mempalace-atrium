from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)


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

# Digest of onnx/model_quantized.onnx followed by its weights file
# model_quantized.onnx_data (onnx-community/embeddinggemma-300m-ONNX), so a
# weights swap changes model_version. Provider's q8 build, MRL-truncated to 384.
EMBEDDINGGEMMA_SPEC = EmbeddingSpec(
    alias="embeddinggemma",
    model_id="embeddinggemma_300m",
    artifact_sha256="ab45296221ccbdaa228a47c58b59c7ab4f866cb9e3723cb2e56ac9e587351e9c",
    dimension=384,
    preprocessing_version="mempalace-onnx-embeddinggemma-300m-q8-mrl384-l2-v1",
)

PATCHED_MODEL_FILE = "model.onnx"
PATCHED_DATA_FILE = "model.onnx_data"
PATCHED_TOKENIZER_FILE = "tokenizer.json"


@dataclass(frozen=True)
class RuntimeArtifact:
    """A locally built model directory that serves an existing EmbeddingSpec.

    It is a runtime identity only: its vectors are bitwise identical to the
    spec's provider, so it never changes model_version.
    """

    name: str
    alias: str
    model_sha256: str
    data_sha256: str
    tokenizer_sha256: str

    def file_digests(self) -> dict[str, str]:
        return {
            PATCHED_MODEL_FILE: self.model_sha256,
            PATCHED_DATA_FILE: self.data_sha256,
            PATCHED_TOKENIZER_FILE: self.tokenizer_sha256,
        }

    @property
    def identity(self) -> str:
        return f"{self.name}@sha256:{self.model_sha256}"


# Built by scripts/build_patched_embeddinggemma.py from EMBEDDINGGEMMA_SPEC's
# pinned source: the embedding table is gathered as int8 and dequantized per
# row instead of dequantizing all 262144 rows on every run. The weights file
# and tokenizer are byte copies of the source.
EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT = RuntimeArtifact(
    name="embeddinggemma-gather-q8",
    alias="embeddinggemma",
    model_sha256="3124cbfca11a953fc30cd606956f79bb00568b1716ff4660cd9f5743c50ada2a",
    data_sha256="705626e28e4c23c82ade34566b4197d97f534c12275fa406dfb71e9937d388c0",
    tokenizer_sha256="4dda02faaf32bc91031dc8c88457ac272b00c1016cc679757d1c441b248b9c47",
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
        runtime_artifact: str | None = None,
    ) -> None:
        if dimension <= 0 or spec.dimension != dimension:
            raise EmbeddingConfigurationError("embedding dimension does not match its spec")
        self._provider = provider
        self.dimension = dimension
        self.spec = spec
        self.norm_tolerance = norm_tolerance
        self.runtime_artifact = runtime_artifact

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


RUNTIME_ARTIFACTS: dict[str, RuntimeArtifact] = {
    artifact.alias: artifact for artifact in (EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT,)
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_runtime_artifact(model_dir: Path, artifact: RuntimeArtifact) -> None:
    """Refuse a model directory whose files are not the pinned build."""
    for name, expected in artifact.file_digests().items():
        path = model_dir / name
        if not path.is_file():
            raise EmbeddingConfigurationError(f"{artifact.name}: missing {path}")
        actual = _sha256_file(path)
        if actual != expected:
            raise EmbeddingConfigurationError(
                f"{artifact.name}: {path} has sha256 {actual}, expected {expected}"
            )


class _EmbeddinggemmaRunner:
    """MemPalace 3.9.0 ``EmbeddinggemmaONNX.__call__`` over a local model dir.

    Parity with the MemPalace provider is the contract (same model_version), so
    this reuses its private helpers rather than re-deriving them: tokenization,
    the out-of-vocabulary remap, sentence_embedding selection and the MRL
    truncation all live in ``_embeddinggemma_forward``. Those names are private
    to mempalace; the parity test pins the behaviour.
    """

    def __init__(self, model_dir: Path) -> None:
        import numpy as np
        import onnxruntime as ort
        from mempalace.embedding import (
            _EMBEDDINGGEMMA_MAX_LEN,
            _intra_op_session_options,
            _resolve_embeddinggemma_batch_size,
            _resolve_intra_op_threads,
        )
        from tokenizers import Tokenizer

        self._np = np
        self._batch_size = _resolve_embeddinggemma_batch_size()
        self._session = ort.InferenceSession(
            str(model_dir / PATCHED_MODEL_FILE),
            sess_options=_intra_op_session_options(_resolve_intra_op_threads()),
            providers=["CPUExecutionProvider"],
        )
        out_names = [output.name for output in self._session.get_outputs()]
        self._output_idx = (
            out_names.index("sentence_embedding") if "sentence_embedding" in out_names else 1
        )
        tokenizer = Tokenizer.from_file(str(model_dir / PATCHED_TOKENIZER_FILE))
        tokenizer.enable_padding()
        tokenizer.enable_truncation(max_length=_EMBEDDINGGEMMA_MAX_LEN)
        self._tokenizer = tokenizer

    def __call__(self, texts: list[str]) -> list[list[float]]:
        from mempalace.embedding import _embeddinggemma_forward

        if len(texts) == 0:
            return []
        np = self._np
        # Size-sorted sub-batches only once the input splits; the sort is
        # stable, so the grouping (and float rounding) matches MemPalace.
        order: range | list[int] = range(len(texts))
        if len(texts) > self._batch_size:
            order = sorted(range(len(texts)), key=lambda i: len(texts[i].encode("utf-8")))
        embeddings: list[list[float] | None] = [None] * len(texts)
        for start in range(0, len(order), self._batch_size):
            idxs = order[start : start + self._batch_size]
            sent_emb = _embeddinggemma_forward(
                self._session, self._tokenizer, self._output_idx, np, [texts[i] for i in idxs]
            )
            norms = np.linalg.norm(sent_emb, axis=1, keepdims=True) + 1e-12
            rows = (sent_emb / norms).tolist()
            if len(rows) != len(idxs):
                raise RuntimeError(
                    f"embeddinggemma returned {len(rows)} rows for a {len(idxs)}-document sub-batch"
                )
            for row_index, row in zip(idxs, rows):
                embeddings[row_index] = row
        return embeddings  # type: ignore[return-value]


def _load_runtime_artifact(
    spec: EmbeddingSpec, model_dir: str | Path, device: str
) -> ValidatedEmbeddingProvider:
    artifact = RUNTIME_ARTIFACTS.get(spec.alias)
    if artifact is None:
        raise EmbeddingConfigurationError(
            f"no local model directory build exists for {spec.alias!r}; "
            f"expected one of {sorted(RUNTIME_ARTIFACTS)}"
        )
    path = Path(model_dir)
    verify_runtime_artifact(path, artifact)
    try:
        runner = _EmbeddinggemmaRunner(path)
    except ImportError as exc:
        raise EmbeddingConfigurationError(
            f"real {spec.alias} embeddings require the optional 'embedding' extra"
        ) from exc
    if device != "cpu":
        logger.warning("embedding device %r ignored: %s runs on CPU only", device, artifact.name)
    logger.info("embedding runtime artifact %s loaded from %s", artifact.identity, path)
    return ValidatedEmbeddingProvider(
        runner,
        dimension=spec.dimension,
        spec=spec,
        runtime_artifact=artifact.identity,
    )


def load_embedding(
    alias: str, *, device: str = "cpu", model_dir: str | Path | None = None
) -> ValidatedEmbeddingProvider:
    """Load a pinned MemPalace embedding provider lazily.

    The optional MemPalace dependency owns model download/cache and ONNX
    execution. This project owns the pinned contract and validates every batch
    before it can reach Qdrant.

    With ``model_dir`` the model is instead loaded eagerly from a pinned local
    build (see RUNTIME_ARTIFACTS) whose vectors equal the MemPalace provider's.
    """
    spec = embedding_spec(alias)
    if model_dir is not None:
        return _load_runtime_artifact(spec, model_dir, device)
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
