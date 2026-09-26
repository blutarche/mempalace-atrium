from __future__ import annotations

import math
import unittest

from mempalace_atrium.embedding import (
    CHROMA_MINILM_SPEC,
    EmbeddingConfigurationError,
    ValidatedEmbeddingProvider,
)


class EmbeddingTests(unittest.TestCase):
    def test_chroma_minilm_spec_is_pinned(self) -> None:
        self.assertEqual(CHROMA_MINILM_SPEC.model_id, "all-MiniLM-L6-v2")
        self.assertEqual(CHROMA_MINILM_SPEC.alias, "minilm")
        self.assertEqual(CHROMA_MINILM_SPEC.dimension, 384)
        self.assertEqual(
            CHROMA_MINILM_SPEC.artifact_sha256,
            "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3",
        )
        self.assertEqual(
            CHROMA_MINILM_SPEC.preprocessing_version,
            "chroma-onnx-minilm-meanpool-attention-mask-l2-v1",
        )

    def test_provider_accepts_chroma_list_shape_and_validates_vectors(self) -> None:
        provider = ValidatedEmbeddingProvider(
            lambda texts: [[1.0, 0.0, 0.0] for _ in texts],
            dimension=3,
            spec=CHROMA_MINILM_SPEC.with_dimension(3),
        )
        vectors = provider.embed_documents(["one", "two"])
        self.assertEqual(vectors, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertEqual(provider("one"), [1.0, 0.0, 0.0])

    def test_provider_rejects_wrong_shape_or_degenerate_vectors(self) -> None:
        cases = [
            lambda texts: [[1.0, 0.0] for _ in texts],
            lambda texts: [[0.0, 0.0, 0.0] for _ in texts],
            lambda texts: [[math.nan, 0.0, 0.0] for _ in texts],
            lambda texts: [[2.0, 0.0, 0.0] for _ in texts],
        ]
        for factory in cases:
            with self.subTest(factory=factory):
                provider = ValidatedEmbeddingProvider(
                    factory,
                    dimension=3,
                    spec=CHROMA_MINILM_SPEC.with_dimension(3),
                )
                with self.assertRaises(EmbeddingConfigurationError):
                    provider.embed_documents(["bad"])


if __name__ == "__main__":
    unittest.main()
