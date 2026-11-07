from __future__ import annotations

import io
import json
import math
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from mempalace_atrium import maintenance
from mempalace_atrium.embedding import (
    CHROMA_MINILM_SPEC,
    EMBEDDINGGEMMA_SPEC,
    EmbeddingConfigurationError,
    embedding_spec,
    load_chroma_minilm,
    load_embedding,
)
from mempalace_atrium.errors import ProjectionValidationError
from mempalace_atrium.models import SubmitRequest
from mempalace_atrium.projection import ProjectionManager
from mempalace_atrium.qdrant import (
    DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX,
    QdrantProjectionBackend,
)
from mempalace_atrium.service import build_api
from mempalace_atrium.store import InMemoryPostgres
from mempalace_atrium.worker import IndexWorker

ALIAS = "atrium-test--serving"
COLL = DEFAULT_ATRIUM_QDRANT_COLLECTION_PREFIX + "-verified"


def _unit_vector(_texts):
    value = 1.0 / math.sqrt(384)
    return [[value] * 384 for _ in _texts]


class _SpecVectorizer:
    def __init__(self, spec):
        self.spec = spec

    def embed_documents(self, texts):
        return _unit_vector(texts)


class _Store(InMemoryPostgres):
    def __init__(self):
        super().__init__()
        self.saved_versions = []

    def save_generation(self, candidate, **_kwargs):
        self.saved_versions.append(candidate.embedding_model_version)


def _activate(store, version):
    store.activate_generation_and_projection_state(
        SimpleNamespace(
            generation_id="gen-1",
            source_sequence=0,
            collection_name=COLL,
            embedding_model_version=version,
        ),
        alias=ALIAS,
    )


def _submit(store, name):
    return store.submit(SubmitRequest(operation_id=name, content=name, memory_id=name))


class SpecAndLoaderTests(unittest.TestCase):
    def test_embeddinggemma_spec_is_pinned(self) -> None:
        self.assertIs(embedding_spec("embeddinggemma"), EMBEDDINGGEMMA_SPEC)
        self.assertIs(embedding_spec("minilm"), CHROMA_MINILM_SPEC)
        self.assertEqual(EMBEDDINGGEMMA_SPEC.dimension, 384)
        self.assertEqual(len(EMBEDDINGGEMMA_SPEC.artifact_sha256), 64)
        self.assertNotEqual(EMBEDDINGGEMMA_SPEC.model_version, CHROMA_MINILM_SPEC.model_version)

    def test_unknown_alias_is_rejected(self) -> None:
        with self.assertRaises(EmbeddingConfigurationError):
            embedding_spec("nope")
        with self.assertRaises(EmbeddingConfigurationError):
            load_embedding("nope")

    def test_generic_loader_passes_alias_and_device_to_the_provider(self) -> None:
        fake = MagicMock(side_effect=_unit_vector)
        with patch("mempalace.embedding.get_embedding_function", return_value=fake) as factory:
            provider = load_embedding("embeddinggemma", device="cpu")
            vectors = provider.embed_documents(["a", "b"])
        factory.assert_called_once_with(device="cpu", model="embeddinggemma")
        self.assertIs(provider.spec, EMBEDDINGGEMMA_SPEC)
        self.assertEqual((len(vectors), len(vectors[0])), (2, 384))

    def test_minilm_wrapper_uses_the_generic_loader(self) -> None:
        with patch("mempalace.embedding.get_embedding_function", return_value=MagicMock()) as factory:
            provider = load_chroma_minilm(device="cpu")
        factory.assert_called_once_with(device="cpu", model="minilm")
        self.assertIs(provider.spec, CHROMA_MINILM_SPEC)


class WorkerFingerprintTests(unittest.TestCase):
    def _run(self, recorded, spec):
        store = InMemoryPostgres()
        _submit(store, "m1")
        _activate(store, recorded)
        opener = MagicMock(side_effect=RuntimeError("network must not be reached"))
        backend = QdrantProjectionBackend(
            "http://127.0.0.1:1",
            alias=ALIAS,
            vectorizer=None if spec is None else _SpecVectorizer(spec),
            opener=opener,
        )
        worker = IndexWorker(
            store, ProjectionManager(), worker_id="w", projection_backend=backend
        )
        return store, backend, worker

    def test_mismatch_refuses_the_batch_without_claiming(self) -> None:
        store, _backend, worker = self._run(CHROMA_MINILM_SPEC.model_version, EMBEDDINGGEMMA_SPEC)
        with self.assertRaisesRegex(ProjectionValidationError, "embedding model"):
            worker.run_once()
        self.assertEqual(store.queue_depth().records, 1)
        self.assertTrue(all(o.attempt_count == 0 for o in store._outbox.values()))

    def test_null_recorded_version_is_allowed(self) -> None:
        _store, backend, worker = self._run(None, EMBEDDINGGEMMA_SPEC)
        with patch.object(QdrantProjectionBackend, "apply_outbox_items", return_value=COLL):
            result = worker.run_once()
        self.assertEqual(result.claimed, 1)
        backend.verify_serving_embedding_version({"embedding_model_version": None})

    def test_matching_version_is_allowed(self) -> None:
        _store, _backend, worker = self._run(EMBEDDINGGEMMA_SPEC.model_version, EMBEDDINGGEMMA_SPEC)
        with patch.object(QdrantProjectionBackend, "apply_outbox_items", return_value=COLL):
            self.assertEqual(worker.run_once().claimed, 1)

    def test_deterministic_vectors_skip_the_check(self) -> None:
        _store, _backend, worker = self._run(CHROMA_MINILM_SPEC.model_version, None)
        with patch.object(QdrantProjectionBackend, "apply_outbox_items", return_value=COLL):
            self.assertEqual(worker.run_once().claimed, 1)


class ApiStartupFingerprintTests(unittest.TestCase):
    def _build(self, recorded, model="embeddinggemma"):
        store = MagicMock()
        store.serving_generation_candidate_metadata.return_value = None
        store.serving_projection_state.return_value = {
            "alias": ALIAS,
            "collection_name": COLL,
            "embedding_model_version": recorded,
        }
        provider = MagicMock()
        provider.spec = embedding_spec(model) if model != "deterministic" else None
        with (
            patch("mempalace_atrium.service.PostgresStore", return_value=store),
            patch("mempalace_atrium.service.QdrantProjectionBackend"),
            patch("mempalace_atrium.service.load_embedding", return_value=provider) as load,
        ):
            try:
                build_api(
                    "postgresql://test",
                    qdrant_url="http://127.0.0.1:6339",
                    qdrant_alias=ALIAS,
                    qdrant_api_key="synthetic-token",
                    embedding_model=model,
                )
            finally:
                self.load = load

    def test_mismatch_fails_startup_before_loading_the_model(self) -> None:
        with self.assertRaisesRegex(ProjectionValidationError, "embedding model"):
            self._build(CHROMA_MINILM_SPEC.model_version)
        self.load.assert_not_called()

    def test_null_and_matching_versions_start(self) -> None:
        self._build(None)
        self._build(EMBEDDINGGEMMA_SPEC.model_version)
        self.load.assert_called_once()

    def test_deterministic_skips_the_check(self) -> None:
        self._build(CHROMA_MINILM_SPEC.model_version, model="deterministic")


class RebuildRecordsFingerprintTests(unittest.TestCase):
    def test_rebuild_records_the_vectorizer_model_version(self) -> None:
        store = _Store()
        _submit(store, "m1")
        backend = QdrantProjectionBackend(
            "http://127.0.0.1:1", alias=ALIAS, vectorizer=_SpecVectorizer(EMBEDDINGGEMMA_SPEC)
        )

        def write(candidate, **_kwargs):
            candidate.collection_name = COLL

        with (
            patch.object(backend, "write_candidate", side_effect=write),
            patch.object(backend, "validate"),
            patch.object(backend, "promote"),
            patch.object(
                backend,
                "snapshot",
                side_effect=lambda candidate, **_k: SimpleNamespace(
                    generation_id=candidate.generation_id,
                    source_sequence=candidate.source_sequence,
                    collection_name=candidate.collection_name,
                    manifest_hash="x",
                    snapshot_name="s",
                ),
            ),
        ):
            candidate, _ = backend.rebuild_from_postgres(store, ProjectionManager())
        self.assertEqual(candidate.embedding_model_version, EMBEDDINGGEMMA_SPEC.model_version)
        self.assertEqual(store.saved_versions, [EMBEDDINGGEMMA_SPEC.model_version] * 2)
        self.assertEqual(
            store.serving_projection_state(ALIAS)["embedding_model_version"],
            EMBEDDINGGEMMA_SPEC.model_version,
        )


class RequeueOutboxTests(unittest.TestCase):
    def _store(self):
        store = InMemoryPostgres()
        for name in ("a", "b", "c", "d"):
            _submit(store, name)
        claimed = store.claim_outbox("w", limit=10)
        by_memory = {item.memory_id: item for item in claimed}
        for name in ("a", "b", "c"):
            store.complete_outbox(by_memory[name], worker_id="w")
        store._outbox[by_memory["d"].operation_id].state = "quarantined"
        return store, {name: item.canonical_sequence for name, item in by_memory.items()}

    def test_only_processed_rows_after_the_sequence_are_requeued(self) -> None:
        store, seq = self._store()
        result = store.requeue_outbox_after(seq["a"])
        self.assertEqual(result, {"requeued": 2, "quarantined_untouched": 1})
        states = {
            o.memory_id: o.state
            for o in store._outbox.values()
        }
        self.assertEqual(
            states, {"a": "processed", "b": "pending", "c": "pending", "d": "quarantined"}
        )
        pending = [o for o in store._outbox.values() if o.state == "pending"]
        self.assertTrue(all(o.lease_owner is None and o.attempt_count == 1 for o in pending))

    def test_requeue_is_idempotent(self) -> None:
        store, seq = self._store()
        store.requeue_outbox_after(seq["a"])
        self.assertEqual(
            store.requeue_outbox_after(seq["a"]),
            {"requeued": 0, "quarantined_untouched": 1},
        )

    def test_cli_prints_json_counts(self) -> None:
        fake_store = MagicMock()
        fake_store.requeue_outbox_after.return_value = {"requeued": 2, "quarantined_untouched": 1}
        out = io.StringIO()
        with (
            patch("mempalace_atrium.postgres.PostgresStore", return_value=fake_store),
            redirect_stdout(out),
        ):
            code = maintenance.main(["requeue-outbox", "--dsn", "postgresql://x", "--after-sequence", "7"])
        self.assertEqual(code, 0)
        fake_store.requeue_outbox_after.assert_called_once_with(7)
        self.assertEqual(
            json.loads(out.getvalue()),
            {"after_sequence": 7, "quarantined_untouched": 1, "requeued": 2},
        )


if __name__ == "__main__":
    unittest.main()
