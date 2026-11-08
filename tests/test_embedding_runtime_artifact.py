from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from mempalace_atrium.embedding import (
    EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT,
    EMBEDDINGGEMMA_SPEC,
    PATCHED_DATA_FILE,
    PATCHED_MODEL_FILE,
    PATCHED_TOKENIZER_FILE,
    EmbeddingConfigurationError,
    load_embedding,
)
from mempalace_atrium.service import build_api
from mempalace_atrium.service import main as serve_main
from mempalace_atrium.worker_service import _VECTORIZERS, _run_worker_batch, run_worker
from mempalace_atrium.worker_service import main as worker_main

REPO = Path(__file__).resolve().parent.parent
HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
PARITY_DIR = os.environ.get("ATRIUM_PARITY_MODEL_DIR")


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "build_patched_embeddinggemma", REPO / "scripts" / "build_patched_embeddinggemma.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _unit_vectors(texts):
    value = 1.0 / math.sqrt(384)
    return [[value] * 384 for _ in texts]


def _write_model_dir(root: Path) -> dict[str, str]:
    digests = {}
    for name in (PATCHED_MODEL_FILE, PATCHED_DATA_FILE, PATCHED_TOKENIZER_FILE):
        (root / name).write_bytes(name.encode())
        digests[name] = hashlib.sha256(name.encode()).hexdigest()
    return digests


def _artifact_for(digests: dict[str, str]):
    return replace(
        EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT,
        model_sha256=digests[PATCHED_MODEL_FILE],
        data_sha256=digests[PATCHED_DATA_FILE],
        tokenizer_sha256=digests[PATCHED_TOKENIZER_FILE],
    )


class RuntimeArtifactLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.digests = _write_model_dir(self.dir)

    def test_mismatched_digest_fails_before_loading_the_model(self) -> None:
        with (
            patch("mempalace_atrium.embedding._EmbeddinggemmaRunner") as runner,
            patch("mempalace.embedding.get_embedding_function") as fallback,
        ):
            with self.assertRaisesRegex(EmbeddingConfigurationError, "model.onnx has sha256"):
                load_embedding("embeddinggemma", device="cpu", model_dir=self.dir)
        runner.assert_not_called()
        fallback.assert_not_called()

    def test_missing_file_fails(self) -> None:
        (self.dir / PATCHED_TOKENIZER_FILE).unlink()
        artifact = {"embeddinggemma": _artifact_for(self.digests)}
        with (
            patch("mempalace_atrium.embedding.RUNTIME_ARTIFACTS", artifact),
            patch("mempalace_atrium.embedding._EmbeddinggemmaRunner") as runner,
        ):
            with self.assertRaisesRegex(EmbeddingConfigurationError, "missing"):
                load_embedding("embeddinggemma", model_dir=self.dir)
        runner.assert_not_called()

    def test_aliases_without_a_local_build_are_rejected(self) -> None:
        with patch("mempalace.embedding.get_embedding_function") as fallback:
            with self.assertRaisesRegex(EmbeddingConfigurationError, "no local model directory"):
                load_embedding("minilm", model_dir=self.dir)
            with self.assertRaises(EmbeddingConfigurationError):
                load_embedding("nope", model_dir=self.dir)
        fallback.assert_not_called()

    def test_verified_dir_serves_the_unchanged_spec_with_a_runtime_identity(self) -> None:
        artifact = _artifact_for(self.digests)
        with (
            patch("mempalace_atrium.embedding.RUNTIME_ARTIFACTS", {"embeddinggemma": artifact}),
            patch(
                "mempalace_atrium.embedding._EmbeddinggemmaRunner",
                return_value=MagicMock(side_effect=_unit_vectors),
            ) as runner,
            patch("mempalace.embedding.get_embedding_function") as fallback,
        ):
            provider = load_embedding("embeddinggemma", device="cpu", model_dir=str(self.dir))
            vectors = provider.embed_documents(["a", "b"])
        runner.assert_called_once_with(self.dir)
        fallback.assert_not_called()
        self.assertIs(provider.spec, EMBEDDINGGEMMA_SPEC)
        self.assertEqual(provider.runtime_artifact, artifact.identity)
        self.assertEqual(len(vectors), 2)

    def test_pinned_artifact_keeps_the_served_model_version(self) -> None:
        self.assertEqual(EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT.alias, EMBEDDINGGEMMA_SPEC.alias)
        for digest in EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT.file_digests().values():
            self.assertEqual(len(digest), 64)
        self.assertNotIn(
            EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT.model_sha256, EMBEDDINGGEMMA_SPEC.model_version
        )


class ModelDirPlumbingTests(unittest.TestCase):
    def setUp(self) -> None:
        _VECTORIZERS.clear()
        self.addCleanup(_VECTORIZERS.clear)

    def _serve(self, argv, env):
        base = {
            "MEMPALACE_ATRIUM_DSN": "postgresql://test",
            "MEMPALACE_ATRIUM_TOKEN": "unit-token",
            "MEMPALACE_ATRIUM_TENANT": "unit-tenant",
            "MEMPALACE_ATRIUM_ENVIRONMENT": "unit",
            "MEMPALACE_ATRIUM_PRINCIPAL": "unit-principal",
        }
        with (
            patch.dict(os.environ, {**base, **env}),
            patch("mempalace_atrium.service.build_api") as build,
            patch("mempalace_atrium.service.make_server"),
        ):
            if "MEMPALACE_ATRIUM_EMBEDDING_MODEL_DIR" not in env:
                os.environ.pop("MEMPALACE_ATRIUM_EMBEDDING_MODEL_DIR", None)
            self.assertEqual(serve_main(argv), 0)
        return build.call_args.kwargs["embedding_model_dir"]

    def test_service_flag_and_environment_reach_build_api(self) -> None:
        self.assertIsNone(self._serve([], {}))
        self.assertEqual(
            self._serve([], {"MEMPALACE_ATRIUM_EMBEDDING_MODEL_DIR": "/env/model"}), "/env/model"
        )
        self.assertEqual(
            self._serve(
                ["--embedding-model-dir", "/arg/model"],
                {"MEMPALACE_ATRIUM_EMBEDDING_MODEL_DIR": "/env/model"},
            ),
            "/arg/model",
        )

    def _build_api(self, **kwargs):
        store = MagicMock()
        store.serving_generation_candidate_metadata.return_value = None
        store.serving_projection_state.return_value = {
            "alias": "a",
            "collection_name": "c",
            "embedding_model_version": None,
        }
        provider = MagicMock()
        provider.spec = EMBEDDINGGEMMA_SPEC
        with (
            patch("mempalace_atrium.service.PostgresStore", return_value=store),
            patch("mempalace_atrium.service.QdrantProjectionBackend"),
            patch("mempalace_atrium.service.load_embedding", return_value=provider) as load,
        ):
            build_api(
                "postgresql://test",
                qdrant_url="http://127.0.0.1:6339",
                qdrant_alias="a",
                qdrant_api_key="synthetic-token",
                **kwargs,
            )
        return load

    def test_build_api_passes_the_model_dir_to_the_loader(self) -> None:
        load = self._build_api(embedding_model="embeddinggemma", embedding_model_dir="/m")
        load.assert_called_once_with("embeddinggemma", device="cpu", model_dir="/m")
        load = self._build_api(embedding_model="embeddinggemma")
        load.assert_called_once_with("embeddinggemma", device="cpu", model_dir=None)

    def test_build_api_rejects_a_model_dir_without_a_real_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "embedding_model_dir"):
            self._build_api(embedding_model_dir="/m")

    def _worker_args(self, key_file: Path, *flags: str) -> list[str]:
        return [
            "--dsn",
            "postgresql://test",
            "--qdrant-url",
            "http://127.0.0.1:6339",
            "--qdrant-api-key-file",
            str(key_file),
            *flags,
        ]

    def test_worker_flag_reaches_run_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "qdrant-key"
            key_file.write_text("token\n")
            key_file.chmod(0o600)
            with patch("mempalace_atrium.worker_service.run_worker", return_value=0) as run:
                worker_main(
                    self._worker_args(
                        key_file, "--embedding-model", "embeddinggemma", "--embedding-model-dir", "/m"
                    )
                )
                self.assertEqual(run.call_args.kwargs["embedding_model_dir"], "/m")
                worker_main(self._worker_args(key_file))
                self.assertIsNone(run.call_args.kwargs["embedding_model_dir"])
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    worker_main(
                        self._worker_args(
                            key_file, "--embedding-model", "deterministic", "--embedding-model-dir", "/m"
                        )
                    )

    def test_run_worker_sends_the_model_dir_to_the_batch_child(self) -> None:
        runner = MagicMock()
        with (
            patch("mempalace_atrium.worker_service.PostgresStore"),
            patch("mempalace_atrium.worker_service.PersistentIsolatedRunner", return_value=runner),
        ):
            run_worker(
                "postgresql://test",
                qdrant_url="http://127.0.0.1:6339",
                qdrant_api_key="t",
                alias="a",
                embedding_model="embeddinggemma",
                embedding_device="cpu",
                worker_id="w",
                interval_seconds=0.0,
                batch_limit=1,
                deadline_seconds=5.0,
                once=True,
                embedding_model_dir="/m",
            )
        self.assertEqual(runner.run.call_args.args[0]["embedding_model_dir"], "/m")

    def test_batch_child_loads_from_the_model_dir(self) -> None:
        provider = MagicMock()
        provider.embed_documents.return_value = [[1.0]]

        def make_worker(*_args, **kwargs):
            worker = MagicMock()
            worker.run_once.side_effect = lambda **_: kwargs["projection_backend"]._embed_texts(["x"])
            return worker

        with (
            patch("mempalace_atrium.worker_service.PostgresStore"),
            patch("mempalace_atrium.worker_service.IndexWorker", side_effect=make_worker),
            patch("mempalace_atrium.worker_service.load_embedding", return_value=provider) as load,
        ):
            _run_worker_batch(
                "postgresql://test",
                qdrant_url="http://127.0.0.1:6339",
                qdrant_api_key="t",
                alias="a",
                collection_prefix="p",
                embedding_model="embeddinggemma",
                embedding_device="cpu",
                worker_id="w",
                batch_limit=1,
                deadline_seconds=5.0,
                embedding_model_dir="/m",
            )
        load.assert_called_once_with("embeddinggemma", device="cpu", model_dir="/m")


@unittest.skipUnless(_has("onnx"), "onnx (model-build extra) is not installed")
class PatchGraphValidationTests(unittest.TestCase):
    """The rewrite refuses anything but the exact per-tensor int8 pattern."""

    def setUp(self) -> None:
        self.script = _load_script()

    def _model(self, *, dq_attrs=None, scale_dims=(1,), weight_type=3, gather_axis=None, extra_use=False):
        from onnx import TensorProto, helper

        script = self.script
        weight = TensorProto(
            name="model.embed_tokens.weight_quantized",
            data_type=weight_type,
            dims=[script.VOCAB_SIZE, script.HIDDEN_SIZE],
            data_location=TensorProto.EXTERNAL,
        )
        entry = weight.external_data.add()
        entry.key, entry.value = "location", script.SOURCE_DATA
        size = math.prod(scale_dims)
        scale = helper.make_tensor("s", TensorProto.FLOAT, list(scale_dims), [0.5] * size)
        zero = helper.make_tensor("z", TensorProto.INT8, [1], [3])
        gather_kwargs = {} if gather_axis is None else {"axis": gather_axis}
        nodes = [
            helper.make_node(
                "DequantizeLinear",
                [weight.name, "s", "z"],
                [script.DEQUANTIZED_TABLE],
                name="dq",
                **(dq_attrs or {}),
            ),
            helper.make_node("Identity", ["input_ids"], ["ids"], name="id"),
            helper.make_node(
                "Gather", [script.DEQUANTIZED_TABLE, "ids"], ["emb"], name="g", **gather_kwargs
            ),
        ]
        outputs = [helper.make_tensor_value_info("emb", TensorProto.FLOAT, None)]
        if extra_use:
            nodes.append(helper.make_node("Identity", [script.DEQUANTIZED_TABLE], ["dup"]))
            outputs.append(helper.make_tensor_value_info("dup", TensorProto.FLOAT, None))
        graph = helper.make_graph(
            nodes,
            "g",
            [helper.make_tensor_value_info("input_ids", TensorProto.INT64, None)],
            outputs,
            [weight, scale, zero],
        )
        return helper.make_model(graph)

    def test_rewrite_gathers_int8_rows_before_dequantizing(self) -> None:
        model = self._model(gather_axis=0)
        self.script.patch_graph(model)
        self.script.relocate_external_data(model, self.script.SOURCE_DATA, PATCHED_DATA_FILE)
        nodes = [(n.op_type, list(n.input), list(n.output)) for n in model.graph.node]
        self.assertEqual(
            nodes,
            [
                ("Identity", ["input_ids"], ["ids"]),
                ("Gather", ["model.embed_tokens.weight_quantized", "ids"], ["embed_rows_q"]),
                ("DequantizeLinear", ["embed_rows_q", "s", "z"], ["emb"]),
            ],
        )
        location = model.graph.initializer[0].external_data[0].value
        self.assertEqual(location, PATCHED_DATA_FILE)

    def test_unsupported_patterns_are_refused(self) -> None:
        cases = {
            "per-axis": {"dq_attrs": {"axis": 1}, "scale_dims": (768,)},
            "blocked": {"dq_attrs": {"block_size": 32}},
            "vector scale": {"scale_dims": (768,)},
            "uint8": {"weight_type": 2},
            "gather axis 1": {"gather_axis": 1},
            "second consumer": {"extra_use": True},
        }
        for label, kwargs in cases.items():
            with self.subTest(label):
                with self.assertRaises(self.script.PatchError):
                    self.script.patch_graph(self._model(**kwargs))


def _hf_source_available() -> bool:
    return (HF_HOME / "hub" / "models--onnx-community--embeddinggemma-300m-ONNX").is_dir()


@unittest.skipUnless(_has("onnx") and _hf_source_available(), "onnx or the HF model cache is absent")
class RealModelBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.script = _load_script()

    def test_build_is_byte_reproducible_and_matches_the_pins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = self.script.build(None, HF_HOME, Path(tmp) / "a")
            second = self.script.build(None, HF_HOME, Path(tmp) / "a")
        self.assertEqual(first, second)
        self.assertEqual(first, EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT.file_digests())

    def test_gather_then_dequantize_equals_dequantize_then_gather_for_every_row(self) -> None:
        import numpy as np
        import onnx
        from onnx import numpy_helper

        model_path, data_path, _ = self.script.resolve_source(None, HF_HOME)
        model = onnx.load(str(model_path), load_external_data=False)
        initializers = {tensor.name: tensor for tensor in model.graph.initializer}
        dequant = next(n for n in model.graph.node if self.script.DEQUANTIZED_TABLE in n.output)
        weight_name, scale_name, zero_name = dequant.input
        scale = numpy_helper.to_array(initializers[scale_name]).astype(np.float32).reshape(())
        zero = numpy_helper.to_array(initializers[zero_name]).astype(np.float32).reshape(())
        external = {e.key: e.value for e in initializers[weight_name].external_data}
        vocab, hidden = self.script.VOCAB_SIZE, self.script.HIDDEN_SIZE
        self.assertEqual(int(external["length"]), vocab * hidden)
        table = np.memmap(
            data_path, dtype=np.int8, mode="r", offset=int(external["offset"]), shape=(vocab, hidden)
        )

        def dequantize(values):
            return (values.astype(np.float32) - zero) * scale

        ids = np.random.default_rng(0).permutation(vocab)
        chunk = 8192
        for start in range(0, vocab, chunk):
            rows = np.sort(ids[start : start + chunk])
            low, high = int(rows[0]), int(rows[-1]) + 1
            dequantized_first = dequantize(table[low:high])[rows - low]
            gathered_first = dequantize(table[rows])
            self.assertTrue(
                np.array_equal(dequantized_first.view(np.uint32), gathered_first.view(np.uint32)),
                f"rows {low}..{high} differ",
            )


def _parity_texts() -> list[str]:
    base = [
        "",
        "a",
        "日本語のテキスト",
        "中文记忆检索测试",
        "🙂🚀🔥",
        "what did we decide about the qdrant migration?",
        "2026-10-08 decision: keep raw transcripts searchable — why: recall eval",
        "the the the the the the the the the the the the",
        "word " * 3000,
        "ทดสอบภาษาไทย",
        "Ünïcödé ñ café",
        "def f(x):\n    return x * 2\n",
    ]
    texts = list(base)
    for index in range(len(base), 210):
        repeat = 1 + (index * 37) % 400
        texts.append(f"doc {index} " + ("memory palace drawer " * repeat)[: 40 + index * 23])
    return texts


@unittest.skipUnless(
    PARITY_DIR and _has("mempalace") and _has("onnxruntime"),
    "set ATRIUM_PARITY_MODEL_DIR to a built model dir to run the parity test",
)
class EmbeddinggemmaParityTests(unittest.TestCase):
    def test_runner_matches_mempalace_bitwise(self) -> None:
        import numpy as np

        reference = load_embedding("embeddinggemma", device="cpu")
        candidate = load_embedding("embeddinggemma", device="cpu", model_dir=PARITY_DIR)
        texts = _parity_texts()
        sizes = [1, 7, 33, 64, 1, 7, 33, 64]
        self.assertGreaterEqual(sum(sizes), 200)
        start = compared = 0
        for size in sizes:
            batch = texts[start : start + size]
            start += size
            expected = np.asarray(reference.embed_documents(batch), dtype=np.float64)
            actual = np.asarray(candidate.embed_documents(batch), dtype=np.float64)
            self.assertEqual(expected.shape, (size, 384))
            self.assertTrue(
                np.array_equal(expected.view(np.uint64), actual.view(np.uint64)),
                f"batch of {size} differs",
            )
            compared += size
        self.assertEqual(compared, 210)


if __name__ == "__main__":
    unittest.main()
