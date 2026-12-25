"""Build the gather-before-dequantize EmbeddingGemma q8 runtime artifact.

onnx-community/embeddinggemma-300m-ONNX ``onnx/model_quantized.onnx`` computes
``DequantizeLinear(embed_tokens int8 [262144, 768]) -> Gather(input_ids)``, so
ONNX Runtime dequantizes the whole ~805 MB fp32 table on every run. This tool
rewrites it to ``Gather(int8 table, input_ids) -> DequantizeLinear`` with the
same per-tensor scale and zero point. Per-tensor dequantization is elementwise,
so both orders produce identical rows.

The weights file is copied byte for byte (only its ``location`` reference in
the graph changes) and the graph is serialized with deterministic protobuf
output, so reruns produce the same bytes. Requires the ``model-build`` extra
(``onnx``); the runtime never imports it.

Usage:
    python scripts/build_patched_embeddinggemma.py --hf-home ~/.cache/huggingface OUT_DIR
    python scripts/build_patched_embeddinggemma.py --source SNAPSHOT_OR_FLAT_DIR OUT_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mempalace_atrium.embedding import (  # noqa: E402
    EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT,
    EMBEDDINGGEMMA_SPEC,
    PATCHED_DATA_FILE,
    PATCHED_MODEL_FILE,
    PATCHED_TOKENIZER_FILE,
)

HF_REPO_DIR = "models--onnx-community--embeddinggemma-300m-ONNX"
SOURCE_MODEL = "model_quantized.onnx"
SOURCE_DATA = "model_quantized.onnx_data"
SOURCE_TOKENIZER = "tokenizer.json"
DEQUANTIZED_TABLE = "model.embed_tokens.weight_dequantized_tensor"
GATHERED_ROWS = "embed_rows_q"
VOCAB_SIZE = 262144
HIDDEN_SIZE = 768

# TensorProto.DataType values, spelled out so validation does not depend on
# enum spelling across onnx releases.
_FLOAT = 1
_INT8 = 3
_EXTERNAL = 1


class PatchError(RuntimeError):
    """The source graph is not the exact pattern this rewrite is valid for."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_digest(model: Path, data: Path) -> str:
    """Digest of the graph followed by its weights, as pinned in artifact_sha256."""
    digest = hashlib.sha256()
    for path in (model, data):
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def resolve_source(source: Path | None, hf_home: Path | None) -> tuple[Path, Path, Path]:
    """Return (model, data, tokenizer) paths, symlinks resolved."""
    if hf_home is not None:
        repo = hf_home / "hub" / HF_REPO_DIR
        if not repo.is_dir():
            repo = hf_home / HF_REPO_DIR
        ref = repo / "refs" / "main"
        if not ref.is_file():
            raise PatchError(f"no Hugging Face cache entry at {repo}")
        source = repo / "snapshots" / ref.read_text().strip()
    assert source is not None
    onnx_dir = source / "onnx" if (source / "onnx" / SOURCE_MODEL).exists() else source
    paths = (onnx_dir / SOURCE_MODEL, onnx_dir / SOURCE_DATA, source / SOURCE_TOKENIZER)
    for path in paths:
        if not path.is_file():
            raise PatchError(f"missing source file {path}")
    return tuple(path.resolve() for path in paths)  # type: ignore[return-value]


def _scalar_initializer(initializers: dict, name: str, data_type: int, label: str):
    tensor = initializers.get(name)
    if tensor is None:
        raise PatchError(f"{label} {name!r} is not an initializer")
    if tensor.data_type != data_type:
        raise PatchError(f"{label} has data type {tensor.data_type}, expected {data_type}")
    if list(tensor.dims) not in ([], [1]):
        raise PatchError(f"{label} has shape {list(tensor.dims)}; only per-tensor is supported")
    if tensor.data_location == _EXTERNAL:
        raise PatchError(f"{label} is stored externally; expected an inline scalar")
    return tensor


def patch_graph(model) -> None:
    """Rewrite the embedding lookup in place, validating the exact pattern."""
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    producers = [node for node in graph.node if DEQUANTIZED_TABLE in node.output]
    if len(producers) != 1:
        raise PatchError(f"expected one producer of {DEQUANTIZED_TABLE}, found {len(producers)}")
    dequant = producers[0]
    if dequant.op_type != "DequantizeLinear" or dequant.domain not in ("", "ai.onnx"):
        raise PatchError(f"{DEQUANTIZED_TABLE} is produced by {dequant.op_type}")
    if len(dequant.input) != 3 or len(dequant.output) != 1:
        raise PatchError("DequantizeLinear must have explicit scale and zero point")
    if dequant.attribute:
        # axis/block_size/output_dtype would make this per-axis, blocked, or
        # change the output type; none of those survive reordering unchanged.
        names = sorted(attribute.name for attribute in dequant.attribute)
        raise PatchError(f"DequantizeLinear has unsupported attributes {names}")
    weight_name, scale_name, zero_point_name = dequant.input
    weight = initializers.get(weight_name)
    if weight is None:
        raise PatchError(f"quantized table {weight_name!r} is not an initializer")
    if weight.data_type != _INT8:
        raise PatchError(f"quantized table has data type {weight.data_type}, expected int8")
    if list(weight.dims) != [VOCAB_SIZE, HIDDEN_SIZE]:
        raise PatchError(f"quantized table has shape {list(weight.dims)}")
    _scalar_initializer(initializers, scale_name, _FLOAT, "scale")
    _scalar_initializer(initializers, zero_point_name, _INT8, "zero point")

    consumers = [node for node in graph.node if DEQUANTIZED_TABLE in node.input]
    if len(consumers) != 1 or DEQUANTIZED_TABLE in {o.name for o in graph.output}:
        raise PatchError(f"{DEQUANTIZED_TABLE} must have exactly one consumer")
    gather = consumers[0]
    if gather.op_type != "Gather" or gather.domain not in ("", "ai.onnx"):
        raise PatchError(f"{DEQUANTIZED_TABLE} is consumed by {gather.op_type}")
    if len(gather.input) != 2 or gather.input[0] != DEQUANTIZED_TABLE or len(gather.output) != 1:
        raise PatchError("Gather must read the table as its data input")
    for attribute in gather.attribute:
        if attribute.name != "axis" or attribute.i != 0:
            raise PatchError("Gather must index axis 0")

    used = {name for node in graph.node for name in (*node.input, *node.output)}
    used |= set(initializers) | {value.name for value in graph.input}
    if GATHERED_ROWS in used:
        raise PatchError(f"tensor name {GATHERED_ROWS!r} already exists")

    from onnx import helper

    graph.node.remove(dequant)
    position = list(graph.node).index(gather)
    graph.node.remove(gather)
    graph.node.insert(
        position,
        helper.make_node(
            "DequantizeLinear",
            [GATHERED_ROWS, scale_name, zero_point_name],
            [gather.output[0]],
            name=dequant.name,
        ),
    )
    graph.node.insert(
        position,
        helper.make_node(
            "Gather", [weight_name, gather.input[1]], [GATHERED_ROWS], name=gather.name, axis=0
        ),
    )
    stale = [value for value in graph.value_info if value.name == DEQUANTIZED_TABLE]
    for value in stale:
        graph.value_info.remove(value)


def relocate_external_data(model, source_location: str, location: str) -> None:
    """Point every external tensor at the copied weights file."""
    for tensor in model.graph.initializer:
        if tensor.data_location != _EXTERNAL:
            continue
        entries = {entry.key: entry for entry in tensor.external_data}
        if entries.get("location") is None or entries["location"].value != source_location:
            raise PatchError(f"{tensor.name} is not stored in {source_location}")
        entries["location"].value = location


def build(source: Path | None, hf_home: Path | None, out_dir: Path) -> dict[str, str]:
    import onnx

    model_path, data_path, tokenizer_path = resolve_source(source, hf_home)
    actual = source_digest(model_path, data_path)
    if actual != EMBEDDINGGEMMA_SPEC.artifact_sha256:
        raise PatchError(
            f"source digest {actual} does not match pinned {EMBEDDINGGEMMA_SPEC.artifact_sha256}"
        )
    tokenizer_digest = sha256_file(tokenizer_path)
    if tokenizer_digest != EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT.tokenizer_sha256:
        raise PatchError(f"source tokenizer.json digest {tokenizer_digest} is not the pinned one")

    # load_external_data=False: the weights are never parsed, and the HF
    # cache's symlinked blobs are not followed by onnx.
    model = onnx.load(str(model_path), load_external_data=False)
    patch_graph(model)
    relocate_external_data(model, SOURCE_DATA, PATCHED_DATA_FILE)
    payload = model.SerializeToString(deterministic=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        PATCHED_MODEL_FILE: lambda tmp: tmp.write_bytes(payload),
        PATCHED_DATA_FILE: lambda tmp: shutil.copyfile(data_path, tmp),
        PATCHED_TOKENIZER_FILE: lambda tmp: shutil.copyfile(tokenizer_path, tmp),
    }
    for name, write in outputs.items():
        tmp = out_dir / f".{name}.tmp"
        write(tmp)
        os.replace(tmp, out_dir / name)
    return {name: sha256_file(out_dir / name) for name in outputs}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="HF snapshot dir or flat dir with the q8 files")
    group.add_argument("--hf-home", type=Path, help="HF_HOME (or its hub/) holding the model cache")
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        digests = build(args.source, args.hf_home, args.out_dir)
    except PatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    pinned = EMBEDDINGGEMMA_GATHER_Q8_ARTIFACT.file_digests()
    for name, digest in digests.items():
        status = "pinned" if pinned.get(name) == digest else "NOT PINNED"
        print(f"{digest}  {name}  ({status})")
    return 0 if digests == pinned else 2


if __name__ == "__main__":
    raise SystemExit(main())
