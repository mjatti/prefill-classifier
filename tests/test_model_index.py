import json
import os
import struct
from pathlib import Path

import pytest

from helper.model_index import load_index


def _write_safetensors(path: Path, tensors):
    header = {}
    offset = 0
    payload = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payload.append(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    header_bytes += b" " * ((-len(header_bytes)) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for raw in payload:
            handle.write(raw)


def test_header_and_index_resolve_offsets(tmp_path: Path):
    raw_a = bytes(range(12))
    raw_b = struct.pack("<2f", 1.5, -2.5)
    tensors = {
        "a": ("BF16", (2, 3), raw_a),
        "b": ("F32", (2,), raw_b),
    }
    shard = tmp_path / "model.safetensors"
    _write_safetensors(shard, tensors)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": shard.name, "b": shard.name}})
    )

    index = load_index(tmp_path)
    assert index.tensor_count == 2
    assert index.total_bytes == 20
    assert index.dtype_bytes == {"BF16": 12, "F32": 8}

    info = index.tensors["a"]
    assert info.dtype == "BF16"
    assert info.shape == (2, 3)
    assert info.nbytes == 12
    with open(shard, "rb") as handle:
        assert os.pread(handle.fileno(), info.nbytes, info.offset) == raw_a
    info_b = index.tensors["b"]
    assert info_b.shape == (2,)
    assert info_b.nbytes == 8


def test_single_shard_without_index(tmp_path: Path):
    raw = bytes(range(8))
    shard = tmp_path / "model.safetensors"
    _write_safetensors(shard, {"x": ("F32", (2,), raw)})
    index = load_index(tmp_path)
    assert index.tensor_count == 1
    assert index.tensors["x"].dtype == "F32"


def test_bad_data_offsets_raise(tmp_path: Path):
    header = {
        "x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}
    }
    header_bytes = json.dumps(header).encode()
    header_bytes += b" " * ((-len(header_bytes)) % 8)
    shard = tmp_path / "model.safetensors"
    with open(shard, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(b"\x00" * 8)
    with pytest.raises(ValueError, match="data_offsets"):
        load_index(tmp_path)


