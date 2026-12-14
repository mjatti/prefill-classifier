import json
import os
import struct
from pathlib import Path

import pytest


def _write_safetensors(path, tensors):
    header, data = {}, b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def test_repack_saves_offsets_and_loads_without_reading_headers(tmp_path, monkeypatch):
    import subprocess
    import sys
    import helper.model_index as model_index

    source = tmp_path / "source"
    source.mkdir()
    name = "language_model.model.layers.0.input_layernorm.weight"
    raw = struct.pack("<2f", 1.5, -2.5)
    _write_safetensors(source / "model.safetensors", {name: ("F32", (2,), raw)})
    destination = tmp_path / "layered"
    script = Path(__file__).resolve().parents[1] / "helper" / "repack_by_layer.py"
    subprocess.run([sys.executable, str(script), str(source), str(destination)], check=True)
    monkeypatch.setattr(model_index, "parse_safetensors_header", lambda *a: pytest.fail("header was read"))
    info = model_index.load_index(destination).tensors[name]
    with open(info.file, "rb") as handle:
        assert os.pread(handle.fileno(), info.nbytes, info.offset) == raw
