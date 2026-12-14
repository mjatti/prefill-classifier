#!/usr/bin/env python3
"""Copy a safetensors checkpoint into one file per text transformer layer."""

import argparse
import hashlib
import json
import shutil
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helper.model_index import load_index

CHUNK = 8 * 1024 * 1024
PREFIX = "language_model.model.layers."
LAYER_ORDER = (
    "input_layernorm.weight",
    "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
    "linear_attn.conv1d.weight", "linear_attn.A_log", "linear_attn.dt_bias",
    "linear_attn.norm.weight", "linear_attn.out_proj.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight",
    "self_attn.v_proj.weight", "self_attn.q_norm.weight",
    "self_attn.k_norm.weight", "self_attn.o_proj.weight",
    "post_attention_layernorm.weight", "mlp.gate_proj.weight",
    "mlp.up_proj.weight", "mlp.down_proj.weight",
)


def digest_range(path, offset, size):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        while size:
            data = f.read(min(CHUNK, size))
            if not data:
                raise EOFError(f"Unexpected EOF in {path}")
            digest.update(data)
            size -= len(data)
    return digest.digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    if destination == source or source in destination.parents:
        parser.error("Destination must be separate from the source directory")
    index = load_index(source)
    groups = defaultdict(list)
    for tensor in index.tensors.values():
        if tensor.name.startswith(PREFIX):
            layer = int(tensor.name[len(PREFIX):].split(".", 1)[0])
            filename = f"layer-{layer:03d}.safetensors"
        elif tensor.name == "language_model.model.embed_tokens.weight":
            filename = "embeddings.safetensors"
        elif tensor.name == "language_model.lm_head.weight":
            filename = "output-head.safetensors"
        elif tensor.name == "language_model.model.norm.weight":
            filename = "final-norm.safetensors"
        elif tensor.name.startswith("vision_tower."):
            filename = "vision.safetensors"
        else:
            filename = "other.safetensors"
        groups[filename].append(tensor)

    destination.mkdir(parents=True, exist_ok=False)
    for path in source.iterdir():
        if path.is_file() and not path.name.endswith(".safetensors") and path.name != "model.safetensors.index.json":
            shutil.copy2(path, destination / path.name)

    weight_map = {}
    tensor_offsets = {}
    file_order = {"embeddings.safetensors": 0, "final-norm.safetensors": 2,
                  "output-head.safetensors": 3, "vision.safetensors": 4}
    for filename, tensors in sorted(
        groups.items(), key=lambda item: (file_order.get(item[0], 1 if item[0].startswith("layer-") else 5), item[0])
    ):
        if filename.startswith("layer-"):
            def tensor_order(t):
                suffix = t.name[len(PREFIX):].split(".", 1)[1]
                if suffix not in LAYER_ORDER:
                    raise ValueError(f"Unknown layer tensor: {t.name}")
                return LAYER_ORDER.index(suffix)
            tensors.sort(key=tensor_order)
        else:
            tensors.sort(key=lambda t: t.name)
        header = {"__metadata__": {"format": "mlx"}}
        offset = 0
        for tensor in tensors:
            header[tensor.name] = {"dtype": tensor.dtype, "shape": tensor.shape,
                                   "data_offsets": [offset, offset + tensor.nbytes]}
            offset += tensor.nbytes
            weight_map[tensor.name] = filename
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        for tensor in tensors:
            entry = header[tensor.name]
            tensor_offsets[tensor.name] = {
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "offset": 8 + len(raw) + entry["data_offsets"][0],
            }
        output = destination / filename
        started = time.monotonic()
        copied_bytes = 0
        last_report = started
        with open(output, "wb") as out:
            out.write(struct.pack("<Q", len(raw)))
            out.write(raw)
            for tensor in tensors:
                with open(tensor.file, "rb") as src:
                    src.seek(tensor.offset)
                    remaining = tensor.nbytes
                    while remaining:
                        data = src.read(min(CHUNK, remaining))
                        if not data:
                            raise EOFError(f"Unexpected EOF in {tensor.file}")
                        out.write(data)
                        remaining -= len(data)
                        copied_bytes += len(data)
                        now = time.monotonic()
                        if now - last_report >= 1:
                            print(
                                f"\r{filename}: {copied_bytes / 1024**3:.2f}/"
                                f"{offset / 1024**3:.2f} GiB, "
                                f"{copied_bytes / (now - started) / 1024**2:.0f} MiB/s",
                                end="", flush=True,
                            )
                            last_report = now
        elapsed = time.monotonic() - started
        print(
            f"\rWrote {filename}: {offset / 1024**3:.2f} GiB, "
            f"{copied_bytes / elapsed / 1024**2:.0f} MiB/s     ", flush=True,
        )

    (destination / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": index.total_bytes}, "weight_map": weight_map,
                    "tensor_offsets": tensor_offsets}, indent=2) + "\n"
    )
    copied = load_index(destination, use_saved_offsets=False)
    saved = load_index(destination)
    if set(copied.tensors) != set(index.tensors):
        raise ValueError("Tensor names differ")
    for name, original in index.tensors.items():
        new = copied.tensors[name]
        if (original.shape, original.dtype, original.nbytes) != (new.shape, new.dtype, new.nbytes):
            raise ValueError(f"Tensor metadata differs: {name}")
        if saved.tensors[name] != new:
            raise ValueError(f"Saved tensor offset differs: {name}")
        if digest_range(original.file, original.offset, original.nbytes) != digest_range(new.file, new.offset, new.nbytes):
            raise ValueError(f"Tensor bytes differ: {name}")
    print(f"Verified {len(index.tensors)} tensors byte for byte.")


if __name__ == "__main__":
    main()
