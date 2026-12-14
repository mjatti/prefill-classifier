"""Parse safetensors headers and model indexes without loading tensor data."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

_DTYPE_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def dtype_itemsize(dtype: str) -> int:
    try:
        return _DTYPE_ITEMSIZE[dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported safetensors dtype: {dtype}") from exc


@dataclass(frozen=True)
class TensorInfo:
    name: str
    file: Path
    dtype: str
    shape: Tuple[int, ...]
    offset: int  # absolute byte offset in file
    nbytes: int


@dataclass
class SafetensorIndex:
    model_dir: Path
    tensors: Dict[str, TensorInfo]
    total_bytes: int
    dtype_bytes: Dict[str, int]

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)


def parse_safetensors_header(path: str | Path) -> Tuple[dict, int, int]:
    """Return (header, data_start, file_size) after reading only the header."""
    path = Path(path)
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors length prefix")
        header_len = struct.unpack("<Q", prefix)[0]
        raw_header = handle.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"{path}: truncated safetensors header")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid safetensors header JSON") from exc
    return header, 8 + header_len, path.stat().st_size


def load_index(model_dir: str | Path, *, use_saved_offsets: bool = True) -> SafetensorIndex:
    """Resolve every tensor's file, dtype, shape, byte offset and byte length."""
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as handle:
            index = json.load(handle)
        weight_map = index.get("weight_map", {})
        saved = index.get("tensor_offsets") if use_saved_offsets else None
        if saved is not None:
            if set(saved) != set(weight_map):
                raise ValueError("Saved tensor offsets do not match weight_map")
            tensors = {}
            dtype_bytes: Dict[str, int] = {}
            file_sizes = {}
            total_bytes = 0
            for name, entry in saved.items():
                file_path = model_dir / weight_map[name]
                if file_path not in file_sizes:
                    file_sizes[file_path] = file_path.stat().st_size
                dtype = entry["dtype"]
                shape = tuple(int(dim) for dim in entry["shape"])
                offset = int(entry["offset"])
                nbytes = dtype_itemsize(dtype)
                for dim in shape:
                    if dim < 0:
                        raise ValueError(f"Negative dimension for {name}")
                    nbytes *= dim
                if offset < 8 or offset + nbytes > file_sizes[file_path]:
                    raise ValueError(f"Invalid saved tensor offset for {name}")
                tensors[name] = TensorInfo(name, file_path, dtype, shape, offset, nbytes)
                dtype_bytes[dtype] = dtype_bytes.get(dtype, 0) + nbytes
                total_bytes += nbytes
            if not tensors:
                raise ValueError(f"No tensors found in {model_dir}")
            return SafetensorIndex(model_dir, tensors, total_bytes, dtype_bytes)
        files = sorted({model_dir / filename for filename in weight_map.values()})
    else:
        files = sorted(model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors files found in {model_dir}")
        weight_map = None

    tensors: Dict[str, TensorInfo] = {}
    dtype_bytes: Dict[str, int] = {}
    total_bytes = 0
    for file_path in files:
        if not file_path.exists():
            raise FileNotFoundError(f"Missing safetensors shard: {file_path}")
        header, data_start, file_size = parse_safetensors_header(file_path)
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            if weight_map is not None and name not in weight_map:
                continue
            if weight_map is not None and (model_dir / weight_map[name]) != file_path:
                continue
            dtype = entry["dtype"]
            shape = tuple(int(dim) for dim in entry["shape"])
            start, end = (int(value) for value in entry["data_offsets"])
            nbytes = dtype_itemsize(dtype)
            for dim in shape:
                nbytes *= dim
            if end - start != nbytes:
                raise ValueError(
                    f"{file_path}:{name}: data_offsets span {end - start} bytes, "
                    f"expected {nbytes} from dtype/shape"
                )
            absolute_offset = data_start + start
            if absolute_offset + nbytes > file_size:
                raise ValueError(f"{file_path}:{name}: tensor extends past EOF")
            tensors[name] = TensorInfo(
                name=name,
                file=file_path,
                dtype=dtype,
                shape=shape,
                offset=absolute_offset,
                nbytes=nbytes,
            )
            dtype_bytes[dtype] = dtype_bytes.get(dtype, 0) + nbytes
            total_bytes += nbytes

    if weight_map is not None:
        missing = sorted(set(weight_map) - set(tensors))
        if missing:
            raise ValueError(f"Index names not found in shards: {missing[:5]}")
    if not tensors:
        raise ValueError(f"No tensors found in {model_dir}")

    return SafetensorIndex(
        model_dir=model_dir,
        tensors=tensors,
        total_bytes=total_bytes,
        dtype_bytes=dtype_bytes,
    )
