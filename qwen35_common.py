"""Shared Qwen3.5 computation and weight access for the streaming backends.

Underscored helpers are internal to this project and shared by both backends.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.activations import precise_swiglu, swiglu
from mlx_lm.models.base import (
    scaled_dot_product_attention,
)
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.qwen3_5 import TextModelArgs

from helper.model_index import SafetensorIndex, dtype_itemsize, load_index

PREAD_MAX_ONECALL = 1 << 30


@dataclass
class PrefillResult:
    layer_residuals: mx.array
    final_hidden: mx.array
    logits: mx.array
    token_count: int


def _pread_exact(
    fd: int, offset: int, nbytes: int, *, label: str
) -> Tuple[bytes, int]:
    chunks: List[bytes] = []
    remaining = int(nbytes)
    position = int(offset)
    calls = 0
    while remaining:
        chunk = os.pread(fd, min(remaining, PREAD_MAX_ONECALL), position)
        calls += 1
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {label} at {position}")
        chunks.append(chunk)
        position += len(chunk)
        remaining -= len(chunk)
    return (chunks[0] if len(chunks) == 1 else b"".join(chunks)), calls


def _decode_tensor(raw: bytes, dtype: str, shape: Sequence[int]) -> mx.array:
    if dtype == "BF16":
        array = mx.array(np.frombuffer(raw, dtype=np.uint16)).view(mx.bfloat16)
    elif dtype == "F32":
        array = mx.array(np.frombuffer(raw, dtype=np.float32))
    elif dtype == "F16":
        array = mx.array(np.frombuffer(raw, dtype=np.float16))
    elif dtype == "I32":
        array = mx.array(np.frombuffer(raw, dtype=np.int32))
    elif dtype == "I64":
        array = mx.array(np.frombuffer(raw, dtype=np.int64))
    else:
        raise ValueError(f"Unsupported tensor dtype: {dtype}")
    return array.reshape(tuple(int(dim) for dim in shape))


def resolve_model_path(model: str | Path, revision: Optional[str] = None) -> Path:
    """Return a local model directory, resolving a Hugging Face repo if needed."""
    path = Path(model).expanduser()
    if path.exists():
        return path
    # Do not treat a missing filesystem path as a Hugging Face repo id.
    if (
        path.is_absolute()
        or str(model).startswith((".", "~"))
        or ("/" in str(model) and path.parent.exists())
    ):
        raise FileNotFoundError(f"Model path does not exist: {path}")
    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(
                str(model), revision=revision, local_files_only=True
            )
        )
    except Exception:
        return Path(snapshot_download(str(model), revision=revision))


def read_model_config(model_dir: str | Path) -> tuple[Dict[str, Any], TextModelArgs]:
    model_dir = Path(model_dir)
    with open(model_dir / "config.json", "r", encoding="utf-8") as handle:
        config = json.load(handle)
    text_config = dict(config.get("text_config", config))
    # Some Qwen3.5 configs keep tying at the top level only.
    if "tie_word_embeddings" not in text_config and "tie_word_embeddings" in config:
        text_config["tie_word_embeddings"] = config["tie_word_embeddings"]
    return config, TextModelArgs.from_dict(text_config)


def validate_checkpoint(
    index: SafetensorIndex, args: TextModelArgs
) -> Dict[str, Any]:
    """Verify language-model tensor names, shapes, dtypes and attention layout."""
    prefix = "language_model.model"
    expected: Dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {}

    def add(
        name: str,
        shape: tuple[int, ...],
        dtypes: tuple[str, ...] = ("BF16",),
    ) -> None:
        expected[name] = (shape, dtypes)

    hidden = args.hidden_size
    vocab = args.vocab_size
    add(f"{prefix}.embed_tokens.weight", (vocab, hidden))
    if not args.tie_word_embeddings:
        add("language_model.lm_head.weight", (vocab, hidden))
    add(f"{prefix}.norm.weight", (hidden,))

    for layer_idx in range(args.num_hidden_layers):
        layer = f"{prefix}.layers.{layer_idx}"
        add(f"{layer}.input_layernorm.weight", (hidden,))
        add(f"{layer}.post_attention_layernorm.weight", (hidden,))
        is_linear = (layer_idx + 1) % args.full_attention_interval != 0
        if is_linear:
            key_dim = args.linear_key_head_dim * args.linear_num_key_heads
            value_dim = args.linear_value_head_dim * args.linear_num_value_heads
            conv_dim = 2 * key_dim + value_dim
            add(
                f"{layer}.linear_attn.in_proj_qkv.weight",
                (conv_dim, hidden),
            )
            add(
                f"{layer}.linear_attn.in_proj_z.weight",
                (value_dim, hidden),
            )
            add(
                f"{layer}.linear_attn.in_proj_b.weight",
                (args.linear_num_value_heads, hidden),
            )
            add(
                f"{layer}.linear_attn.in_proj_a.weight",
                (args.linear_num_value_heads, hidden),
            )
            add(
                f"{layer}.linear_attn.conv1d.weight",
                (conv_dim, args.linear_conv_kernel_dim, 1),
            )
            add(
                f"{layer}.linear_attn.A_log",
                (args.linear_num_value_heads,),
                ("F32", "BF16"),
            )
            add(
                f"{layer}.linear_attn.dt_bias",
                (args.linear_num_value_heads,),
            )
            add(
                f"{layer}.linear_attn.norm.weight",
                (args.linear_value_head_dim,),
            )
            add(
                f"{layer}.linear_attn.out_proj.weight",
                (hidden, value_dim),
            )
        else:
            add(
                f"{layer}.self_attn.q_proj.weight",
                (args.num_attention_heads * args.head_dim * 2, hidden),
            )
            add(
                f"{layer}.self_attn.k_proj.weight",
                (args.num_key_value_heads * args.head_dim, hidden),
            )
            add(
                f"{layer}.self_attn.v_proj.weight",
                (args.num_key_value_heads * args.head_dim, hidden),
            )
            add(
                f"{layer}.self_attn.o_proj.weight",
                (hidden, args.num_attention_heads * args.head_dim),
            )
            add(f"{layer}.self_attn.q_norm.weight", (args.head_dim,))
            add(f"{layer}.self_attn.k_norm.weight", (args.head_dim,))
        add(
            f"{layer}.mlp.gate_proj.weight",
            (args.intermediate_size, hidden),
        )
        add(
            f"{layer}.mlp.up_proj.weight",
            (args.intermediate_size, hidden),
        )
        add(
            f"{layer}.mlp.down_proj.weight",
            (hidden, args.intermediate_size),
        )

    for name, (shape, dtypes) in expected.items():
        info = index.tensors.get(name)
        if info is None:
            raise ValueError(f"Missing required tensor: {name}")
        if tuple(info.shape) != shape:
            raise ValueError(
                f"{name}: shape {info.shape} does not match expected {shape}"
            )
        if info.dtype not in dtypes:
            raise ValueError(
                f"{name}: dtype {info.dtype} not in expected {dtypes}"
            )

    language_bytes = sum(
        info.nbytes
        for name, info in index.tensors.items()
        if name.startswith("language_model.")
    )
    linear_layers = sum(
        1
        for i in range(args.num_hidden_layers)
        if (i + 1) % args.full_attention_interval != 0
    )
    return {
        "checked_tensors": len(expected),
        "tensor_count": index.tensor_count,
        "total_weight_bytes": index.total_bytes,
        "language_model_bytes": language_bytes,
        "dtype_bytes": dict(sorted(index.dtype_bytes.items())),
        "tie_word_embeddings": bool(args.tie_word_embeddings),
        "lm_head": not bool(args.tie_word_embeddings),
        "num_hidden_layers": args.num_hidden_layers,
        "linear_attention_layers": linear_layers,
        "full_attention_layers": args.num_hidden_layers - linear_layers,
        "hidden_size": args.hidden_size,
        "vocab_size": args.vocab_size,
        "intermediate_size": args.intermediate_size,
        "num_attention_heads": args.num_attention_heads,
        "num_key_value_heads": args.num_key_value_heads,
        "head_dim": args.head_dim,
        "linear_num_key_heads": args.linear_num_key_heads,
        "linear_num_value_heads": args.linear_num_value_heads,
        "linear_key_head_dim": args.linear_key_head_dim,
        "linear_value_head_dim": args.linear_value_head_dim,
    }


@dataclass
class OOCStats:
    full_tensor_reads: int = 0
    full_tensor_bytes: int = 0
    embedding_row_reads: int = 0
    embedding_row_bytes: int = 0
    vocab_block_reads: int = 0
    vocab_block_bytes: int = 0
    class_head_row_reads: int = 0
    class_head_row_bytes: int = 0
    pread_calls: int = 0
    bytes_read: int = 0
    read_seconds: float = 0.0
    decode_seconds: float = 0.0
    gpu_eval_seconds: float = 0.0
    live_weight_bytes: int = 0
    peak_live_weight_bytes: int = 0
    peak_mlx_memory_bytes: int = 0

    @property
    def tensor_reads(self) -> int:
        return (
            self.full_tensor_reads
            + self.embedding_row_reads
            + self.vocab_block_reads
            + self.class_head_row_reads
        )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["tensor_reads"] = self.tensor_reads
        return data


class WeightHandle:
    """A live MLX weight tensor, released on context-manager exit."""

    def __init__(self, store: "WeightStore", name: str, array: mx.array):
        self.store = store
        self.name = name
        self.array: Optional[mx.array] = array
        self.nbytes = int(array.nbytes)
        store._acquire(self.nbytes)

    def __enter__(self) -> "WeightHandle":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.array = None
        self.store._release(self.nbytes)
        if self.store.clear_cache_on_release:
            mx.clear_cache()


class WeightStore:
    """Read individual tensors from safetensors files by absolute byte offset."""

    def __init__(self, model_dir: str | Path, *, index: Optional[SafetensorIndex] = None):
        self.index: SafetensorIndex = index if index is not None else load_index(model_dir)
        self.stats = OOCStats()
        self._files: Dict[Path, Any] = {}
        self.clear_cache_on_release = True
        self._ledger_lock = threading.Lock()

    def __enter__(self) -> "WeightStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        for handle in self._files.values():
            handle.close()
        self._files.clear()

    def _fd(self, path: Path):
        if path not in self._files:
            self._files[path] = open(path, "rb", buffering=0)
        return self._files[path].fileno()

    def _pread(self, path: Path, nbytes: int, offset: int) -> bytes:
        start = time.perf_counter()
        data, calls = _pread_exact(self._fd(path), offset, nbytes, label=str(path))
        self.stats.pread_calls += calls
        self.stats.bytes_read += len(data)
        self.stats.read_seconds += time.perf_counter() - start
        return data

    def _decode(self, raw: bytes, dtype: str, shape: Sequence[int]) -> mx.array:
        start = time.perf_counter()
        array = _decode_tensor(raw, dtype, shape)
        self.stats.decode_seconds += time.perf_counter() - start
        return array

    def _acquire(self, nbytes: int) -> None:
        with self._ledger_lock:
            self.stats.live_weight_bytes += nbytes
            self.stats.peak_live_weight_bytes = max(
                self.stats.peak_live_weight_bytes, self.stats.live_weight_bytes
            )

    def _release(self, nbytes: int) -> None:
        with self._ledger_lock:
            self.stats.live_weight_bytes -= nbytes
            if self.stats.live_weight_bytes < 0:
                raise RuntimeError("Weight ledger underflow")

    def load(self, name: str) -> WeightHandle:
        info = self.index.tensors[name]
        raw = self._pread(info.file, info.nbytes, info.offset)
        array = self._decode(raw, info.dtype, info.shape)
        self.stats.full_tensor_reads += 1
        self.stats.full_tensor_bytes += info.nbytes
        return WeightHandle(self, name, array)

    def _load_rows(self, name: str, row_ids: Sequence[int]) -> Tuple[mx.array, int]:
        info = self.index.tensors[name]
        if len(info.shape) != 2:
            raise ValueError(f"{name} is not a 2-D row-major tensor")
        row_bytes = info.shape[1] * dtype_itemsize(info.dtype)
        row_ids = [int(row) for row in row_ids]
        buffer = bytearray(len(row_ids) * row_bytes)
        for position, row_id in enumerate(row_ids):
            if row_id < 0 or row_id >= info.shape[0]:
                raise IndexError(f"{name}: row {row_id} outside {info.shape[0]}")
            data = self._pread(
                info.file, row_bytes, info.offset + row_id * row_bytes
            )
            buffer[position * row_bytes : (position + 1) * row_bytes] = data
        array = self._decode(buffer, info.dtype, (len(row_ids), info.shape[1]))
        return array, len(row_ids) * row_bytes

    def load_rows(self, name: str, row_ids: Sequence[int]) -> WeightHandle:
        array, nbytes = self._load_rows(name, row_ids)
        self.stats.embedding_row_reads += len(row_ids)
        self.stats.embedding_row_bytes += nbytes
        return WeightHandle(self, name, array)

    def load_class_rows(self, name: str, row_ids: Sequence[int]) -> WeightHandle:
        array, nbytes = self._load_rows(name, row_ids)
        self.stats.class_head_row_reads += len(row_ids)
        self.stats.class_head_row_bytes += nbytes
        return WeightHandle(self, name, array)

    def load_row_range(self, name: str, start: int, stop: int) -> WeightHandle:
        info = self.index.tensors[name]
        if len(info.shape) != 2:
            raise ValueError(f"{name} is not a 2-D row-major tensor")
        row_bytes = info.shape[1] * dtype_itemsize(info.dtype)
        nbytes = (stop - start) * row_bytes
        raw = self._pread(info.file, nbytes, info.offset + start * row_bytes)
        array = self._decode(raw, info.dtype, (stop - start, info.shape[1]))
        self.stats.vocab_block_reads += 1
        self.stats.vocab_block_bytes += nbytes
        return WeightHandle(self, name, array)

    def summary(self) -> Dict[str, Any]:
        language_bytes = sum(
            info.nbytes
            for name, info in self.index.tensors.items()
            if name.startswith("language_model.")
        )
        other_bytes = self.index.total_bytes - language_bytes
        return {
            "model_dir": str(self.index.model_dir),
            "tensor_count": self.index.tensor_count,
            "total_weight_bytes": self.index.total_bytes,
            "language_model_tensor_count": sum(
                1
                for name in self.index.tensors
                if name.startswith("language_model.")
            ),
            "language_model_bytes": language_bytes,
            "other_tensor_count": sum(
                1
                for name in self.index.tensors
                if not name.startswith("language_model.")
            ),
            "other_bytes": other_bytes,
            "dtype_bytes": dict(sorted(self.index.dtype_bytes.items())),
        }


def _gather_embeddings(store, name, token_ids, hidden_size, evaluate):
    unique, inverse = np.unique(token_ids.reshape(-1), return_inverse=True)
    with store.load_rows(name, unique) as rows:
        hidden = mx.take(rows.array, mx.array(inverse.astype(np.int32)), axis=0)
        hidden = hidden.reshape(*token_ids.shape, hidden_size)
        evaluate(hidden)
    return hidden, len(unique)


def _project_output(store, name, hidden, vocab_size, block_rows, class_ids, evaluate):
    if hidden.ndim == 1:
        hidden = hidden[None, :]
    if class_ids:
        with store.load_class_rows(name, class_ids) as rows:
            logits = hidden @ rows.array.T
            evaluate(logits)
        return logits, 1, len(class_ids)
    blocks = []
    for start in range(0, vocab_size, block_rows):
        stop = min(start + block_rows, vocab_size)
        with store.load_row_range(name, start, stop) as rows:
            logits = hidden @ rows.array.T
            evaluate(logits)
        blocks.append(logits)
    logits = blocks[0] if len(blocks) == 1 else mx.concatenate(blocks, axis=1)
    return logits, len(blocks), vocab_size


class _Qwen35Compute:
    """Qwen3.5 computation shared by the streaming backends."""

    PREFIX = "language_model.model"
    EMBED = f"{PREFIX}.embed_tokens.weight"
    FINAL_NORM = f"{PREFIX}.norm.weight"

    def _eval(self, *arrays: mx.array) -> None:
        start = time.perf_counter()
        mx.eval(*arrays)
        end = time.perf_counter()
        self.stats.gpu_eval_seconds += end - start
        if self.record_events:
            self.eval_events.append((start, end))

    def _layer_name(self, layer_idx: int, suffix: str) -> str:
        return f"{self.PREFIX}.layers.{layer_idx}.{suffix}"



    def _rms_norm(self, x: mx.array, name: str) -> mx.array:
        with self.store.load(name) as weight:
            out = mx.fast.rms_norm(x, weight.array, self.eps)
            self._eval(out)
        return out





    def _output_projection(self, final_hidden: mx.array) -> mx.array:
        logits, _, _ = _project_output(
            self.store, self.output_weight_name, final_hidden, self.args.vocab_size,
            self.vocab_block_rows, self.class_token_ids if self.class_only_head else (),
            self._eval,
        )
        if not self.class_only_head:
            self._eval(logits)
        return logits

    def _embed_shared(
        self, prefix_ids: np.ndarray, suffix_ids: np.ndarray
    ) -> tuple[mx.array, mx.array]:
        prefix_len = int(prefix_ids.shape[0])
        batch, suffix_len = suffix_ids.shape
        flat = np.concatenate([prefix_ids.reshape(-1), suffix_ids.reshape(-1)])
        all_hidden, _ = _gather_embeddings(
            self.store, self.EMBED, flat, self.args.hidden_size, self._eval
        )
        prefix_hidden = all_hidden[:prefix_len].reshape(
            1, prefix_len, self.args.hidden_size
        )
        suffix_hidden = all_hidden[prefix_len:].reshape(
            batch, suffix_len, self.args.hidden_size
        )
        return prefix_hidden, suffix_hidden

    def _linear_pair(
        self, prefix: mx.array, suffix: mx.array, name: str
    ) -> tuple[mx.array, mx.array]:
        with self.store.load(name) as weight:
            prefix_out = prefix @ weight.array.T
            suffix_out = suffix @ weight.array.T
            self._eval(prefix_out, suffix_out)
        return prefix_out, suffix_out

    def _rms_norm_pair(
        self, prefix: mx.array, suffix: mx.array, name: str
    ) -> tuple[mx.array, mx.array]:
        with self.store.load(name) as weight:
            prefix_out = mx.fast.rms_norm(prefix, weight.array, self.eps)
            suffix_out = mx.fast.rms_norm(suffix, weight.array, self.eps)
            self._eval(prefix_out, suffix_out)
        return prefix_out, suffix_out

    def _mlp_shared(
        self, prefix: mx.array, suffix: mx.array, layer_idx: int
    ) -> tuple[mx.array, mx.array]:
        prefix_gate, suffix_gate = self._linear_pair(
            prefix,
            suffix,
            self._layer_name(layer_idx, "mlp.gate_proj.weight"),
        )
        prefix_up, suffix_up = self._linear_pair(
            prefix,
            suffix,
            self._layer_name(layer_idx, "mlp.up_proj.weight"),
        )
        prefix_act = swiglu(prefix_gate, prefix_up)
        suffix_act = swiglu(suffix_gate, suffix_up)
        return self._linear_pair(
            prefix_act,
            suffix_act,
            self._layer_name(layer_idx, "mlp.down_proj.weight"),
        )

    def _full_attention_shared(
        self,
        prefix_x: mx.array,
        suffix_x: mx.array,
        layer_idx: int,
        prefix_len: int,
        suffix_lengths: Sequence[int],
    ) -> tuple[mx.array, mx.array]:
        args = self.args
        batch, suffix_len, _ = suffix_x.shape
        prefix_batch, prefix_seq, _ = prefix_x.shape
        if prefix_batch != 1 or prefix_seq != prefix_len:
            raise ValueError("Shared-prefix hidden state has an unexpected shape")

        prefix_q_out, suffix_q_out = self._linear_pair(
            prefix_x,
            suffix_x,
            self._layer_name(layer_idx, "self_attn.q_proj.weight"),
        )
        prefix_q, prefix_gate = mx.split(
            prefix_q_out.reshape(prefix_batch, prefix_len, args.num_attention_heads, -1),
            2,
            axis=-1,
        )
        suffix_q, suffix_gate = mx.split(
            suffix_q_out.reshape(batch, suffix_len, args.num_attention_heads, -1),
            2,
            axis=-1,
        )
        prefix_gate = prefix_gate.reshape(prefix_batch, prefix_len, -1)
        suffix_gate = suffix_gate.reshape(batch, suffix_len, -1)

        prefix_k, suffix_k = self._linear_pair(
            prefix_x,
            suffix_x,
            self._layer_name(layer_idx, "self_attn.k_proj.weight"),
        )
        prefix_v, suffix_v = self._linear_pair(
            prefix_x,
            suffix_x,
            self._layer_name(layer_idx, "self_attn.v_proj.weight"),
        )

        prefix_q, suffix_q = self._rms_norm_pair(
            prefix_q,
            suffix_q,
            self._layer_name(layer_idx, "self_attn.q_norm.weight"),
        )
        prefix_k, suffix_k = self._rms_norm_pair(
            prefix_k.reshape(prefix_batch, prefix_len, args.num_key_value_heads, -1),
            suffix_k.reshape(batch, suffix_len, args.num_key_value_heads, -1),
            self._layer_name(layer_idx, "self_attn.k_norm.weight"),
        )
        prefix_v = prefix_v.reshape(
            prefix_batch, prefix_len, args.num_key_value_heads, -1
        )
        suffix_v = suffix_v.reshape(
            batch, suffix_len, args.num_key_value_heads, -1
        )

        prefix_q = prefix_q.transpose(0, 2, 1, 3)
        suffix_q = suffix_q.transpose(0, 2, 1, 3)
        prefix_k = prefix_k.transpose(0, 2, 1, 3)
        suffix_k = suffix_k.transpose(0, 2, 1, 3)
        prefix_v = prefix_v.transpose(0, 2, 1, 3)
        suffix_v = suffix_v.transpose(0, 2, 1, 3)

        prefix_q = self.rope(prefix_q)
        prefix_k = self.rope(prefix_k)
        suffix_q = self.rope(suffix_q, offset=prefix_len)
        suffix_k = self.rope(suffix_k, offset=prefix_len)

        prefix_out = scaled_dot_product_attention(
            prefix_q,
            prefix_k,
            prefix_v,
            cache=None,
            scale=args.head_dim**-0.5,
            mask="causal",
        )
        prefix_k_batch = mx.repeat(prefix_k, batch, axis=0)
        prefix_v_batch = mx.repeat(prefix_v, batch, axis=0)
        suffix_keys = mx.concatenate([prefix_k_batch, suffix_k], axis=2)
        suffix_values = mx.concatenate([prefix_v_batch, suffix_v], axis=2)

        valid = mx.array([int(length) for length in suffix_lengths])[:, None, None]
        query_positions = mx.arange(suffix_len)[None, :, None]
        key_positions = mx.arange(suffix_len)[None, None, :]
        suffix_mask = (query_positions >= key_positions) & (key_positions < valid)
        suffix_mask = suffix_mask[:, None, :, :]
        prefix_mask = mx.ones((batch, 1, suffix_len, prefix_len), dtype=mx.bool_)
        mask = mx.concatenate([prefix_mask, suffix_mask], axis=-1)

        suffix_out = scaled_dot_product_attention(
            suffix_q,
            suffix_keys,
            suffix_values,
            cache=None,
            scale=args.head_dim**-0.5,
            mask=mask,
        )
        prefix_out = prefix_out.transpose(0, 2, 1, 3).reshape(
            prefix_batch, prefix_len, -1
        )
        suffix_out = suffix_out.transpose(0, 2, 1, 3).reshape(
            batch, suffix_len, -1
        )
        prefix_out = prefix_out * mx.sigmoid(prefix_gate)
        suffix_out = suffix_out * mx.sigmoid(suffix_gate)
        return self._linear_pair(
            prefix_out,
            suffix_out,
            self._layer_name(layer_idx, "self_attn.o_proj.weight"),
        )

    def _linear_attention_shared(
        self,
        prefix_x: mx.array,
        suffix_x: mx.array,
        layer_idx: int,
        suffix_lengths: Sequence[int],
    ) -> tuple[mx.array, mx.array]:
        args = self.args
        prefix_batch, prefix_seq, _ = prefix_x.shape
        batch, suffix_len, _ = suffix_x.shape
        head_k_dim = args.linear_key_head_dim
        head_v_dim = args.linear_value_head_dim
        num_k_heads = args.linear_num_key_heads
        num_v_heads = args.linear_num_value_heads
        key_dim = head_k_dim * num_k_heads
        value_dim = head_v_dim * num_v_heads
        conv_dim = key_dim * 2 + value_dim

        prefix_qkv, suffix_qkv = self._linear_pair(
            prefix_x,
            suffix_x,
            self._layer_name(layer_idx, "linear_attn.in_proj_qkv.weight"),
        )
        prefix_z, suffix_z = self._linear_pair(
            prefix_x,
            suffix_x,
            self._layer_name(layer_idx, "linear_attn.in_proj_z.weight"),
        )
        prefix_b, suffix_b = self._linear_pair(
            prefix_x,
            suffix_x,
            self._layer_name(layer_idx, "linear_attn.in_proj_b.weight"),
        )
        prefix_a, suffix_a = self._linear_pair(
            prefix_x,
            suffix_x,
            self._layer_name(layer_idx, "linear_attn.in_proj_a.weight"),
        )
        prefix_z = prefix_z.reshape(
            prefix_batch, prefix_seq, num_v_heads, head_v_dim
        )
        suffix_z = suffix_z.reshape(batch, suffix_len, num_v_heads, head_v_dim)

        conv_pad = args.linear_conv_kernel_dim - 1
        prefix_conv_state = mx.zeros(
            (prefix_batch, conv_pad, conv_dim), dtype=prefix_x.dtype
        )
        prefix_conv_input = mx.concatenate(
            [prefix_conv_state, prefix_qkv], axis=1
        )
        suffix_conv_state = mx.repeat(
            prefix_conv_input[:, -conv_pad:, :], batch, axis=0
        )
        suffix_conv_input = mx.concatenate(
            [suffix_conv_state, suffix_qkv], axis=1
        )
        with self.store.load(
            self._layer_name(layer_idx, "linear_attn.conv1d.weight")
        ) as conv_weight:
            prefix_conv_out = nn.silu(
                mx.conv1d(
                    prefix_conv_input,
                    conv_weight.array,
                    stride=1,
                    padding=0,
                    dilation=1,
                    groups=conv_dim,
                )
            )
            suffix_conv_out = nn.silu(
                mx.conv1d(
                    suffix_conv_input,
                    conv_weight.array,
                    stride=1,
                    padding=0,
                    dilation=1,
                    groups=conv_dim,
                )
            )
            self._eval(prefix_conv_out, suffix_conv_out)

        prefix_q, prefix_k, prefix_v = [
            tensor.reshape(prefix_batch, prefix_seq, heads, dim)
            for tensor, heads, dim in zip(
                mx.split(prefix_conv_out, [key_dim, 2 * key_dim], -1),
                [num_k_heads, num_k_heads, num_v_heads],
                [head_k_dim, head_k_dim, head_v_dim],
            )
        ]
        suffix_q, suffix_k, suffix_v = [
            tensor.reshape(batch, suffix_len, heads, dim)
            for tensor, heads, dim in zip(
                mx.split(suffix_conv_out, [key_dim, 2 * key_dim], -1),
                [num_k_heads, num_k_heads, num_v_heads],
                [head_k_dim, head_k_dim, head_v_dim],
            )
        ]
        prefix_q, prefix_k = normalize_qk(
            prefix_q, prefix_k, inv_scale=head_k_dim**-0.5, eps=1e-6
        )
        suffix_q, suffix_k = normalize_qk(
            suffix_q, suffix_k, inv_scale=head_k_dim**-0.5, eps=1e-6
        )

        with self.store.load(
            self._layer_name(layer_idx, "linear_attn.A_log")
        ) as A_log, self.store.load(
            self._layer_name(layer_idx, "linear_attn.dt_bias")
        ) as dt_bias:
            prefix_out, prefix_state = gated_delta_update(
                prefix_q,
                prefix_k,
                prefix_v,
                prefix_a,
                prefix_b,
                A_log.array,
                dt_bias.array,
                state=None,
                mask=None,
                use_kernel=True,
            )
            suffix_state = mx.repeat(prefix_state, batch, axis=0)
            suffix_out, _ = gated_delta_update(
                suffix_q,
                suffix_k,
                suffix_v,
                suffix_a,
                suffix_b,
                A_log.array,
                dt_bias.array,
                state=suffix_state,
                mask=None,
                use_kernel=True,
            )
            self._eval(prefix_out, suffix_out, prefix_state)

        with self.store.load(
            self._layer_name(layer_idx, "linear_attn.norm.weight")
        ) as norm_weight:
            prefix_norm = mx.fast.rms_norm(
                prefix_out, norm_weight.array, self.eps
            )
            suffix_norm = mx.fast.rms_norm(
                suffix_out, norm_weight.array, self.eps
            )
            prefix_out = precise_swiglu(prefix_out, prefix_z, prefix_norm)
            suffix_out = precise_swiglu(suffix_out, suffix_z, suffix_norm)
            self._eval(prefix_out, suffix_out)

        prefix_out = prefix_out.reshape(prefix_batch, prefix_seq, -1)
        suffix_out = suffix_out.reshape(batch, suffix_len, -1)
        return self._linear_pair(
            prefix_out,
            suffix_out,
            self._layer_name(layer_idx, "linear_attn.out_proj.weight"),
        )

    def _layer_shared(
        self,
        prefix_x: mx.array,
        suffix_x: mx.array,
        layer_idx: int,
        prefix_len: int,
        suffix_lengths: Sequence[int],
    ) -> tuple[mx.array, mx.array]:
        prefix_norm, suffix_norm = self._rms_norm_pair(
            prefix_x,
            suffix_x,
            self._layer_name(layer_idx, "input_layernorm.weight"),
        )
        is_linear = (layer_idx + 1) % self.args.full_attention_interval != 0
        if is_linear:
            prefix_residual, suffix_residual = self._linear_attention_shared(
                prefix_norm, suffix_norm, layer_idx, suffix_lengths
            )
        else:
            prefix_residual, suffix_residual = self._full_attention_shared(
                prefix_norm,
                suffix_norm,
                layer_idx,
                prefix_len,
                suffix_lengths,
            )
        prefix_hidden = prefix_x + prefix_residual
        suffix_hidden = suffix_x + suffix_residual
        prefix_mlp_input, suffix_mlp_input = self._rms_norm_pair(
            prefix_hidden,
            suffix_hidden,
            self._layer_name(layer_idx, "post_attention_layernorm.weight"),
        )
        prefix_mlp, suffix_mlp = self._mlp_shared(
            prefix_mlp_input, suffix_mlp_input, layer_idx
        )
        prefix_out = prefix_hidden + prefix_mlp
        suffix_out = suffix_hidden + suffix_mlp
        self._eval(prefix_out, suffix_out)
        return prefix_out, suffix_out

    @staticmethod
    def _last_valid_shared(
        prefix_hidden: mx.array,
        suffix_hidden: mx.array,
        suffix_lengths: Sequence[int],
    ) -> mx.array:
        suffix_len = suffix_hidden.shape[1]
        indices = mx.array(
            [max(int(length) - 1, 0) for length in suffix_lengths]
        )
        suffix_last = mx.take_along_axis(
            suffix_hidden, indices[:, None, None], axis=1
        )[:, 0, :]
        prefix_last = prefix_hidden[0, -1, :]
        has_suffix = mx.array([int(length) > 0 for length in suffix_lengths])
        return mx.where(has_suffix[:, None], suffix_last, prefix_last[None, :])
