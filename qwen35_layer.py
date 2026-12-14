"""Per-layer asynchronous GPU streaming."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm.models.qwen3_5 import TextModelArgs
from mlx_lm.models.rope_utils import initialize_rope

from helper.model_index import SafetensorIndex, TensorInfo, dtype_itemsize, load_index
from qwen35_common import (PrefillResult, WeightStore, _Qwen35Compute, _gather_embeddings,
    _project_output, _pread_exact, _decode_tensor, read_model_config)

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from types import SimpleNamespace

@dataclass
class PerLayerStreamingStats:
    layers_streamed: int = 0
    reads: int = 0
    bytes_read: int = 0
    read_seconds: float = 0.0
    prefetch_wait_seconds: float = 0.0
    materialize_seconds: float = 0.0
    gpu_layer_seconds: float = 0.0
    final_seconds: float = 0.0
    total_seconds: float = 0.0
    peak_raw_bytes: int = 0
    peak_live_layer_bytes: int = 0
    peak_staged_layers: int = 0
    prefetch_depth: int = 1
    resident_bytes: int = 0
    peak_mlx_memory_bytes: int = 0
    pread_calls: int = 0
    embedding_rows_read: int = 0
    embedding_bytes_read: int = 0
    output_head_blocks: int = 0
    output_head_rows_read: int = 0
    output_head_bytes_read: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RawSafetensorReader:
    """Read complete safetensors files as raw bytes without MLX."""

    def __init__(self, index: SafetensorIndex):
        self.index = index
        self.by_file: Dict[Path, List[TensorInfo]] = {}
        for info in index.tensors.values():
            self.by_file.setdefault(info.file, []).append(info)
        self.bytes_read = 0
        self.read_seconds = 0.0
        self.reads = 0
        self.pread_calls = 0

    def _read_tensor(
        self,
        fd: int,
        path: Path,
        offset: int,
        nbytes: int,
        name: str,
    ) -> bytes:
        data, calls = _pread_exact(fd, offset, nbytes, label=f"{path}:{name}")
        self.pread_calls += calls
        return data

    def read_file(self, path: str | Path) -> Dict[str, Tuple[str, Tuple[int, ...], bytes]]:
        path = Path(path)
        infos = self.by_file.get(path)
        if not infos:
            raise FileNotFoundError(f"No safetensors tensors indexed for {path}")
        infos = sorted(infos, key=lambda info: info.offset)
        start_offset = infos[0].offset
        end_offset = start_offset
        for info in infos:
            if info.offset != end_offset:
                raise ValueError(f"Tensors are not contiguous in {path}")
            end_offset += info.nbytes
        start = time.perf_counter()
        with open(path, "rb", buffering=0) as handle:
            raw = self._read_tensor(handle.fileno(), path, start_offset,
                                    end_offset - start_offset, path.name)
        view = memoryview(raw)
        tensors = {
            info.name: (info.dtype, tuple(info.shape),
                        view[info.offset - start_offset:info.offset - start_offset + info.nbytes])
            for info in infos
        }
        self.bytes_read += len(raw)
        self.reads += 1
        self.read_seconds += time.perf_counter() - start
        return tensors




class _PerLayerWeightHandle:
    def __init__(self, array: mx.array):
        self.array = array

    def __enter__(self) -> "_PerLayerWeightHandle":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        pass


class _PerLayerWeightStore:
    def __init__(self, state: Dict[str, mx.array], layer_idx: int):
        self.state = state
        self.marker = f"layers.{layer_idx}."

    def load(self, name: str) -> _PerLayerWeightHandle:
        local = name.split(self.marker, 1)[1] if self.marker in name else name
        return _PerLayerWeightHandle(self.state[local])


class _SharedLayerCompute(_Qwen35Compute):
    """Shared-prefix layer computation with weights supplied by the layer reader."""

    def __init__(self, args: TextModelArgs):
        self.args = args
        self.eps = args.rms_norm_eps
        self.rope = initialize_rope(
            int(args.head_dim * args.partial_rotary_factor),
            base=args.rope_theta,
            traditional=False,
            scaling_config=args.rope_scaling,
            max_position_embeddings=args.max_position_embeddings,
        )
        self.record_events = False
        self.eval_events = []
        self.stats = SimpleNamespace(gpu_eval_seconds=0.0)


class PerLayerStreamingQwen35:
    def __init__(
        self,
        model_dir: str | Path,
        *,
        expected_dims: Optional[Dict[str, int]] = None,
        class_only_head: bool = False,
        class_token_ids: Optional[Sequence[int]] = None,
    ):
        self.model_dir = Path(model_dir)
        self.config, self.args = read_model_config(self.model_dir)
        self.dims = {"num_hidden_layers": self.args.num_hidden_layers,
                     "hidden_size": self.args.hidden_size,
                     "vocab_size": self.args.vocab_size}
        if expected_dims is not None:
            mismatches = {key: (value, self.dims.get(key)) for key, value in expected_dims.items()
                          if self.dims.get(key) != value}
            if mismatches:
                raise RuntimeError(f"Model dimensions do not match: {mismatches}")
        self.index = load_index(self.model_dir)
        self.reader = RawSafetensorReader(self.index)
        self.weight_store = WeightStore(self.model_dir, index=self.index)
        self._hf_layout = any(
            "linear_attn.conv1d.weight" in name and tuple(info.shape)[-1] != 1
            for name, info in self.index.tensors.items()
        )
        self.layer_files = [
            self.model_dir / f"layer-{layer:03d}.safetensors"
            for layer in range(self.args.num_hidden_layers)
        ]
        missing = [path for path in self.layer_files if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing layer files: {missing[:5]}")
        self.layer_file_bytes = [
            sum(info.nbytes for info in self.reader.by_file.get(path, []))
            for path in self.layer_files
        ]

        self.embed_info = self._find_tensor_info(
            "embeddings.safetensors", "embed_tokens.weight"
        )
        if tuple(self.embed_info.shape) != (
            self.args.vocab_size,
            self.args.hidden_size,
        ):
            raise ValueError(
                f"Embedding shape {self.embed_info.shape} does not match config"
            )
        self.final_norm_weight = self._load_resident_tensor(
            "final-norm.safetensors", "norm.weight"
        )
        if tuple(self.final_norm_weight.shape) != (self.args.hidden_size,):
            raise ValueError("Final-norm shape does not match config")
        if self.args.tie_word_embeddings:
            self.output_info = self.embed_info
            self.output_source = "embeddings.safetensors (tied)"
        else:
            self.output_info = self._find_tensor_info(
                "output-head.safetensors", "lm_head.weight"
            )
            self.output_source = "output-head.safetensors"
        if tuple(self.output_info.shape) != (
            self.args.vocab_size,
            self.args.hidden_size,
        ):
            raise ValueError("Output-head shape does not match config")
        self.class_only_head = bool(class_only_head)
        self.class_token_ids = tuple(
            int(token_id) for token_id in (class_token_ids or ())
        )
        if self.class_only_head:
            if len(self.class_token_ids) != 5:
                raise ValueError(
                    "class_only_head requires exactly five class token ids"
                )
            if len(set(self.class_token_ids)) != 5:
                raise ValueError("class_only_head class token ids must be unique")
            if (
                min(self.class_token_ids) < 0
                or max(self.class_token_ids) >= self.args.vocab_size
            ):
                raise ValueError(
                    "class_only_head class token id outside vocabulary"
                )
        elif self.class_token_ids:
            raise ValueError("class_token_ids requires class_only_head=True")

        self.stats = PerLayerStreamingStats()
        self.stats.bytes_read = self.reader.bytes_read
        self.stats.read_seconds = self.reader.read_seconds
        self.stats.reads = self.reader.reads
        self.stats.pread_calls = self.reader.pread_calls
        self.stats.resident_bytes = int(self.final_norm_weight.nbytes)
        self.validation = {
            "num_hidden_layers": self.args.num_hidden_layers,
            "hidden_size": self.args.hidden_size,
            "vocab_size": self.args.vocab_size,
            "tie_word_embeddings": bool(self.args.tie_word_embeddings),
            "output_head_source": self.output_source,
            "embedding_file": self.embed_info.file.name,
            "embedding_shape": list(self.embed_info.shape),
            "output_head_file": self.output_info.file.name,
            "output_head_shape": list(self.output_info.shape),
            "class_only_head": self.class_only_head,
            "class_token_ids": list(self.class_token_ids),
            "layer_files": [path.name for path in self.layer_files],
            "indexed_tensors": self.index.tensor_count,
            "indexed_bytes": self.index.total_bytes,
            "resident_bytes": self.stats.resident_bytes,
            "layer_file_bytes": list(self.layer_file_bytes),
            "prefetch_depth": 1,
        }
        self._executor = ThreadPoolExecutor(max_workers=1)

    def __enter__(self) -> "PerLayerStreamingQwen35":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self.weight_store.close()

    def _find_tensor_info(self, filename: str, suffix: str) -> TensorInfo:
        path = self.model_dir / filename
        matches = [
            info
            for info in self.reader.by_file.get(path, [])
            if info.name.endswith(suffix)
        ]
        if not matches:
            raise KeyError(f"{filename} has no tensor ending with {suffix}")
        return matches[0]


    def _output_logits(self, final_hidden: mx.array) -> mx.array:
        info = self.output_info
        row_bytes = self.args.hidden_size * dtype_itemsize(info.dtype)
        logits, blocks, rows = _project_output(
            self.weight_store, info.name, final_hidden, self.args.vocab_size, 8192,
            self.class_token_ids if self.class_only_head else (), mx.eval,
        )
        self.stats.output_head_blocks += blocks
        self.stats.output_head_rows_read += rows
        self.stats.output_head_bytes_read += rows * row_bytes
        return logits

    def _load_resident_tensor(self, filename: str, suffix: str) -> mx.array:
        path = self.model_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        tensors = self.reader.read_file(path)
        matches = [
            (name, dtype, shape, raw)
            for name, (dtype, shape, raw) in tensors.items()
            if name.endswith(suffix)
        ]
        if not matches:
            raise KeyError(f"{filename} has no tensor ending with {suffix}")
        _name, dtype, shape, raw = matches[0]
        weight = _decode_tensor(raw, dtype, shape)
        if self._hf_layout and suffix == "norm.weight":
            weight = weight + 1.0
        mx.eval(weight)
        return weight

    @staticmethod
    def _local_layer_name(name: str, layer_idx: int) -> str:
        for marker in (
            f"layers.{layer_idx}.",
            f"layer_{layer_idx}.",
            f"layer-{layer_idx}.",
            f"layer_{layer_idx:03d}.",
            f"layer-{layer_idx:03d}.",
        ):
            if marker in name:
                return name.split(marker, 1)[1]
        return name

    def _decode_layer_state(
        self, raw_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]], layer_idx: int
    ) -> Tuple[Dict[str, mx.array], int]:
        state = {}
        nbytes = 0
        for name, (dtype, shape, raw) in raw_tensors.items():
            local = self._local_layer_name(name, layer_idx)
            array = _decode_tensor(raw, dtype, shape)
            if local.endswith("linear_attn.conv1d.weight"):
                if array.ndim == 2:
                    array = array[..., None]
                elif array.ndim == 3 and array.shape[-1] != 1:
                    array = array.moveaxis(2, 1)
            if self._hf_layout and local.endswith(
                ("input_layernorm.weight", "post_attention_layernorm.weight",
                 "self_attn.q_norm.weight", "self_attn.k_norm.weight")
            ):
                array = array + 1.0
            state[local] = array
            nbytes += int(array.nbytes)
        return state, nbytes



    def _consume_layer(self, future, layer_idx):
        wait_start = time.perf_counter()
        raw = future.result()
        self.stats.prefetch_wait_seconds += time.perf_counter() - wait_start
        start = time.perf_counter()
        raw_bytes = sum(len(item[2]) for item in raw.values())
        self.stats.peak_raw_bytes = max(self.stats.peak_raw_bytes, raw_bytes)
        state, layer_bytes = self._decode_layer_state(raw, layer_idx)
        self.stats.materialize_seconds += time.perf_counter() - start
        return state, layer_bytes

    def _prefetch_next_layer(self, layer_idx):
        next_idx = layer_idx + 1
        has_next = next_idx < self.args.num_hidden_layers
        self.stats.peak_staged_layers = max(self.stats.peak_staged_layers, 2 if has_next else 1)
        if not has_next:
            return None
        self.stats.peak_raw_bytes = max(self.stats.peak_raw_bytes, self.layer_file_bytes[next_idx])
        return self._executor.submit(self.reader.read_file, self.layer_files[next_idx])

    def _embed_shared(
        self, prefix_ids: np.ndarray, suffix_ids: np.ndarray
    ) -> Tuple[mx.array, mx.array]:
        prefix_len = int(prefix_ids.shape[0])
        batch, suffix_len = suffix_ids.shape
        flat = np.concatenate([prefix_ids.reshape(-1), suffix_ids.reshape(-1)])
        all_hidden, rows = _gather_embeddings(
            self.weight_store, self.embed_info.name, flat, self.args.hidden_size, mx.eval
        )
        self.stats.embedding_rows_read += rows
        self.stats.embedding_bytes_read += rows * self.args.hidden_size * dtype_itemsize(self.embed_info.dtype)
        return (
            all_hidden[:prefix_len].reshape(1, prefix_len, self.args.hidden_size),
            all_hidden[prefix_len:].reshape(batch, suffix_len, self.args.hidden_size),
        )

    def prefill_shared_prefix(
        self,
        prefix_ids: mx.array,
        suffix_ids: mx.array,
        suffix_lengths: Sequence[int],
    ) -> PrefillResult:
        if not isinstance(prefix_ids, mx.array):
            prefix_ids = mx.array(prefix_ids)
        if not isinstance(suffix_ids, mx.array):
            suffix_ids = mx.array(suffix_ids)
        if prefix_ids.ndim != 1 or prefix_ids.shape[0] < 1:
            raise ValueError("prefix_ids must be a non-empty 1-D array")
        if suffix_ids.ndim != 2 or suffix_ids.shape[1] < 1:
            raise ValueError("suffix_ids must have shape [batch, suffix_length]")
        batch, suffix_len = suffix_ids.shape
        suffix_lengths = [int(length) for length in suffix_lengths]
        if len(suffix_lengths) != batch or any(
            length < 0 or length > suffix_len for length in suffix_lengths
        ):
            raise ValueError(f"Invalid suffix lengths {suffix_lengths}")

        start_total = time.perf_counter()
        prefix_np = np.asarray(prefix_ids, dtype=np.int64)
        suffix_np = np.asarray(suffix_ids, dtype=np.int64)
        prefix_hidden, suffix_hidden = self._embed_shared(prefix_np, suffix_np)
        host = _SharedLayerCompute(self.args)
        residuals = []
        read_fn = self.reader.read_file
        future = self._executor.submit(read_fn, self.layer_files[0])
        for layer_idx in range(self.args.num_hidden_layers):
            state, layer_bytes = self._consume_layer(future, layer_idx)
            future = None
            self.stats.peak_live_layer_bytes = max(self.stats.peak_live_layer_bytes, layer_bytes)
            future = self._prefetch_next_layer(layer_idx)
            host.store = _PerLayerWeightStore(state, layer_idx)
            host.stats.gpu_eval_seconds = 0.0
            prefix_hidden, suffix_hidden = host._layer_shared(
                prefix_hidden,
                suffix_hidden,
                layer_idx,
                len(prefix_np),
                suffix_lengths,
            )
            self.stats.gpu_layer_seconds += host.stats.gpu_eval_seconds
            last = host._last_valid_shared(
                prefix_hidden, suffix_hidden, suffix_lengths
            )
            mx.eval(last)
            residuals.append(last)
            self.stats.layers_streamed += 1
            del host.store, state
            mx.clear_cache()

        final_start = time.perf_counter()
        last_hidden = host._last_valid_shared(
            prefix_hidden, suffix_hidden, suffix_lengths
        )
        final_hidden = mx.fast.rms_norm(
            last_hidden, self.final_norm_weight, self.args.rms_norm_eps
        )
        logits = self._output_logits(final_hidden)
        layer_residuals = mx.stack(residuals, axis=0)
        mx.eval(layer_residuals, final_hidden, logits)
        self.stats.final_seconds += time.perf_counter() - final_start
        self.stats.read_seconds = self.reader.read_seconds + self.weight_store.stats.read_seconds
        self.stats.bytes_read = self.reader.bytes_read + self.weight_store.stats.bytes_read
        self.stats.reads = self.reader.reads + self.weight_store.stats.pread_calls
        self.stats.pread_calls = self.reader.pread_calls + self.weight_store.stats.pread_calls
        self.stats.peak_mlx_memory_bytes = max(
            self.stats.peak_mlx_memory_bytes, int(mx.get_peak_memory())
        )
        self.stats.total_seconds += time.perf_counter() - start_total
        if batch == 1:
            layer_residuals = layer_residuals[:, 0, :]
            final_hidden = final_hidden[0]
            logits = logits[0]
        return PrefillResult(
            layer_residuals=layer_residuals,
            final_hidden=final_hidden,
            logits=logits,
            token_count=int(len(prefix_np) * batch + sum(suffix_lengths)),
        )





