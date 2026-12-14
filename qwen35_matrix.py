"""Per-matrix asynchronous GPU streaming."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm.models.qwen3_5 import TextModelArgs
from mlx_lm.models.rope_utils import initialize_rope

from helper.model_index import SafetensorIndex, dtype_itemsize
from qwen35_common import PrefillResult, WeightStore, _Qwen35Compute, read_model_config, validate_checkpoint

import queue
import threading
from dataclasses import asdict, dataclass, field

QUEUE_CAPACITY = 1

class PerMatrixQwen35(_Qwen35Compute):
    """Qwen3.5 text prefill with tensor-level weight residency."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        vocab_block_rows: int = 8192,
        expected_dims: Optional[Dict[str, int]] = None,
        store: Any = None,
        record_events: bool = False,
        class_only_head: bool = False,
        class_token_ids: Optional[Sequence[int]] = None,
    ):
        self.model_dir = Path(model_dir)
        self.config, self.args = read_model_config(self.model_dir)
        self.dims = {
            "num_hidden_layers": self.args.num_hidden_layers,
            "hidden_size": self.args.hidden_size,
            "vocab_size": self.args.vocab_size,
        }
        if expected_dims is not None:
            mismatches = {
                key: (expected, self.dims.get(key))
                for key, expected in expected_dims.items()
                if self.dims.get(key) != expected
            }
            if mismatches:
                raise RuntimeError(
                    f"Model dimensions do not match the expected checkpoint: {mismatches}"
                )
        if self.args.attention_bias:
            raise NotImplementedError("Attention biases are not implemented.")
        if self.args.num_experts > 0:
            raise NotImplementedError("Mixture-of-experts checkpoints are not implemented.")
        self.output_weight_name = (
            self.EMBED
            if self.args.tie_word_embeddings
            else "language_model.lm_head.weight"
        )
        self.class_only_head = bool(class_only_head)
        self.class_token_ids = tuple(
            int(token_id) for token_id in (class_token_ids or ())
        )
        if self.class_only_head:
            if len(self.class_token_ids) != 5:
                raise ValueError("class_only_head requires exactly five class token ids")
            if len(set(self.class_token_ids)) != 5:
                raise ValueError("class_only_head class token ids must be unique")
            if min(self.class_token_ids) < 0 or max(self.class_token_ids) >= self.args.vocab_size:
                raise ValueError("class_only_head class token id outside vocabulary")
        elif self.class_token_ids:
            raise ValueError("class_token_ids requires class_only_head=True")
        self.vocab_block_rows = int(vocab_block_rows)
        self.eps = self.args.rms_norm_eps
        self.rope = initialize_rope(
            int(self.args.head_dim * self.args.partial_rotary_factor),
            base=self.args.rope_theta,
            traditional=False,
            scaling_config=self.args.rope_scaling,
            max_position_embeddings=self.args.max_position_embeddings,
        )
        self.store = store if store is not None else WeightStore(self.model_dir)
        self.validation = validate_checkpoint(self.store.index, self.args)
        self.validation["class_only_head"] = self.class_only_head
        self.validation["class_token_ids"] = list(self.class_token_ids)
        self.stats = self.store.stats
        self.record_events = record_events
        self.eval_events: list[tuple[float, float]] = []

    def __enter__(self) -> "PerMatrixQwen35":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        self.store.close()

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
        if len(suffix_lengths) != batch:
            raise ValueError(
                f"suffix_lengths must have {batch} entries, "
                f"got {len(suffix_lengths)}"
            )
        if any(length < 0 or length > suffix_len for length in suffix_lengths):
            raise ValueError(
                f"suffix_lengths must be in [0, {suffix_len}], got {suffix_lengths}"
            )

        prefix_np = np.asarray(prefix_ids, dtype=np.int64)
        suffix_np = np.asarray(suffix_ids, dtype=np.int64)
        prefix_hidden, suffix_hidden = self._embed_shared(prefix_np, suffix_np)
        residuals = []
        for layer_idx in range(self.args.num_hidden_layers):
            prefix_hidden, suffix_hidden = self._layer_shared(
                prefix_hidden,
                suffix_hidden,
                layer_idx,
                len(prefix_np),
                suffix_lengths,
            )
            last = self._last_valid_shared(
                prefix_hidden, suffix_hidden, suffix_lengths
            )
            self._eval(prefix_hidden, suffix_hidden, last)
            residuals.append(last)
            mx.clear_cache()

        last_hidden = self._last_valid_shared(
            prefix_hidden, suffix_hidden, suffix_lengths
        )
        final_hidden = self._rms_norm(last_hidden, self.FINAL_NORM)
        logits = self._output_projection(final_hidden)
        layer_residuals = mx.stack(residuals, axis=0)
        self._eval(layer_residuals, final_hidden, logits)
        self.stats.peak_mlx_memory_bytes = max(
            self.stats.peak_mlx_memory_bytes, int(mx.get_peak_memory())
        )
        if self.stats.live_weight_bytes != 0:
            raise RuntimeError(
                f"Leaked {self.stats.live_weight_bytes} live weight bytes"
            )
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



@dataclass(frozen=True)
class WeightRequest:
    kind: str  # "full", "rows", "range"
    name: str
    row_ids: Tuple[int, ...] = ()
    start: int = 0
    stop: int = 0
    nbytes: int = 0
    purpose: str = "embedding"


def _full(index: SafetensorIndex, name: str) -> WeightRequest:
    info = index.tensors[name]
    return WeightRequest("full", name, nbytes=info.nbytes)


def _rows(
    index: SafetensorIndex,
    name: str,
    row_ids: Sequence[int],
    *,
    purpose: str = "embedding",
) -> WeightRequest:
    info = index.tensors[name]
    row_ids = tuple(int(row) for row in row_ids)
    return WeightRequest(
        "rows",
        name,
        row_ids=row_ids,
        nbytes=len(row_ids) * info.shape[1] * dtype_itemsize(info.dtype),
        purpose=purpose,
    )


def _range(index: SafetensorIndex, name: str, start: int, stop: int) -> WeightRequest:
    info = index.tensors[name]
    return WeightRequest(
        "range",
        name,
        start=start,
        stop=stop,
        nbytes=(stop - start) * info.shape[1] * dtype_itemsize(info.dtype),
    )


def build_schedule(
    index: SafetensorIndex,
    args: TextModelArgs,
    token_ids: Sequence[int],
    vocab_block_rows: int,
    *,
    class_only_head: bool = False,
    class_token_ids: Optional[Sequence[int]] = None,
) -> List[WeightRequest]:
    """Return the deterministic weight access order for one prefill."""
    prefix = "language_model.model"
    embed = f"{prefix}.embed_tokens.weight"
    output_weight = (
        embed if args.tie_word_embeddings else "language_model.lm_head.weight"
    )
    schedule: List[WeightRequest] = []

    unique = np.unique(np.asarray(token_ids, dtype=np.int64))
    schedule.append(_rows(index, embed, unique))

    def layer_name(layer_idx: int, suffix: str) -> str:
        return f"{prefix}.layers.{layer_idx}.{suffix}"

    for layer_idx in range(args.num_hidden_layers):
        schedule.append(_full(index, layer_name(layer_idx, "input_layernorm.weight")))
        is_linear = (layer_idx + 1) % args.full_attention_interval != 0
        if is_linear:
            for suffix in (
                "linear_attn.in_proj_qkv.weight",
                "linear_attn.in_proj_z.weight",
                "linear_attn.in_proj_b.weight",
                "linear_attn.in_proj_a.weight",
                "linear_attn.conv1d.weight",
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.norm.weight",
                "linear_attn.out_proj.weight",
            ):
                schedule.append(_full(index, layer_name(layer_idx, suffix)))
        else:
            for suffix in (
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "self_attn.o_proj.weight",
            ):
                schedule.append(_full(index, layer_name(layer_idx, suffix)))
        schedule.append(
            _full(index, layer_name(layer_idx, "post_attention_layernorm.weight"))
        )
        schedule.append(_full(index, layer_name(layer_idx, "mlp.gate_proj.weight")))
        schedule.append(_full(index, layer_name(layer_idx, "mlp.up_proj.weight")))
        schedule.append(_full(index, layer_name(layer_idx, "mlp.down_proj.weight")))

    schedule.append(_full(index, f"{prefix}.norm.weight"))
    if class_only_head:
        if class_token_ids is None or len(class_token_ids) != 5:
            raise ValueError(
                "class_only_head schedule requires exactly five class token ids"
            )
        schedule.append(
            _rows(
                index,
                output_weight,
                class_token_ids,
                purpose="class_head",
            )
        )
    else:
        for start in range(0, args.vocab_size, vocab_block_rows):
            stop = min(start + vocab_block_rows, args.vocab_size)
            schedule.append(_range(index, output_weight, start, stop))
    return schedule


def merge_intervals(
    intervals: Iterable[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    ordered = sorted((start, end) for start, end in intervals if end > start)
    if not ordered:
        return []
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def intersection_length(
    left: Iterable[Tuple[float, float]],
    right: Iterable[Tuple[float, float]],
) -> float:
    a, b = merge_intervals(left), merge_intervals(right)
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if end > start:
            total += end - start
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _interval_total(intervals: Iterable[Tuple[float, float]]) -> float:
    return sum(end - start for start, end in merge_intervals(intervals))


@dataclass
class PerMatrixStats:
    read_intervals: List[Tuple[float, float]] = field(default_factory=list)
    decode_intervals: List[Tuple[float, float]] = field(default_factory=list)
    prep_intervals: List[Tuple[float, float]] = field(default_factory=list)
    producer_eval_intervals: List[Tuple[float, float]] = field(default_factory=list)
    main_eval_intervals: List[Tuple[float, float]] = field(default_factory=list)
    consumer_wait_seconds: float = 0.0
    producer_wait_seconds: float = 0.0
    peak_queued_weight_bytes: int = 0
    peak_staging_bytes: int = 0
    requests_completed: int = 0
    queue_capacity: int = QUEUE_CAPACITY
    prefetch_depth: int = QUEUE_CAPACITY
    read_union_seconds: float = 0.0
    decode_union_seconds: float = 0.0
    prep_union_seconds: float = 0.0
    producer_eval_union_seconds: float = 0.0
    main_eval_union_seconds: float = 0.0
    io_gpu_overlap_seconds: float = 0.0
    prep_gpu_overlap_seconds: float = 0.0
    producer_eval_gpu_overlap_seconds: float = 0.0
    io_gpu_overlap_fraction_of_io: float = 0.0
    io_gpu_overlap_fraction_of_gpu: float = 0.0
    prep_gpu_overlap_fraction_of_prep: float = 0.0
    prep_gpu_overlap_fraction_of_gpu: float = 0.0

    def finalize(self) -> None:
        self.read_union_seconds = _interval_total(self.read_intervals)
        self.decode_union_seconds = _interval_total(self.decode_intervals)
        self.prep_union_seconds = _interval_total(self.prep_intervals)
        self.producer_eval_union_seconds = _interval_total(
            self.producer_eval_intervals
        )
        self.main_eval_union_seconds = _interval_total(self.main_eval_intervals)
        self.io_gpu_overlap_seconds = intersection_length(
            self.read_intervals, self.main_eval_intervals
        )
        self.prep_gpu_overlap_seconds = intersection_length(
            self.prep_intervals, self.main_eval_intervals
        )
        self.producer_eval_gpu_overlap_seconds = intersection_length(
            self.producer_eval_intervals, self.main_eval_intervals
        )
        self.io_gpu_overlap_fraction_of_io = self.io_gpu_overlap_seconds / max(
            self.read_union_seconds, 1e-12
        )
        self.io_gpu_overlap_fraction_of_gpu = self.io_gpu_overlap_seconds / max(
            self.main_eval_union_seconds, 1e-12
        )
        self.prep_gpu_overlap_fraction_of_prep = self.prep_gpu_overlap_seconds / max(
            self.prep_union_seconds, 1e-12
        )
        self.prep_gpu_overlap_fraction_of_gpu = self.prep_gpu_overlap_seconds / max(
            self.main_eval_union_seconds, 1e-12
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PerMatrixWeightStore:
    """One-worker prefetch store with a one-item prepared-weight queue."""

    def __init__(
        self,
        sync_store: WeightStore,
        schedule: Sequence[WeightRequest],
    ):
        if not schedule:
            raise ValueError("PerMatrixWeightStore requires a non-empty schedule")
        self.sync = sync_store
        self.sync.clear_cache_on_release = False
        self.index = sync_store.index
        self.stats = sync_store.stats
        self.schedule = list(schedule)
        self.per_matrix_stats = PerMatrixStats()
        self._requests: "queue.Queue[Optional[WeightRequest]]" = queue.Queue(
            maxsize=QUEUE_CAPACITY
        )
        self._results: "queue.Queue[Tuple[Optional[Any], Optional[BaseException]]]" = (
            queue.Queue(maxsize=QUEUE_CAPACITY)
        )
        self._cursor = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._queued_bytes = 0
        self._staging_bytes = 0
        self._started = False
        self._thread: Optional[threading.Thread] = None

    def _load(self, request: WeightRequest) -> Any:
        if request.kind == "full":
            return self.sync.load(request.name)
        if request.kind == "rows":
            if request.purpose == "class_head":
                return self.sync.load_class_rows(request.name, request.row_ids)
            return self.sync.load_rows(request.name, request.row_ids)
        if request.kind == "range":
            return self.sync.load_row_range(request.name, request.start, request.stop)
        raise ValueError(f"Unknown weight request kind: {request.kind}")

    def _worker(self) -> None:
        while not self._stop.is_set():
            wait_start = time.perf_counter()
            try:
                request = self._requests.get(timeout=0.1)
            except queue.Empty:
                self.per_matrix_stats.producer_wait_seconds += (
                    time.perf_counter() - wait_start
                )
                continue
            self.per_matrix_stats.producer_wait_seconds += (
                time.perf_counter() - wait_start
            )
            if request is None:
                break

            handle = None
            try:
                with self._lock:
                    self._staging_bytes = request.nbytes
                    self.per_matrix_stats.peak_staging_bytes = max(
                        self.per_matrix_stats.peak_staging_bytes, self._staging_bytes
                    )
                load_start = time.perf_counter()
                read_before = self.sync.stats.read_seconds
                decode_before = self.sync.stats.decode_seconds
                handle = self._load(request)
                load_end = time.perf_counter()
                read_end = min(
                    load_start + (self.sync.stats.read_seconds - read_before),
                    load_end,
                )
                decode_end = min(
                    read_end + (self.sync.stats.decode_seconds - decode_before),
                    load_end,
                )
                eval_start = time.perf_counter()
                if hasattr(handle, "array"):
                    mx.eval(handle.array)
                eval_end = time.perf_counter()
                with self._lock:
                    self._staging_bytes = 0
                    self.per_matrix_stats.read_intervals.append((load_start, read_end))
                    self.per_matrix_stats.decode_intervals.append((read_end, decode_end))
                    self.per_matrix_stats.prep_intervals.append((load_start, eval_end))
                    self.per_matrix_stats.producer_eval_intervals.append(
                        (eval_start, eval_end)
                    )
                    self._queued_bytes += handle.nbytes
                    self.per_matrix_stats.peak_queued_weight_bytes = max(
                        self.per_matrix_stats.peak_queued_weight_bytes,
                        self._queued_bytes,
                    )

                put_start = time.perf_counter()
                delivered = False
                while not self._stop.is_set():
                    try:
                        self._results.put((handle, None), timeout=0.1)
                        handle = None
                        delivered = True
                        break
                    except queue.Full:
                        self.per_matrix_stats.producer_wait_seconds += (
                            time.perf_counter() - put_start
                        )
                        put_start = time.perf_counter()
                if not delivered:
                    if handle is not None:
                        handle.__exit__(None, None, None)
                        with self._lock:
                            self._queued_bytes -= handle.nbytes
                    break
                self.per_matrix_stats.requests_completed += 1
            except BaseException as exc:
                with self._lock:
                    self._staging_bytes = 0
                if handle is not None:
                    handle.__exit__(None, None, None)
                    with self._lock:
                        self._queued_bytes -= handle.nbytes
                while not self._stop.is_set():
                    try:
                        self._results.put((None, exc), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                break

    def _consume(
        self,
        kind: str,
        name: str,
        *,
        row_ids: Optional[Tuple[int, ...]] = None,
        start: Optional[int] = None,
        stop: Optional[int] = None,
        purpose: str = "embedding",
    ) -> Any:
        if self._cursor >= len(self.schedule):
            raise RuntimeError("Weight request schedule exhausted")
        if not self._started:
            self._started = True
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
            self._requests.put(self.schedule[0])
        request = self.schedule[self._cursor]
        if request.kind != kind or request.name != name:
            raise RuntimeError(
                "Weight access order mismatch: "
                f"expected {request.kind}:{request.name}, got {kind}:{name}"
            )
        if kind == "rows" and (
            request.row_ids != row_ids or request.purpose != purpose
        ):
            raise RuntimeError("Row request does not match prefetch schedule")
        if kind == "range" and (request.start, request.stop) != (start, stop):
            raise RuntimeError("Vocabulary block does not match prefetch schedule")

        wait_start = time.perf_counter()
        handle, error = self._results.get()
        self.per_matrix_stats.consumer_wait_seconds += time.perf_counter() - wait_start
        if error is not None:
            raise RuntimeError("Per-matrix weight preparation failed") from error
        if handle is None:
            raise RuntimeError("Per-matrix worker returned no weight")

        with self._lock:
            self._queued_bytes -= handle.nbytes
        self._cursor += 1
        if self._cursor < len(self.schedule):
            self._requests.put(self.schedule[self._cursor])
        else:
            self._requests.put(None)
        return handle

    def load(self, name: str) -> Any:
        return self._consume("full", name)

    def load_rows(self, name: str, row_ids: Sequence[int]) -> Any:
        return self._consume(
            "rows", name, row_ids=tuple(int(row) for row in row_ids)
        )

    def load_class_rows(self, name: str, row_ids: Sequence[int]) -> Any:
        return self._consume(
            "rows",
            name,
            row_ids=tuple(int(row) for row in row_ids),
            purpose="class_head",
        )

    def load_row_range(self, name: str, start: int, stop: int) -> Any:
        return self._consume("range", name, start=start, stop=stop)

    def finalize(self, main_eval_intervals: Sequence[Tuple[float, float]]) -> Dict[str, Any]:
        self.per_matrix_stats.main_eval_intervals = list(main_eval_intervals)
        self.per_matrix_stats.finalize()
        return self.per_matrix_stats.to_dict()

    def summary(self) -> Dict[str, Any]:
        return self.sync.summary()

    def close(self) -> None:
        self._stop.set()
        try:
            self._requests.put(None, timeout=0.2)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        while True:
            try:
                handle, _error = self._results.get_nowait()
            except queue.Empty:
                break
            if handle is not None:
                handle.__exit__(None, None, None)
        self.sync.close()


def make_per_matrix_runner(
    model_dir: str | Path,
    token_ids: Sequence[int],
    *,
    vocab_block_rows: int = 8192,
    expected_dims: Optional[Dict[str, int]] = None,
    class_only_head: bool = False,
    class_token_ids: Optional[Sequence[int]] = None,
) -> Tuple[PerMatrixQwen35, PerMatrixWeightStore]:
    "Build a runner backed by a one-item asynchronous prefetch store."""
    _config, args = read_model_config(model_dir)
    sync_store = WeightStore(model_dir)
    schedule = build_schedule(
        sync_store.index,
        args,
        token_ids,
        vocab_block_rows,
        class_only_head=class_only_head,
        class_token_ids=class_token_ids,
    )
    per_matrix_store = PerMatrixWeightStore(sync_store, schedule)
    runner = PerMatrixQwen35(
        model_dir,
        vocab_block_rows=vocab_block_rows,
        expected_dims=expected_dims,
        store=per_matrix_store,
        record_events=True,
        class_only_head=class_only_head,
        class_token_ids=class_token_ids,
    )
    return runner, per_matrix_store
