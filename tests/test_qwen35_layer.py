import pytest
pytest.importorskip("mlx.core")

import mlx.core as mx
import os
from pathlib import Path
import numpy as np
from classify import to_numpy_float32  # noqa: E402
import qwen35_common  # noqa: E402
import qwen35_layer  # noqa: E402
from qwen35_layer import PerLayerStreamingQwen35, RawSafetensorReader
from qwen35_matrix import PerMatrixQwen35  # noqa: E402
from helper.model_index import load_index  # noqa: E402
from tests.conftest import write_safetensors  # noqa: E402
from tests.conftest import write_tiny_by_layer_checkpoint  # noqa: E402
from tests.conftest import _make_bf16_tiny_model  # noqa: E402


def _compare(a, b):
    assert np.max(np.abs(to_numpy_float32(a.logits) - to_numpy_float32(b.logits))) < 1e-5
    assert np.max(
        np.abs(
            to_numpy_float32(a.layer_residuals)
            - to_numpy_float32(b.layer_residuals)
        )
    ) < 1e-5
    assert np.max(
        np.abs(
            to_numpy_float32(a.final_hidden) - to_numpy_float32(b.final_hidden)
        )
    ) < 1e-5


PREFIX = [1, 2, 3, 4]


SUFFIXES = [[5, 6, 7], [8, 9], [10, 11, 12, 13]]


MAX_SUFFIX = max(len(suffix) for suffix in SUFFIXES)


def _padded_suffix():
    return [suffix + [0] * (MAX_SUFFIX - len(suffix)) for suffix in SUFFIXES]


def test_layer_shared_prefix_matches_matrix_backend(tmp_path: Path):
    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    write_tiny_by_layer_checkpoint(tmp_path, model)
    with PerMatrixQwen35(tmp_path, vocab_block_rows=32) as matrix:
        reference = matrix.prefill_shared_prefix(
            mx.array(PREFIX, dtype=mx.int32),
            mx.array(_padded_suffix(), dtype=mx.int32),
            [len(suffix) for suffix in SUFFIXES],
        )
    with PerLayerStreamingQwen35(tmp_path) as streamed:
        result = streamed.prefill_shared_prefix(
            mx.array(PREFIX, dtype=mx.int32),
            mx.array(_padded_suffix(), dtype=mx.int32),
            [len(suffix) for suffix in SUFFIXES],
        )
        stats = streamed.stats.to_dict()

    _compare(result, reference)
    assert stats["peak_staged_layers"] <= 2
    assert stats["prefetch_depth"] == 1
    assert stats["embedding_rows_read"] > 0
    assert stats["output_head_blocks"] > 0


def test_raw_reader_reads_small_tensor_in_one_pread(tmp_path: Path, monkeypatch):
    raw = b"\0" * (9 * 1024 * 1024)
    path = tmp_path / "model.safetensors"
    write_safetensors(path, {"x": ("BF16", (len(raw) // 2,), raw)})
    reader = RawSafetensorReader(load_index(tmp_path))
    calls = []
    real_pread = os.pread

    def spy(fd, size, offset):
        calls.append(size)
        return real_pread(fd, size, offset)

    monkeypatch.setattr("qwen35_common.os.pread", spy)
    tensors = reader.read_file(path)
    assert calls == [len(raw)]
    assert reader.pread_calls == 1
    assert reader.reads == 1
    assert len(tensors["x"][2]) == len(raw)


def test_raw_reader_chunks_oversized_tensor(tmp_path: Path, monkeypatch):
    raw = b"\0" * (3 * 1024 * 1024)
    path = tmp_path / "model.safetensors"
    write_safetensors(path, {"x": ("BF16", (len(raw) // 2,), raw)})
    reader = RawSafetensorReader(load_index(tmp_path))
    calls = []
    real_pread = os.pread
    monkeypatch.setattr(qwen35_common, "PREAD_MAX_ONECALL", 1024 * 1024)

    def spy(fd, size, offset):
        calls.append(size)
        return real_pread(fd, size, offset)

    monkeypatch.setattr("qwen35_common.os.pread", spy)
    tensors = reader.read_file(path)
    assert max(calls) <= 1024 * 1024
    assert len(calls) >= 3
    assert reader.pread_calls == len(calls)
    assert len(tensors["x"][2]) == len(raw)


def test_raw_reader_handles_short_reads(tmp_path: Path, monkeypatch):
    raw = b"\0" * (9 * 1024 * 1024)
    path = tmp_path / "model.safetensors"
    write_safetensors(path, {"x": ("BF16", (len(raw) // 2,), raw)})
    reader = RawSafetensorReader(load_index(tmp_path))
    real_pread = os.pread
    calls = []

    def short_pread(fd, size, offset):
        calls.append(size)
        return real_pread(fd, min(size, 2 * 1024 * 1024), offset)

    monkeypatch.setattr("qwen35_common.os.pread", short_pread)
    tensors = reader.read_file(path)
    assert len(calls) > 1
    assert reader.pread_calls == len(calls)
    assert len(tensors["x"][2]) == len(raw)


class _TrackedBuffer(bytearray):
    """Byte array that reports whether the raw layer payload is still alive."""

    live = 0

    def __init__(self, data):
        super().__init__(data)
        type(self).live += 1

    def __del__(self):
        type(self).live -= 1


def _track_raw_layer(runner):
    original_read = runner.reader.read_file

    def tracked_read(path):
        raw = original_read(path)
        return {
            name: (dtype, shape, _TrackedBuffer(data))
            for name, (dtype, shape, data) in raw.items()
        }

    runner.reader.read_file = tracked_read


def test_shared_raw_layer_payload_released_before_next_layer_compute(
    tmp_path: Path, monkeypatch
):
    import gc

    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    write_tiny_by_layer_checkpoint(tmp_path, model)
    _TrackedBuffer.live = 0
    gc.collect()
    original_store_init = qwen35_layer._PerLayerWeightStore.__init__
    live_at_host_store = []

    def store_init(self, state, layer_idx):
        live_at_host_store.append(_TrackedBuffer.live)
        return original_store_init(self, state, layer_idx)

    monkeypatch.setattr(qwen35_layer._PerLayerWeightStore, "__init__", store_init)
    with PerLayerStreamingQwen35(tmp_path) as runner:
        _track_raw_layer(runner)
        runner.prefill_shared_prefix(
            mx.array(PREFIX, dtype=mx.int32),
            mx.array(_padded_suffix(), dtype=mx.int32),
            [len(suffix) for suffix in SUFFIXES],
        )

    assert live_at_host_store == [0, 0, 0, 0]
    assert _TrackedBuffer.live == 0
