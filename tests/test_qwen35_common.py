import pytest
pytest.importorskip("mlx.core")

import mlx.core as mx
import math
import os
from pathlib import Path
import numpy as np
import qwen35_common  # noqa: E402
from classify import to_numpy_float32  # noqa: E402
from qwen35_common import WeightStore
from tests.conftest import write_tiny_checkpoint  # noqa: E402
from tests.conftest import _make_bf16_tiny_model  # noqa: E402
from qwen35_matrix import PerMatrixQwen35  # noqa: E402
import json
import subprocess
import sys
from qwen35_layer import PerLayerStreamingQwen35
from qwen35_matrix import make_per_matrix_runner
from tests.conftest import write_tiny_by_layer_checkpoint  # noqa: E402


def test_weight_store_counts_each_short_pread(tmp_path: Path, monkeypatch):
    model = _make_bf16_tiny_model()
    write_tiny_checkpoint(tmp_path, model)
    name = "language_model.model.embed_tokens.weight"

    with WeightStore(tmp_path) as reference_store:
        with reference_store.load(name) as handle:
            expected = to_numpy_float32(handle.array).copy()
        nbytes = int(reference_store.index.tensors[name].nbytes)

    store = WeightStore(tmp_path)
    real_pread = os.pread
    calls = []

    def short_pread(fd, size, offset):
        request = min(size, 4096)
        calls.append(request)
        return real_pread(fd, request, offset)

    monkeypatch.setattr(qwen35_common.os, "pread", short_pread)
    try:
        with store.load(name) as handle:
            actual = to_numpy_float32(handle.array)
    finally:
        store.close()
        monkeypatch.undo()

    expected_calls = math.ceil(nbytes / 4096)
    assert len(calls) == expected_calls
    assert store.stats.pread_calls == expected_calls
    assert store.stats.bytes_read == nbytes
    assert actual.shape == expected.shape
    assert np.max(np.abs(actual - expected)) == 0.0


def test_read_model_config_inherits_top_level_tie_setting(tmp_path: Path):
    import json
    from dataclasses import asdict

    from qwen35_common import read_model_config

    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    text_config = asdict(model.args)
    text_config.pop("tie_word_embeddings", None)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "tie_word_embeddings": False,
                "text_config": text_config,
            }
        ),
        encoding="utf-8",
    )
    _config, args = read_model_config(tmp_path)
    assert args.tie_word_embeddings is False


ROOT = Path(__file__).resolve().parents[1]


FIXTURE = ROOT / "tests" / "fixtures" / "qwen35_tiny"


@pytest.mark.parametrize("backend", ["per_matrix", "per_layer"])
def test_logits_match_mlx_lm_reference(tmp_path, backend):
    reference = json.loads((FIXTURE / "reference.json").read_text())
    tokens = reference["tokens"]
    if backend == "per_layer":
        model_dir = tmp_path / "by-layer"
        subprocess.run(
            [sys.executable, str(ROOT / "helper/repack_by_layer.py"), str(FIXTURE), str(model_dir)],
            check=True, capture_output=True,
        )
        runner = PerLayerStreamingQwen35(model_dir)
    else:
        runner, _ = make_per_matrix_runner(FIXTURE, tokens)
    with runner:
        result = runner.prefill_shared_prefix(
            mx.array(tokens[:3]), mx.array([tokens[3:]]), [3]
        )
    logits = np.asarray(result.logits.astype(mx.float32))
    np.testing.assert_allclose(logits, reference["logits"], atol=0.025, rtol=0.01)


CLASS_IDS = [16, 17, 18, 19, 20]


SEQUENCES = [[1, 2, 3, 4, 5, 6], [1, 8, 9], [1, 11, 12, 13]]


LENGTHS = [len(sequence) for sequence in SEQUENCES]


MAX_LENGTH = max(LENGTHS)


PADDED = [sequence + [0] * (MAX_LENGTH - len(sequence)) for sequence in SEQUENCES]


def _softmax(values):
    values = np.asarray(values, dtype=np.float64)
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def _compare_class_scores(full_logits, class_logits):
    full = to_numpy_float32(full_logits)
    selected = full[:, CLASS_IDS]
    actual = to_numpy_float32(class_logits)
    assert actual.shape == selected.shape
    assert np.max(np.abs(actual - selected)) < 1e-5
    assert np.max(np.abs(_softmax(actual) - _softmax(selected))) < 1e-6


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_sync_class_only_head_matches_full_head(
    tmp_path: Path, tie_word_embeddings: bool
):
    model = _make_bf16_tiny_model(tie_word_embeddings=tie_word_embeddings)
    write_tiny_checkpoint(tmp_path, model)
    input_ids = mx.array(PADDED, dtype=mx.int32)

    with PerMatrixQwen35(tmp_path, vocab_block_rows=32) as full_runner:
        full = full_runner.prefill_shared_prefix(input_ids[0, :1], input_ids[:, 1:], [n - 1 for n in LENGTHS])
    with PerMatrixQwen35(
        tmp_path,
        vocab_block_rows=32,
        class_only_head=True,
        class_token_ids=CLASS_IDS,
    ) as class_runner:
        result = class_runner.prefill_shared_prefix(input_ids[0, :1], input_ids[:, 1:], [n - 1 for n in LENGTHS])
        stats = class_runner.stats.to_dict()
        validation = class_runner.validation

    _compare_class_scores(full.logits, result.logits)
    assert validation["class_only_head"] is True
    assert validation["class_token_ids"] == CLASS_IDS
    assert stats["class_head_row_reads"] == 5
    assert stats["class_head_row_bytes"] == 5 * 64 * 2
    assert stats["vocab_block_reads"] == 0
    assert stats["vocab_block_bytes"] == 0


def test_layer_class_only_head_matches_full_head(tmp_path: Path):
    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    write_tiny_by_layer_checkpoint(tmp_path, model)
    input_ids = mx.array(PADDED, dtype=mx.int32)

    with PerMatrixQwen35(tmp_path, vocab_block_rows=32) as full_runner:
        full = full_runner.prefill_shared_prefix(input_ids[0, :1], input_ids[:, 1:], [n - 1 for n in LENGTHS])
    with PerLayerStreamingQwen35(
        tmp_path,
        class_only_head=True,
        class_token_ids=CLASS_IDS,
    ) as class_runner:
        result = class_runner.prefill_shared_prefix(input_ids[0, :1], input_ids[:, 1:], [n - 1 for n in LENGTHS])
        stats = class_runner.stats.to_dict()
        weight_stats = class_runner.weight_store.stats.to_dict()
        validation = class_runner.validation

    _compare_class_scores(full.logits, result.logits)
    assert validation["class_only_head"] is True
    assert stats["output_head_rows_read"] == 5
    assert stats["output_head_bytes_read"] == 5 * 64 * 2
    assert weight_stats["class_head_row_reads"] == 5
    assert weight_stats["class_head_row_bytes"] == 5 * 64 * 2


def test_async_class_only_head_matches_full_head_and_schedule(tmp_path: Path):
    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    write_tiny_checkpoint(tmp_path, model)
    input_ids = mx.array(PADDED, dtype=mx.int32)
    flat_tokens = [token for row in PADDED for token in row]

    with PerMatrixQwen35(tmp_path, vocab_block_rows=32) as full_runner:
        full = full_runner.prefill_shared_prefix(input_ids[0, :1], input_ids[:, 1:], [n - 1 for n in LENGTHS])

    runner, store = make_per_matrix_runner(
        tmp_path,
        flat_tokens,
        vocab_block_rows=32,
        class_only_head=True,
        class_token_ids=CLASS_IDS,
    )
    with runner:
        result = runner.prefill_shared_prefix(input_ids[0, :1], input_ids[:, 1:], [n - 1 for n in LENGTHS])
        mx.synchronize()
        stats = runner.stats.to_dict()
        request = store.schedule[-1]

    _compare_class_scores(full.logits, result.logits)
    assert request.kind == "rows"
    assert request.purpose == "class_head"
    assert request.row_ids == tuple(CLASS_IDS)
    assert request.nbytes == 5 * 64 * 2
    assert stats["class_head_row_reads"] == 5
    assert stats["class_head_row_bytes"] == 5 * 64 * 2
    assert stats["vocab_block_reads"] == 0
