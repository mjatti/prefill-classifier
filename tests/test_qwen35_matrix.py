import pytest
pytest.importorskip("mlx.core")

import mlx.core as mx
from pathlib import Path
from qwen35_matrix import make_per_matrix_runner  # noqa: E402
from tests.conftest import write_tiny_checkpoint  # noqa: E402
from tests.conftest import _make_bf16_tiny_model  # noqa: E402
from qwen35_matrix import PerMatrixQwen35  # noqa: E402


def test_async_prefetch_interval_accounting(tmp_path: Path):
    model = _make_bf16_tiny_model()
    write_tiny_checkpoint(tmp_path, model)
    token_ids = [1, 2, 3, 4, 5, 6]
    input_ids = mx.array([token_ids], dtype=mx.int32)


    runner, store = make_per_matrix_runner(
        tmp_path,
        token_ids,
        vocab_block_rows=32,
        expected_dims={"num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 128},
    )
    schedule_length = len(store.schedule)
    with runner:
        result = runner.prefill_shared_prefix(input_ids[0, :3], input_ids[:, 3:], [3])
        per_matrix_stats = store.finalize(runner.eval_events)
        sync_stats = runner.stats.to_dict()

    assert result.logits.shape == (128,)
    assert result.layer_residuals.shape == (4, 64)

    assert per_matrix_stats["queue_capacity"] == 1
    assert per_matrix_stats["prefetch_depth"] == 1
    assert per_matrix_stats["requests_completed"] == schedule_length
    assert per_matrix_stats["peak_queued_weight_bytes"] > 0
    assert per_matrix_stats["peak_staging_bytes"] > 0
    assert per_matrix_stats["consumer_wait_seconds"] >= 0.0
    assert per_matrix_stats["producer_wait_seconds"] >= 0.0
    assert len(per_matrix_stats["read_intervals"]) == schedule_length
    assert len(per_matrix_stats["prep_intervals"]) == schedule_length
    assert len(per_matrix_stats["producer_eval_intervals"]) == schedule_length
    assert len(per_matrix_stats["main_eval_intervals"]) == len(runner.eval_events)
    assert per_matrix_stats["io_gpu_overlap_seconds"] >= 0.0
    assert per_matrix_stats["prep_gpu_overlap_seconds"] >= 0.0
    assert 0.0 <= per_matrix_stats["io_gpu_overlap_fraction_of_io"] <= 1.0
    assert 0.0 <= per_matrix_stats["io_gpu_overlap_fraction_of_gpu"] <= 1.0

    assert sync_stats["live_weight_bytes"] == 0
    assert sync_stats["peak_live_weight_bytes"] >= per_matrix_stats["peak_queued_weight_bytes"]
    assert sync_stats["full_tensor_reads"] > 0
    assert sync_stats["bytes_read"] == (
        sync_stats["full_tensor_bytes"]
        + sync_stats["embedding_row_bytes"]
        + sync_stats["vocab_block_bytes"]
    )


def test_interval_overlap_uses_merged_timestamps():
    from qwen35_matrix import intersection_length, merge_intervals

    assert merge_intervals([(0, 2), (1, 3), (10, 11)]) == [(0, 3), (10, 11)]
    # (0,10) and (20,30) against (5,25): 5 + 5 = 10 seconds.
    assert intersection_length([(0, 10), (20, 30)], [(5, 25)]) == 10.0
    assert intersection_length([(0, 1)], [(2, 3)]) == 0.0


def test_async_untied_lm_head_uses_lm_head_schedule(tmp_path: Path):
    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    write_tiny_checkpoint(tmp_path, model)
    token_ids = [1, 2, 3, 4, 5, 6]
    input_ids = mx.array([token_ids], dtype=mx.int32)

    runner, store = make_per_matrix_runner(
        tmp_path,
        token_ids,
        vocab_block_rows=32,
        expected_dims={"num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 128},
    )
    with runner:
        result = runner.prefill_shared_prefix(input_ids[0, :3], input_ids[:, 3:], [3])
        store.finalize(runner.eval_events)

    assert any(
        request.kind == "range" and request.name == "language_model.lm_head.weight"
        for request in store.schedule
    )
    assert result.logits.shape == (128,)


@pytest.mark.parametrize("class_only", [False, True])
def test_prefetch_schedule_matches_executed_requests(tmp_path, class_only):
    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    write_tiny_checkpoint(tmp_path, model)
    prefix = [1, 2, 3]
    suffix = [[4, 5], [6, 0]]
    tokens = prefix + [token for row in suffix for token in row]
    runner, store = make_per_matrix_runner(
        tmp_path, tokens, vocab_block_rows=32,
        class_only_head=class_only, class_token_ids=[16, 17, 18, 19, 20] if class_only else None,
    )
    with runner:
        runner.prefill_shared_prefix(mx.array(prefix), mx.array(suffix), [2, 1])
        assert store._cursor == len(store.schedule)


def test_per_matrix_dimension_guard(tmp_path: Path):
    model = _make_bf16_tiny_model()
    write_tiny_checkpoint(tmp_path, model)
    with pytest.raises(RuntimeError, match="do not match"):
        PerMatrixQwen35(
            tmp_path,
            expected_dims={
                "num_hidden_layers": 32,
                "hidden_size": 2560,
                "vocab_size": 248320,
            },
        )
