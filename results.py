"""Result serialization helpers for the classification pipeline."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np


def to_numpy_float32(value: Any) -> np.ndarray:
    """Convert to NumPy after casting MLX BF16 to FP32.

    NumPy cannot consume MLX bfloat16 arrays through the buffer protocol
    (``ValueError: 'bfloat16' is not a valid PEP 3118 buffer format string``).
    Casting here keeps model weights and inference in BF16; only the host-side
    copy used for analysis and artifact serialization is FP32.
    """
    try:
        import mlx.core as mx
    except ImportError:
        return np.asarray(value, dtype=np.float32)
    if isinstance(value, mx.array):
        value = value.astype(mx.float32)
    return np.asarray(value, dtype=np.float32)


def make_record(
    article: Dict[str, Any],
    backend: str,
    token_count: int,
    prefill_latency_seconds: float,
    peak_mlx_memory_bytes: int,
    scores: Dict[str, Any],
    *,
    batch_size: int = 1,
    batch_latency_seconds: float | None = None,
    padded_token_count: int | None = None,
) -> Dict[str, Any]:
    return {
        "pmid": str(article["id"]),
        "title": str(article.get("title", "")),
        "abstract": str(article.get("abstract", "")),
        "year": str(article.get("year", "")),
        "doi": str(article.get("doi", "")),
        "backend": backend,
        "batch_size": int(batch_size),
        "token_count": int(token_count),
        "padded_token_count": int(
            padded_token_count if padded_token_count is not None else token_count
        ),
        "prefill_latency_seconds": float(prefill_latency_seconds),
        "batch_latency_seconds": float(
            batch_latency_seconds
            if batch_latency_seconds is not None
            else prefill_latency_seconds
        ),
        "peak_mlx_memory_bytes": int(peak_mlx_memory_bytes),
        **scores,
    }


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_summary(path: str | Path, summary: Dict[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def save_representations(
    path: str | Path,
    layer_residuals: Any,
    final_hidden: Any,
    last_logits: Any,
    response_token_ids: Sequence[int],
    expected_labels: np.ndarray,
    predicted_labels: np.ndarray,
) -> None:
    np.savez_compressed(
        path,
        layer_residuals=to_numpy_float32(layer_residuals),
        final_hidden=to_numpy_float32(final_hidden),
        last_logits=to_numpy_float32(last_logits),
        response_token_ids=np.asarray(response_token_ids, dtype=np.int32),
        expected_labels=expected_labels,
        predicted_labels=predicted_labels,
    )


def aggregate_matrix_stats(matrix_batch_stats, matrix_batch_metrics):
    per_matrix_sums = {key: sum(stats[key] for stats in matrix_batch_stats) for key in (
        "full_tensor_reads", "full_tensor_bytes", "embedding_row_reads", "embedding_row_bytes",
        "vocab_block_reads", "vocab_block_bytes", "class_head_row_reads", "class_head_row_bytes",
        "pread_calls", "bytes_read", "read_seconds", "decode_seconds", "gpu_eval_seconds",
    )}
    per_matrix_peaks = {key: max(stats[key] for stats in matrix_batch_stats) for key in (
        "peak_live_weight_bytes", "peak_mlx_memory_bytes",
    )}
    per_matrix_pipeline_sums = {key: sum(stats[key] for stats in matrix_batch_metrics) for key in (
        "io_gpu_overlap_seconds", "prep_gpu_overlap_seconds", "producer_eval_gpu_overlap_seconds",
        "consumer_wait_seconds", "producer_wait_seconds", "read_union_seconds", "decode_union_seconds",
        "prep_union_seconds", "main_eval_union_seconds", "producer_eval_union_seconds",
    )}
    per_matrix_pipeline_peaks = {key: max(stats[key] for stats in matrix_batch_metrics) for key in (
        "peak_queued_weight_bytes", "peak_staging_bytes",
    )}
    per_matrix_stats = {
        **per_matrix_sums,
        **per_matrix_peaks,
        "tensor_reads": (
            per_matrix_sums["full_tensor_reads"]
            + per_matrix_sums["embedding_row_reads"]
            + per_matrix_sums["vocab_block_reads"]
            + per_matrix_sums["class_head_row_reads"]
        ),
        "live_weight_bytes": 0,
    }
    per_matrix_stats["weight_preparation_seconds"] = (
        float(per_matrix_stats.get("read_seconds", 0.0))
        + float(per_matrix_stats.get("decode_seconds", 0.0))
    )

    per_matrix_pipeline = {
        **per_matrix_pipeline_sums,
        **per_matrix_pipeline_peaks,
    }
    per_matrix_pipeline["queue_capacity"] = 1
    per_matrix_pipeline["prefetch_depth"] = 1
    per_matrix_pipeline["io_gpu_overlap_fraction_of_io"] = (
        per_matrix_pipeline_sums["io_gpu_overlap_seconds"]
        / max(per_matrix_pipeline_sums["read_union_seconds"], 1e-12)
    )
    per_matrix_pipeline["io_gpu_overlap_fraction_of_gpu"] = (
        per_matrix_pipeline_sums["io_gpu_overlap_seconds"]
        / max(per_matrix_pipeline_sums["main_eval_union_seconds"], 1e-12)
    )
    per_matrix_pipeline["prep_gpu_overlap_fraction_of_prep"] = (
        per_matrix_pipeline_sums["prep_gpu_overlap_seconds"]
        / max(per_matrix_pipeline_sums["prep_union_seconds"], 1e-12)
    )
    per_matrix_pipeline["prep_gpu_overlap_fraction_of_gpu"] = (
        per_matrix_pipeline_sums["prep_gpu_overlap_seconds"]
        / max(per_matrix_pipeline_sums["main_eval_union_seconds"], 1e-12)
    )

    return per_matrix_stats, per_matrix_pipeline


def build_summary(
    records, batch_records, classes, args,
    revision, model_path, dimensions, config, data_path, n_dataset,
    excluded_pmids, n_excluded, class_tokens_summary, class_only_head, inference_wall_seconds, total_elapsed_seconds,
    peak_rss_bytes, validation, per_matrix_stats, per_layer_stats, per_matrix_metrics, per_matrix_pipeline, setup_seconds, per_matrix_setup_seconds,
):
    total_useful_tokens = sum(batch["useful_tokens"] for batch in batch_records)
    total_padded_tokens = sum(batch["input_padded_tokens"] for batch in batch_records)
    total_computed_token_positions = sum(batch["computed_token_positions"] for batch in batch_records)
    total_redundant_prefix_tokens = sum(batch["redundant_prefix_tokens_eliminated"] for batch in batch_records)
    batch_latencies = [batch["latency_seconds"] for batch in batch_records]
    peaks = [batch["peak_mlx_memory_bytes"] for batch in batch_records]
    distribution = {
        str(item["id"]): {
            "label": item["label"],
            "count": 0,
            "fraction": 0.0,
        }
        for item in classes
    }
    for record in records:
        bucket = distribution[str(record["predicted_class_id"])]
        bucket["count"] += 1
    for bucket in distribution.values():
        bucket["fraction"] = bucket["count"] / len(records)

    mean_confidence_metrics = {}
    for key in (
        "top1_confidence",
        "margin",
        "normalized_entropy_confidence",
        "permitted_mass",
    ):
        values = [record[key] for record in records if record[key] is not None]
        mean_confidence_metrics[key] = (
            float(np.mean(values)) if values else None
        )
    total_prefill_seconds = float(sum(batch_latencies))
    mean_batch_latency = float(np.mean(batch_latencies))
    num_batches = len(batch_records)
    padding_tokens = total_padded_tokens - total_useful_tokens
    padding_token_fraction = (
        padding_tokens / total_padded_tokens if total_padded_tokens else 0.0
    )
    padding_overhead_fraction = (
        padding_tokens / total_useful_tokens if total_useful_tokens else 0.0
    )
    useful_tokens_per_second = total_useful_tokens / max(
        total_prefill_seconds, 1e-12
    )
    amortized_seconds_per_article = total_prefill_seconds / len(records)
    peak_mlx_memory_bytes = int(max(peaks))
    total_weight_bytes = (
        int(per_matrix_stats["bytes_read"]) if per_matrix_stats is not None
        else int(per_layer_stats["bytes_read"]) if per_layer_stats is not None
        else None
    )
    summary = {
        "backend": args.backend,
        "model_id": args.model,
        "model_revision": revision,
        "model_path": str(model_path),
        "model_dimensions": dimensions,
        "model_config": config,
        "data_path": str(data_path),
        "n_dataset": n_dataset,
        "n_classified": len(records),
        "excluded_pmids": sorted(excluded_pmids),
        "n_excluded": n_excluded,
        "class_definitions": list(classes),
        "class_tokens": class_tokens_summary,
        "class_only_head": class_only_head,
        "permitted_mass_available": not class_only_head,
        "class_distribution": distribution,
        "mean_confidence_metrics": mean_confidence_metrics,
        "batch_size": int(args.batch_size),
        "length_bucketing": bool(args.length_bucketing),
        "num_batches": num_batches,
        "batches": batch_records,
        "total_useful_tokens": total_useful_tokens,
        "total_padded_tokens": total_padded_tokens,
        "padding_tokens": padding_tokens,
        "padding_token_fraction": padding_token_fraction,
        "padding_overhead_fraction": padding_overhead_fraction,
        "total_computed_token_positions": total_computed_token_positions,
        "total_redundant_prefix_tokens_eliminated": total_redundant_prefix_tokens,
        "mean_batch_latency_seconds": mean_batch_latency,
        "amortized_seconds_per_article": amortized_seconds_per_article,
        "total_prefill_seconds": total_prefill_seconds,
        "inference_wall_seconds": inference_wall_seconds,
        "total_elapsed_seconds": total_elapsed_seconds,
        "abstracts_per_minute": len(records) / inference_wall_seconds * 60.0,
        "useful_tokens_per_second": useful_tokens_per_second,
        "computed_token_positions_per_second": (
            total_computed_token_positions / max(total_prefill_seconds, 1e-12)
        ),
        "logical_weight_bytes_per_batch": (
            total_weight_bytes / num_batches if total_weight_bytes is not None else None
        ),
        "logical_weight_bytes_per_article": (
            total_weight_bytes / len(records) if total_weight_bytes is not None else None
        ),
        "peak_mlx_memory_bytes": peak_mlx_memory_bytes,
        "peak_live_weight_bytes": (
            per_matrix_stats["peak_live_weight_bytes"]
            if per_matrix_stats is not None
            else (
                per_layer_stats.get("resident_bytes", 0)
                + per_layer_stats.get("peak_live_layer_bytes", 0)
                if per_layer_stats is not None
                else None
            )
        ),
        "peak_rss_bytes": peak_rss_bytes,
        "logical_weight_bytes_read": (
            per_matrix_stats.get("bytes_read")
            if per_matrix_stats is not None
            else (
                per_layer_stats.get("bytes_read")
                if per_layer_stats is not None
                else None
            )
        ),
        "pread_calls": (
            per_matrix_stats.get("pread_calls")
            if per_matrix_stats is not None
            else (
                per_layer_stats.get("pread_calls")
                if per_layer_stats is not None
                else None
            )
        ),
        "weight_read_seconds": (
            per_matrix_stats.get("read_seconds")
            if per_matrix_stats is not None
            else (
                per_layer_stats.get("read_seconds")
                if per_layer_stats is not None
                else None
            )
        ),
        "weight_decode_seconds": (
            per_matrix_stats.get("decode_seconds") if per_matrix_stats is not None else None
        ),
        "weight_preparation_seconds": (
            per_matrix_stats.get("weight_preparation_seconds")
            if per_matrix_stats is not None
            else (
                per_layer_stats.get("materialize_seconds")
                if per_layer_stats is not None
                else None
            )
        ),
        "gpu_eval_seconds": (
            per_matrix_stats.get("gpu_eval_seconds")
            if per_matrix_stats is not None
            else (
                per_layer_stats.get("gpu_layer_seconds", 0.0)
                + per_layer_stats.get("final_seconds", 0.0)
                if per_layer_stats is not None
                else None
            )
        ),
        "validation": validation,
        "per_matrix": per_matrix_stats,
        "per_layer": per_layer_stats,
        "per_matrix_metrics": per_matrix_metrics,
        "per_matrix_pipeline": per_matrix_pipeline,
        "setup_seconds": setup_seconds,
        "per_matrix_runner_setup_seconds": per_matrix_setup_seconds,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "notes": [
            "No ground-truth labels were used; source_queries, journal, year, and DOI were not shown to the model.",
            "Confidence metrics are uncalibrated model scores. No classification accuracy is reported.",
            "One prefill pass per article; no autoregressive decoding, training, or fine-tuning.",
            "useful_tokens_per_second excludes padding.",
            "padding_overhead_fraction = padding tokens / useful tokens; padding_token_fraction = padding tokens / padded tokens.",
            "Batched per-matrix prefill reads each weight matrix once per batch and applies it to all batch elements.",
        ],
    }
    return summary
