#!/usr/bin/env python3
"""Zero-shot five-way classification of research abstracts with Qwen3.5.

Each article is classified with one prefill pass. The class identifiers are the
tokens "1".."5" immediately following the chat template's assistant prefix.
No autoregressive decoding is performed.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from helper.model_loading import resolve_model_revision
from results import (
    aggregate_matrix_stats,
    build_summary,
    make_record,
    save_representations,
    to_numpy_float32,
    write_jsonl,
    write_summary,
)
from scoring import (
    CLASSES,
    RESPONSE_LABELS,
    RESPONSE_SCORES,
    ResponseToken,
    build_chat_prompt,
    class_only_scores,
    compute_classification_metrics,
    multiclass_scores,
    render_article_prompt,
    resolve_response_tokens,
)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows


EXCLUDED_PMIDS = {"27534393"}
DEFAULT_DATA = "data/pubmed.jsonl"
DEFAULT_OUT = "artifacts/pubmed_classification"
DEFAULT_MODEL = "mlx-community/Qwen3.5-27B-bf16"

def _process_peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def load_articles(
    path: str | Path, limit: Optional[int] = None,
) -> Tuple[int, int, List[Dict[str, Any]]]:
    """Read the dataset, exclude the designated PMID, and preserve the file."""
    rows = read_jsonl(path)
    excluded = sum(1 for row in rows if str(row.get("id")) in EXCLUDED_PMIDS)
    articles = [
        row for row in rows if str(row.get("id")) not in EXCLUDED_PMIDS
    ]
    if limit is not None:
        articles = articles[:limit]
    return len(rows), excluded, articles


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Each prompt needs at least two tokens; prompts in a batch must share their first token.",
    )
    parser.add_argument("--save-representations", action="store_true", help="Save final hidden states, layer residuals and logits.")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Hugging Face repo id or local checkpoint directory.",
    )
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--backend", choices=["per_matrix", "per_layer"], default="per_matrix"
    )
    parser.add_argument(
        "--class-only-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Score only the five class-token output rows instead of the full head.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Articles per prefill batch."
    )
    parser.add_argument(
        "--length-bucketing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sort by token length before grouping into batches.",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional limit for smoke runs."
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    return args


def _common_prefix_length(sequences: Sequence[Sequence[int]]) -> int:
    if not sequences:
        return 0
    shortest = min(len(sequence) for sequence in sequences)
    first = sequences[0]
    length = 0
    while length < shortest:
        if any(sequence[length] != first[length] for sequence in sequences[1:]):
            break
        length += 1
    return length


def prepare_batches(articles, tokenizer, batch_size, length_bucketing):
    class_signature = None
    class_tokens_summary = None
    prepared = []
    for original_index, article in enumerate(articles):
        title = str(article.get("title", ""))
        abstract = str(article.get("abstract", ""))
        user_content = render_article_prompt(title, abstract)
        prompt_text, prompt_ids = build_chat_prompt(tokenizer, user_content)
        response_tokens = resolve_response_tokens(
            tokenizer, prompt_text, prompt_ids
        )
        class_token_ids = [token.token_id for token in response_tokens]
        signature = tuple(class_token_ids)
        if class_signature is None:
            class_signature = signature
            class_tokens_summary = [
                {
                    "class_id": token.score,
                    "token_id": token.token_id,
                    "token": token.token,
                }
                for token in response_tokens
            ]
        elif signature != class_signature:
            raise RuntimeError(
                "Class token ids changed across prompts: "
                f"{class_signature} vs {signature}"
            )
        prepared.append(
            (original_index, article, prompt_text, prompt_ids, response_tokens)
        )

    if length_bucketing:
        ordered_indices = sorted(
            range(len(prepared)), key=lambda index: len(prepared[index][3])
        )
        batches = [
            [prepared[index] for index in ordered_indices[start : start + batch_size]]
            for start in range(0, len(prepared), batch_size)
        ]
    else:
        batches = [
            prepared[start : start + batch_size]
            for start in range(0, len(prepared), batch_size)
        ]
    return batches, class_signature, class_tokens_summary


def prepare_batch_inputs(token_lists, pad_token_id):
    prefix_length = min(_common_prefix_length(token_lists), min(map(len, token_lists)) - 1)
    if prefix_length < 1:
        raise ValueError("Inputs must share a non-empty prefix and have at least two tokens")
    prefix = token_lists[0][:prefix_length]
    suffixes = [tokens[prefix_length:] for tokens in token_lists]
    lengths = [len(suffix) for suffix in suffixes]
    max_length = max(lengths)
    padded = [suffix + [pad_token_id] * (max_length - len(suffix)) for suffix in suffixes]
    return prefix, padded, lengths


def run(args: argparse.Namespace) -> Dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.utils import load_tokenizer

    from qwen35_common import read_model_config, resolve_model_path
    from qwen35_layer import PerLayerStreamingQwen35
    from qwen35_matrix import make_per_matrix_runner

    if args.backend not in ("per_matrix", "per_layer"):
        raise ValueError(f"Unsupported backend: {args.backend}")

    experiment_start = time.perf_counter()
    data_path = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded_pmids = EXCLUDED_PMIDS
    n_dataset, n_excluded, articles = load_articles(data_path, args.limit)
    if not articles:
        raise ValueError("No articles to classify")
    class_only_head = bool(getattr(args, "class_only_head", False))

    model_input = Path(args.model).expanduser()
    revision = (
        None
        if model_input.exists()
        else resolve_model_revision(args.model, args.revision)
    )
    model_path = resolve_model_path(args.model, revision)
    config, model_args = read_model_config(model_path)
    dimensions = {
        "num_hidden_layers": model_args.num_hidden_layers,
        "hidden_size": model_args.hidden_size,
        "vocab_size": model_args.vocab_size,
    }
    print(
        f"Backend: {args.backend}; model: {args.model}; "
        f"articles: {len(articles)} (dataset {n_dataset}, excluded {n_excluded})",
        flush=True,
    )

    setup_start = time.perf_counter()
    runner = None
    tokenizer = load_tokenizer(model_path)
    batches, class_signature, class_tokens_summary = prepare_batches(
        articles, tokenizer, args.batch_size, args.length_bucketing
    )
    class_only_token_ids = list(class_signature) if class_only_head else None
    if args.backend == "per_layer":
        runner = PerLayerStreamingQwen35(
            model_path,
            expected_dims=dimensions,
            class_only_head=class_only_head,
            class_token_ids=class_only_token_ids,
        )
    setup_seconds = time.perf_counter() - setup_start

    records: List[Dict[str, Any]] = []
    representations = []
    batch_records: List[Dict[str, Any]] = []
    per_matrix_setup_seconds = 0.0
    validation: Optional[Dict[str, Any]] = None
    per_matrix_stats: Optional[Dict[str, Any]] = None
    per_layer_stats: Optional[Dict[str, Any]] = None
    per_matrix_metrics: Optional[Dict[str, Any]] = None
    matrix_batch_stats = []
    matrix_batch_metrics = []

    pad_token_id = (
        getattr(tokenizer, "pad_token_id", None)
        or getattr(tokenizer, "eos_token_id", None)
        or 0
    )
    inference_start = time.perf_counter()

    try:
        for batch_index, batch in enumerate(batches, start=1):
            original_indices = [item[0] for item in batch]
            lengths = [len(item[3]) for item in batch]
            max_length = max(lengths)
            token_lists = [item[3] for item in batch]
            prefix_ids, padded_suffix, suffix_lengths = prepare_batch_inputs(
                token_lists, pad_token_id
            )
            common_prefix_length = len(prefix_ids)
            max_suffix_length = len(padded_suffix[0])
            shared_input_ids = mx.array(prefix_ids, dtype=mx.int32)
            suffix_input_ids = mx.array(padded_suffix, dtype=mx.int32)
            shared_prefix_length = common_prefix_length
            computed_token_positions = common_prefix_length + len(batch) * max_suffix_length
            redundant_prefix_tokens = common_prefix_length * (len(batch) - 1)
            flat_tokens = prefix_ids + [token for row in padded_suffix for token in row]
            useful_tokens = sum(lengths)
            input_padded_tokens = len(batch) * max_length
            padding_tokens = input_padded_tokens - useful_tokens

            per_matrix_runner = None
            per_matrix_store = None
            batch_per_matrix_metrics = None
            batch_stats = None

            if args.backend == "per_layer":
                per_layer_before = runner.stats.to_dict()
            if args.backend == "per_matrix":
                per_matrix_start = time.perf_counter()
                per_matrix_runner, per_matrix_store = make_per_matrix_runner(
                    model_path,
                    flat_tokens,
                    expected_dims=dimensions,
                    class_only_head=class_only_head,
                    class_token_ids=class_only_token_ids,
                )
                per_matrix_setup_seconds += time.perf_counter() - per_matrix_start

            mx.reset_peak_memory()
            mx.synchronize()
            prefill_start = time.perf_counter()
            if args.backend == "per_layer":
                result = runner.prefill_shared_prefix(
                    shared_input_ids, suffix_input_ids, suffix_lengths
                )
                mx.synchronize()
                batch_latency = time.perf_counter() - prefill_start
            else:
                with per_matrix_runner:
                    result = per_matrix_runner.prefill_shared_prefix(
                        shared_input_ids, suffix_input_ids, suffix_lengths
                    )
                    mx.synchronize()
                    batch_latency = time.perf_counter() - prefill_start
                    batch_per_matrix_metrics = per_matrix_store.finalize(
                        per_matrix_runner.eval_events
                    )
                    batch_stats = per_matrix_runner.stats.to_dict()
                    validation = per_matrix_runner.validation
            batch_peak = int(mx.get_peak_memory())

            per_layer_batch_stats = None
            if args.backend == "per_layer":
                per_layer_after = runner.stats.to_dict()
                per_layer_batch_stats = {
                    key: value - per_layer_before.get(key, 0)
                    for key, value in per_layer_after.items()
                    if isinstance(value, (int, float))
                }
            else:
                matrix_batch_stats.append(batch_stats)
                matrix_batch_metrics.append(batch_per_matrix_metrics)
                if len(batches) == 1:
                    per_matrix_metrics = batch_per_matrix_metrics

            logits_matrix = (
                result.logits[None, :]
                if result.logits.ndim == 1
                else result.logits
            )
            if getattr(args, "save_representations", False):
                residuals = to_numpy_float32(result.layer_residuals)
                hidden = to_numpy_float32(result.final_hidden)
                logits = to_numpy_float32(logits_matrix)
                if len(batch) == 1:
                    residuals = residuals.reshape(residuals.shape[0], 1, -1)
                    hidden = hidden.reshape(1, -1)
                for offset, (original_index, article, *_rest) in enumerate(batch):
                    representations.append((original_index, residuals[:, offset, :], hidden[offset], logits[offset], article.get("expected_score", -1)))
            if logits_matrix.shape[0] != len(batch):
                raise RuntimeError(
                    "Prefill returned a different number of logit rows than "
                    "the batch size"
                )

            for offset, (
                original_index,
                article,
                prompt_text,
                prompt_ids,
                response_tokens,
            ) in enumerate(batch):
                batch_class_token_ids = [
                    token.token_id for token in response_tokens
                ]
                if class_only_head:
                    if logits_matrix.shape[1] != len(CLASSES):
                        raise RuntimeError(
                            "Class-only head returned the wrong number of logits: "
                            f"{logits_matrix.shape[1]}"
                        )
                    scores = class_only_scores(logits_matrix[offset])
                else:
                    scores = multiclass_scores(
                        logits_matrix[offset], batch_class_token_ids
                    )
                amortized_latency = batch_latency / len(batch)
                record = make_record(
                    article,
                    args.backend,
                    len(prompt_ids),
                    amortized_latency,
                    batch_peak,
                    scores,
                    batch_size=len(batch),
                    batch_latency_seconds=batch_latency,
                    padded_token_count=max_length,
                )
                record["_original_index"] = original_index
                record["shared_prefix_length"] = shared_prefix_length
                records.append(record)
                print(
                    f"[batch {batch_index}/{len(batches)}, "
                    f"{offset + 1}/{len(batch)}] PMID {record['pmid']} -> "
                    f"{record['predicted_class_id']} "
                    f"({record['predicted_class_short']}) "
                    f"p={record['top1_confidence']:.4f} "
                    f"tokens={record['token_count']} "
                    f"latency={amortized_latency:.2f}s "
                    f"batch_latency={batch_latency:.2f}s",
                    flush=True,
                )
            batch_entry: Dict[str, Any] = {
                "batch_index": batch_index,
                "batch_size": len(batch),
                "original_indices": original_indices,
                "length_bucketing": bool(args.length_bucketing),
                "shared_prefix_length": int(shared_prefix_length),
                "common_prefix_length": int(common_prefix_length),
                "suffix_lengths": suffix_lengths,
                "max_length": int(max_length),
                "max_suffix_length": (
                    int(max_suffix_length)
                ),
                "useful_tokens": int(useful_tokens),
                "input_padded_tokens": int(input_padded_tokens),
                "padding_tokens": int(padding_tokens),
                "computed_token_positions": int(computed_token_positions),
                "redundant_prefix_tokens_eliminated": int(
                    redundant_prefix_tokens
                ),
                "latency_seconds": float(batch_latency),
                "useful_tokens_per_second": float(
                    useful_tokens / max(batch_latency, 1e-12)
                ),
                "computed_token_positions_per_second": float(
                    computed_token_positions / max(batch_latency, 1e-12)
                ),
                "peak_mlx_memory_bytes": batch_peak,
            }
            if batch_stats is not None:
                batch_entry.update(
                    {
                        "logical_weight_bytes_read": int(
                            batch_stats.get("bytes_read", 0)
                        ),
                        "tensor_reads": int(
                            batch_stats.get("full_tensor_reads", 0)
                            + batch_stats.get("embedding_row_reads", 0)
                            + batch_stats.get("vocab_block_reads", 0)
                            + batch_stats.get("class_head_row_reads", 0)
                        ),
                        "class_head_row_reads": int(
                            batch_stats.get("class_head_row_reads", 0)
                        ),
                        "class_head_row_bytes": int(
                            batch_stats.get("class_head_row_bytes", 0)
                        ),
                        "weight_read_seconds": float(
                            batch_stats.get("read_seconds", 0.0)
                        ),
                        "weight_decode_seconds": float(
                            batch_stats.get("decode_seconds", 0.0)
                        ),
                        "weight_preparation_seconds": float(
                            batch_stats.get("read_seconds", 0.0)
                            + batch_stats.get("decode_seconds", 0.0)
                        ),
                        "gpu_eval_seconds": float(
                            batch_stats.get("gpu_eval_seconds", 0.0)
                        ),
                    }
                )
            if batch_per_matrix_metrics is not None:
                batch_entry.update(
                    {
                        "per_matrix_io_gpu_overlap_seconds": float(
                            batch_per_matrix_metrics["io_gpu_overlap_seconds"]
                        ),
                        "per_matrix_prep_gpu_overlap_seconds": float(
                            batch_per_matrix_metrics["prep_gpu_overlap_seconds"]
                        ),
                        "per_matrix_consumer_wait_seconds": float(
                            batch_per_matrix_metrics["consumer_wait_seconds"]
                        ),
                        "per_matrix_producer_wait_seconds": float(
                            batch_per_matrix_metrics["producer_wait_seconds"]
                        ),
                        "per_matrix_peak_queued_weight_bytes": int(
                            batch_per_matrix_metrics["peak_queued_weight_bytes"]
                        ),
                        "per_matrix_peak_staging_bytes": int(
                            batch_per_matrix_metrics["peak_staging_bytes"]
                        ),
                    }
                )
            if per_layer_batch_stats is not None:
                batch_entry.update(
                    {
                        "logical_weight_bytes_read": int(
                            per_layer_batch_stats.get("bytes_read", 0)
                        ),
                        "tensor_reads": int(per_layer_batch_stats.get("reads", 0)),
                        "pread_calls": int(per_layer_batch_stats.get("pread_calls", 0)),
                        "weight_read_seconds": float(
                            per_layer_batch_stats.get("read_seconds", 0.0)
                        ),
                        "weight_preparation_seconds": float(
                            per_layer_batch_stats.get("materialize_seconds", 0.0)
                        ),
                        "gpu_eval_seconds": float(
                            per_layer_batch_stats.get("gpu_layer_seconds", 0.0)
                            + per_layer_batch_stats.get("final_seconds", 0.0)
                        ),
                        "prefetch_wait_seconds": float(
                            per_layer_batch_stats.get("prefetch_wait_seconds", 0.0)
                        ),
                        "output_head_rows_read": int(
                            per_layer_batch_stats.get("output_head_rows_read", 0)
                        ),
                    }
                )
            batch_records.append(batch_entry)
            del result
    finally:
        if runner is not None:
            validation = runner.validation
            per_layer_stats = runner.stats.to_dict()
            runner.close()

    per_matrix_pipeline = None
    if matrix_batch_stats:
        per_matrix_stats, per_matrix_pipeline = aggregate_matrix_stats(
            matrix_batch_stats, matrix_batch_metrics
        )

    records.sort(key=lambda record: record["_original_index"])
    if representations:
        representations.sort(key=lambda item: item[0])
        save_representations(
            out_dir / "representations.npz",
            np.stack([item[1] for item in representations]),
            np.stack([item[2] for item in representations]),
            np.stack([item[3] for item in representations]),
            class_signature,
            np.asarray([item[4] for item in representations], dtype=np.int32),
            np.asarray([record["predicted_class_id"] for record in records], dtype=np.int32),
        )
    for record in records:
        record.pop("_original_index", None)

    inference_wall_seconds = time.perf_counter() - inference_start
    write_jsonl(out_dir / "results.jsonl", records)
    total_elapsed_seconds = time.perf_counter() - experiment_start

    summary = build_summary(
        records, batch_records, CLASSES, args,
        revision, model_path, dimensions, config, data_path, n_dataset,
        excluded_pmids, n_excluded, class_tokens_summary, class_only_head, inference_wall_seconds, total_elapsed_seconds,
        _process_peak_rss_bytes(), validation, per_matrix_stats, per_layer_stats, per_matrix_metrics, per_matrix_pipeline, setup_seconds, per_matrix_setup_seconds,
    )
    write_summary(out_dir / "summary.json", summary)
    print()
    print(f"Wrote {out_dir/'results.jsonl'}")
    print(f"Wrote {out_dir/'summary.json'}")
    print(
        f"Classified {len(records)} articles in {inference_wall_seconds:.2f}s; "
        f"{summary['abstracts_per_minute']:.2f} abstracts/min; "
        f"{summary['useful_tokens_per_second']:.2f} tokens/s; "
        f"peak MLX {summary['peak_mlx_memory_bytes'] / (1024**3):.3f} GiB"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
