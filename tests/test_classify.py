import pytest

import argparse
import json
from pathlib import Path
import numpy as np
import classify  # noqa: E402
import classify as cp
from tests.conftest import FakePipelineTokenizer  # noqa: E402
import classify as classify_pubmed  # noqa: E402


@pytest.fixture
def gpu_helpers():
    pytest.importorskip("mlx.core")
    import mlx_lm.utils
    from tests.conftest import write_tiny_checkpoint
    from tests.conftest import _make_bf16_tiny_model
    from tests.conftest import write_tiny_by_layer_checkpoint
    return mlx_lm, write_tiny_checkpoint, _make_bf16_tiny_model, write_tiny_by_layer_checkpoint


def test_per_matrix_classify_writes_artifacts(gpu_helpers, tmp_path: Path, monkeypatch):
    mlx_lm, write_tiny_checkpoint, _make_bf16_tiny_model, write_tiny_by_layer_checkpoint = gpu_helpers
    model = _make_bf16_tiny_model()
    model_dir = tmp_path / "model"
    write_tiny_checkpoint(model_dir, model)
    tokenizer = FakePipelineTokenizer()

    monkeypatch.setattr("qwen35_common.resolve_model_path", lambda *args, **kwargs: model_dir)
    monkeypatch.setattr(
        classify, "resolve_model_revision", lambda *args: "tiny"
    )
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda *args, **kwargs: tokenizer)

    data_path = tmp_path / "data.jsonl"
    data_path.write_text(
        json.dumps(
            {"id": "x", "title": "T", "abstract": "A", "expected_score": 3}
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    args = argparse.Namespace(
        model="tiny",
        revision=None,
        data=str(data_path),
        out=str(out_dir),
        limit=None,
        backend="per_matrix", batch_size=1, length_bucketing=True,
        save_representations=True,
    )
    summary = classify.run(args)

    assert (out_dir / "summary.json").exists()
    assert (out_dir / "results.jsonl").exists()
    assert (out_dir / "representations.npz").exists()
    assert summary["backend"] == "per_matrix"
    assert summary["model_revision"] == "tiny"
    assert summary["model_dimensions"]["num_hidden_layers"] == 4
    assert summary["per_matrix"]["embedding_row_reads"] == 5
    assert summary["per_matrix"]["live_weight_bytes"] == 0

    record = json.loads((out_dir / "results.jsonl").read_text(encoding="utf-8"))
    assert record["token_count"] == 5
    assert record["predicted_class_id"] in (1, 2, 3, 4, 5)
    with np.load(out_dir / "representations.npz") as data:
        assert data["layer_residuals"].shape == (1, 4, 64)
        assert data["last_logits"].shape == (1, 128)
        assert data["response_token_ids"].tolist() == [16, 17, 18, 19, 20]


def test_classify_pubmed_backend_orchestration(gpu_helpers, tmp_path: Path, monkeypatch):
    mlx_lm, write_tiny_checkpoint, _make_bf16_tiny_model, write_tiny_by_layer_checkpoint = gpu_helpers
    model = _make_bf16_tiny_model()
    model_dir = tmp_path / "model"
    write_tiny_checkpoint(model_dir, model)
    tokenizer = FakePipelineTokenizer()
    dims = {"num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 128}

    data_path = tmp_path / "pubmed.jsonl"
    data_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "id": "27534393",
                    "title": "Excluded",
                    "abstract": "Excluded abstract",
                    "year": "2020",
                    "doi": "10/excluded",
                },
                {
                    "id": "1",
                    "title": "First article",
                    "abstract": "First abstract",
                    "year": "2021",
                    "doi": "10/first",
                },
                {
                    "id": "2",
                    "title": "Second article",
                    "abstract": "Second abstract",
                    "year": "2022",
                    "doi": "10/second",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / f"out_per_matrix"

    monkeypatch.setattr(classify_pubmed, "resolve_model_revision", lambda *args: "tiny")
    monkeypatch.setattr(
        "qwen35_common.resolve_model_path", lambda *args, **kwargs: model_dir
    )
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda *args, **kwargs: tokenizer)

    args = argparse.Namespace(
        data=str(data_path),
        out=str(out_dir),
        model="tiny",
        revision=None,
        backend="per_matrix",
        batch_size=1,
        length_bucketing=True,
        limit=None,
    )
    summary = classify_pubmed.run(args)

    assert (out_dir / "results.jsonl").exists()
    assert (out_dir / "summary.json").exists()
    assert summary["backend"] == "per_matrix"
    assert summary["n_dataset"] == 3
    assert summary["n_classified"] == 2
    assert summary["n_excluded"] == 1
    assert summary["excluded_pmids"] == ["27534393"]
    assert len(summary["class_tokens"]) == 5
    assert sum(item["count"] for item in summary["class_distribution"].values()) == 2
    assert summary["peak_mlx_memory_bytes"] > 0

    lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["pmid"] == "1"
    assert len(first["raw_logits"]) == 5
    assert len(first["class_probabilities"]) == 5
    assert "source_queries" not in first
    assert "journal" not in first


class VariableTokenizer(FakePipelineTokenizer):
    def apply_chat_template(self, messages, tokenize=True, **kwargs):
        content = messages[0]["content"]
        length = 5 + (len(content) % 11)
        text = "USER:" + content + self.suffix
        return list(range(1, length + 1)) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        if text in classify_pubmed.RESPONSE_LABELS:
            return [16 + int(text) - 1]
        assert text.startswith("USER:")
        content = text.split(self.suffix, 1)[0][5:]
        length = 5 + (len(content) % 11)
        ids = list(range(1, length + 1))
        body = text.split(self.suffix, 1)[1]
        if body:
            ids.append(16 + int(body) - 1)
        return ids


def test_classify_pubmed_batched_padding(gpu_helpers, tmp_path: Path, monkeypatch):
    mlx_lm, write_tiny_checkpoint, _make_bf16_tiny_model, write_tiny_by_layer_checkpoint = gpu_helpers
    model = _make_bf16_tiny_model()
    model_dir = tmp_path / "model"
    write_tiny_checkpoint(model_dir, model)
    tokenizer = VariableTokenizer()
    dims = {"num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 128}

    data_path = tmp_path / "pubmed.jsonl"
    data_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "id": "27534393",
                    "title": "Excluded",
                    "abstract": "Excluded abstract",
                    "year": "2020",
                    "doi": "10/excluded",
                },
                {
                    "id": "1",
                    "title": "A",
                    "abstract": "Short",
                    "year": "2021",
                    "doi": "10/1",
                },
                {
                    "id": "2",
                    "title": "A much longer title for padding",
                    "abstract": "A substantially longer abstract text",
                    "year": "2022",
                    "doi": "10/2",
                },
                {
                    "id": "3",
                    "title": "Medium title",
                    "abstract": "Medium length abstract!",
                    "year": "2023",
                    "doi": "10/3",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "batch_per_matrix"

    monkeypatch.setattr(classify_pubmed, "resolve_model_revision", lambda *args: "tiny")
    monkeypatch.setattr(
        "qwen35_common.resolve_model_path", lambda *args, **kwargs: model_dir
    )
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda *args, **kwargs: tokenizer)

    args = argparse.Namespace(
        data=str(data_path),
        out=str(out_dir),
        model="tiny",
        revision=None,
        backend="per_matrix",
        batch_size=2,
        length_bucketing=True,
        limit=None,
    )
    summary = classify_pubmed.run(args)

    assert summary["batch_size"] == 2
    assert summary["num_batches"] == 2
    assert summary["n_classified"] == 3
    assert summary["padding_tokens"] > 0
    assert summary["padding_token_fraction"] > 0
    assert summary["batches"][0]["batch_size"] == 2
    assert summary["batches"][1]["batch_size"] == 1
    assert summary["batches"][0]["input_padded_tokens"] > summary["batches"][0]["useful_tokens"]
    assert summary["batches"][0]["shared_prefix_length"] > 0
    assert summary["batches"][0]["computed_token_positions"] < summary["batches"][0]["input_padded_tokens"]
    assert summary["total_redundant_prefix_tokens_eliminated"] > 0
    records = [
        json.loads(line)
        for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 3
    assert all(record["batch_size"] in (1, 2) for record in records)
    assert any(record["padded_token_count"] > record["token_count"] for record in records)
    assert summary["logical_weight_bytes_per_batch"] > 0
    assert summary["logical_weight_bytes_per_article"] > 0


@pytest.mark.parametrize(
    "length_bucketing",
    [False, True],
)
def test_length_bucketing_preserves_results(gpu_helpers, 
    tmp_path: Path, monkeypatch, length_bucketing
):
    mlx_lm, write_tiny_checkpoint, _make_bf16_tiny_model, write_tiny_by_layer_checkpoint = gpu_helpers
    model = _make_bf16_tiny_model()
    model_dir = tmp_path / "model"
    write_tiny_checkpoint(model_dir, model)
    tokenizer = VariableTokenizer()
    dims = {"num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 128}
    data_path = tmp_path / "pubmed.jsonl"
    data_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "id": "27534393",
                    "title": "Excluded",
                    "abstract": "Excluded abstract",
                    "year": "2020",
                    "doi": "10/excluded",
                },
                {
                    "id": "1",
                    "title": "A",
                    "abstract": "Short",
                    "year": "2021",
                    "doi": "10/1",
                },
                {
                    "id": "2",
                    "title": "A much longer title for padding",
                    "abstract": "A substantially longer abstract text!",
                    "year": "2022",
                    "doi": "10/2",
                },
                {
                    "id": "3",
                    "title": "Medium title",
                    "abstract": "Medium length abstract",
                    "year": "2023",
                    "doi": "10/3",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(classify_pubmed, "resolve_model_revision", lambda *args: "tiny")
    monkeypatch.setattr(
        "qwen35_common.resolve_model_path", lambda *args, **kwargs: model_dir
    )
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda *args, **kwargs: tokenizer)

    baseline_dir = tmp_path / "baseline"
    baseline_args = argparse.Namespace(
        data=str(data_path),
        out=str(baseline_dir),
        model="tiny",
        revision=None,
        backend="per_matrix",
        batch_size=2,
        length_bucketing=False,
        limit=None,
    )
    baseline_summary = classify_pubmed.run(baseline_args)
    baseline = [
        json.loads(line)
        for line in (baseline_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    out_dir = tmp_path / f"cfg_{length_bucketing}"
    args = argparse.Namespace(
        data=str(data_path),
        out=str(out_dir),
        model="tiny",
        revision=None,
        backend="per_matrix",
        batch_size=2,
        length_bucketing=length_bucketing,
        limit=None,
    )
    summary = classify_pubmed.run(args)
    records = [
        json.loads(line)
        for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["pmid"] for record in records] == ["1", "2", "3"]
    assert [record["pmid"] for record in baseline] == ["1", "2", "3"]
    for baseline_record, record in zip(baseline, records):
        assert np.max(
            np.abs(
                np.asarray(baseline_record["raw_logits"])
                - np.asarray(record["raw_logits"])
            )
        ) < 1e-2
        assert np.max(
            np.abs(
                np.asarray(baseline_record["class_probabilities"])
                - np.asarray(record["class_probabilities"])
            )
        ) < 1e-3
        assert baseline_record["predicted_class_id"] == record["predicted_class_id"]
    assert summary["length_bucketing"] is length_bucketing
    assert summary["total_computed_token_positions"] > 0
    assert summary["total_redundant_prefix_tokens_eliminated"] > 0
    assert summary["total_computed_token_positions"] < summary["total_padded_tokens"]
    if length_bucketing:
        assert summary["padding_tokens"] <= baseline_summary["padding_tokens"]




SUFFIXES = [[5, 6, 7], [8, 9], [10, 11, 12, 13]]


MAX_SUFFIX = max(len(suffix) for suffix in SUFFIXES)


class _LayerVariableTokenizer(FakePipelineTokenizer):
    def apply_chat_template(self, messages, tokenize=True, **kwargs):
        content = messages[0]["content"]
        length = 5 + len(content) % 11
        text = "USER:" + content + self.suffix
        return list(range(1, length + 1)) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        if text in {"1", "2", "3", "4", "5"}:
            return [15 + int(text)]
        content = text.split(self.suffix, 1)[0][5:]
        length = 5 + len(content) % 11
        ids = list(range(1, length + 1))
        body = text.split(self.suffix, 1)[1]
        if body:
            ids.append(15 + int(body))
        return ids


def test_classify_pubmed_layer_backend_shared_prefix(gpu_helpers, tmp_path: Path, monkeypatch):
    mlx_lm, write_tiny_checkpoint, _make_bf16_tiny_model, write_tiny_by_layer_checkpoint = gpu_helpers
    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    model_dir = tmp_path / "model"
    write_tiny_by_layer_checkpoint(model_dir, model)
    tokenizer = _LayerVariableTokenizer()
    data_path = tmp_path / "pubmed.jsonl"
    data_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"id": "1", "title": "A", "abstract": "Short"},
                {"id": "2", "title": "A much longer title for shared prefix",
                 "abstract": "A substantially longer abstract text"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_shared"
    monkeypatch.setattr(classify_pubmed, "resolve_model_revision", lambda *args: "tiny")
    monkeypatch.setattr("qwen35_common.resolve_model_path", lambda *args, **kwargs: model_dir)
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda *args, **kwargs: tokenizer)

    args = argparse.Namespace(
        data=str(data_path), out=str(out_dir), model="tiny", revision=None,
        backend="per_layer", batch_size=2, length_bucketing=False,
        limit=None,
    )
    summary = classify_pubmed.run(args)
    assert summary["batches"][0]["shared_prefix_length"] > 0
    assert summary["total_redundant_prefix_tokens_eliminated"] > 0
    records = [
        json.loads(line)
        for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["pmid"] for record in records] == ["1", "2"]


def test_classify_pubmed_layer_backend(gpu_helpers, tmp_path: Path, monkeypatch):
    mlx_lm, write_tiny_checkpoint, _make_bf16_tiny_model, write_tiny_by_layer_checkpoint = gpu_helpers
    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    model_dir = tmp_path / "model"
    write_tiny_by_layer_checkpoint(model_dir, model)
    tokenizer = FakePipelineTokenizer()

    data_path = tmp_path / "pubmed.jsonl"
    data_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "id": "27534393",
                    "title": "Excluded",
                    "abstract": "Excluded abstract",
                    "year": "2020",
                    "doi": "10/excluded",
                },
                {
                    "id": "1",
                    "title": "First article",
                    "abstract": "First abstract",
                    "year": "2021",
                    "doi": "10/1",
                },
                {
                    "id": "2",
                    "title": "Second article",
                    "abstract": "Second abstract",
                    "year": "2022",
                    "doi": "10/2",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"

    monkeypatch.setattr(classify_pubmed, "resolve_model_revision", lambda *args: "tiny")
    monkeypatch.setattr(
        "qwen35_common.resolve_model_path", lambda *args, **kwargs: model_dir
    )
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda *args, **kwargs: tokenizer)

    args = argparse.Namespace(
        data=str(data_path),
        out=str(out_dir),
        model="tiny",
        revision=None,
        backend="per_layer",
        batch_size=2,
        length_bucketing=True,
        limit=None,
    )
    summary = classify_pubmed.run(args)

    assert summary["backend"] == "per_layer"
    assert summary["per_layer"] is not None
    assert summary["per_layer"]["layers_streamed"] >= 4
    assert summary["per_layer"]["embedding_rows_read"] > 0
    assert summary["per_layer"]["output_head_blocks"] > 0
    assert summary["per_layer"]["resident_bytes"] == 64 * 2
    assert summary["n_classified"] == 2
    assert summary["logical_weight_bytes_per_batch"] == pytest.approx(
        summary["logical_weight_bytes_read"] / summary["num_batches"]
    )
    assert summary["logical_weight_bytes_per_article"] == pytest.approx(
        summary["logical_weight_bytes_read"] / summary["n_classified"]
    )
    assert not {
        "total_tokens", "total_input_padded_tokens", "tokens_per_second",
        "batch_latencies_seconds", "shared_prefix_lengths",
        "mean_prefill_latency_seconds", "peak_mlx_memory_gib", "peak_rss_gib",
    } & summary.keys()
    assert (out_dir / "results.jsonl").exists()
    records = [
        json.loads(line)
        for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["pmid"] for record in records] == ["1", "2"]




SEQUENCES = [[1, 2, 3, 4, 5, 6], [1, 8, 9], [1, 11, 12, 13]]


LENGTHS = [len(sequence) for sequence in SEQUENCES]


MAX_LENGTH = max(LENGTHS)


PADDED = [sequence + [0] * (MAX_LENGTH - len(sequence)) for sequence in SEQUENCES]


@pytest.mark.parametrize("backend", ["per_matrix", "per_layer"])
def test_classify_pubmed_class_only_artifacts(gpu_helpers, 
    tmp_path: Path, monkeypatch, backend
):
    mlx_lm, write_tiny_checkpoint, _make_bf16_tiny_model, write_tiny_by_layer_checkpoint = gpu_helpers
    model = _make_bf16_tiny_model(tie_word_embeddings=False)
    model_dir = tmp_path / "model"
    if backend == "per_layer":
        write_tiny_by_layer_checkpoint(model_dir, model)
    else:
        write_tiny_checkpoint(model_dir, model)
    tokenizer = FakePipelineTokenizer()
    data_path = tmp_path / "pubmed.jsonl"
    data_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"id": "1", "title": "First article", "abstract": "First abstract"},
                {"id": "2", "title": "Second article", "abstract": "Second abstract"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    monkeypatch.setattr(classify_pubmed, "resolve_model_revision", lambda *args: "tiny")
    monkeypatch.setattr(
        "qwen35_common.resolve_model_path", lambda *args, **kwargs: model_dir
    )
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda *args, **kwargs: tokenizer)

    args = argparse.Namespace(
        data=str(data_path),
        out=str(out_dir),
        model="tiny",
        revision=None,
        backend=backend,
        batch_size=2,
        length_bucketing=False,
        class_only_head=True,
        limit=None,
    )
    summary = classify_pubmed.run(args)

    assert summary["class_only_head"] is True
    assert summary["permitted_mass_available"] is False
    assert summary["mean_confidence_metrics"]["permitted_mass"] is None
    if backend == "per_layer":
        assert summary["per_layer"]["output_head_rows_read"] == 5
    else:
        assert summary["per_matrix"]["class_head_row_reads"] == 5
        assert summary["batches"][0]["class_head_row_reads"] == 5

    records = [
        json.loads(line)
        for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2
    assert all(record["permitted_mass"] is None for record in records)
    assert all(len(record["raw_logits"]) == 5 for record in records)


def test_load_articles_excludes_pmid_without_modifying_dataset(tmp_path: Path):
    path = tmp_path / "pubmed.jsonl"
    rows = [
        {"id": "27534393", "title": "excluded", "abstract": "x"},
        {"id": "1", "title": "keep", "abstract": "y"},
        {"id": "2", "title": "keep2", "abstract": "z"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    total, excluded, articles = cp.load_articles(path)
    assert total == 3
    assert excluded == 1
    assert [row["id"] for row in articles] == ["1", "2"]
    assert path.read_text(encoding="utf-8") == before
