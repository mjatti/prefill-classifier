import json
from pathlib import Path
import numpy as np
import classify as cp
import pytest
from classify import save_representations


def test_artifact_writers(tmp_path: Path):
    article = {
        "id": "12345",
        "title": "A <b>title</b>",
        "abstract": "An abstract",
        "year": "2024",
        "doi": "10.1/example",
    }
    scores = cp.multiclass_scores(
        np.zeros(1000, dtype=np.float64), [16, 17, 18, 19, 20]
    )
    record = cp.make_record(article, "per_matrix", 42, 0.5, 1234, scores)

    jsonl_path = tmp_path / "results.jsonl"
    cp.write_jsonl(jsonl_path, [record])

    loaded = json.loads(jsonl_path.read_text(encoding="utf-8"))
    assert loaded["pmid"] == "12345"
    assert len(loaded["raw_logits"]) == 5
    assert len(loaded["class_probabilities"]) == 5
    assert loaded["predicted_class_id"] == 1
    assert "source_queries" not in loaded
    assert "journal" not in loaded


def test_representation_artifact_schema(tmp_path: Path):
    path = tmp_path / "representations.npz"
    save_representations(
        path,
        layer_residuals=np.zeros((2, 32, 2560), dtype=np.float32),
        final_hidden=np.zeros((2, 2560), dtype=np.float32),
        last_logits=np.zeros((2, 248320), dtype=np.float32),
        response_token_ids=[16, 17, 18, 19, 20],
        expected_labels=np.asarray([1, 5], dtype=np.int32),
        predicted_labels=np.asarray([2, 5], dtype=np.int32),
    )
    with np.load(path) as data:
        assert data["layer_residuals"].shape == (2, 32, 2560)
        assert data["final_hidden"].shape == (2, 2560)
        assert data["last_logits"].shape == (2, 248320)
        assert data["response_token_ids"].tolist() == [16, 17, 18, 19, 20]
        assert data["expected_labels"].tolist() == [1, 5]
        assert data["predicted_labels"].tolist() == [2, 5]


def test_representation_artifact_accepts_bf16_mlx_arrays(tmp_path: Path):
    mx = pytest.importorskip("mlx.core")
    path = tmp_path / "representations_bf16.npz"
    save_representations(
        path,
        layer_residuals=mx.zeros((1, 4, 64), dtype=mx.bfloat16),
        final_hidden=mx.zeros((1, 64), dtype=mx.bfloat16),
        last_logits=mx.zeros((1, 128), dtype=mx.bfloat16),
        response_token_ids=[16, 17, 18, 19, 20],
        expected_labels=np.asarray([3], dtype=np.int32),
        predicted_labels=np.asarray([2], dtype=np.int32),
    )
    with np.load(path) as data:
        assert data["layer_residuals"].dtype == np.float32
        assert data["final_hidden"].dtype == np.float32
        assert data["last_logits"].dtype == np.float32
        assert data["layer_residuals"].shape == (1, 4, 64)
