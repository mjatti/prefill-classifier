# Installation and usage

## Requirements

- Apple Silicon macOS with a supported MLX / `mlx-lm` installation for model
  inference.
- Python 3.12 or later and [`uv`](https://docs.astral.sh/uv/).
- Enough local or external storage for the model checkpoint. The 27B BF16
  [checkpoint](https://huggingface.co/mlx-community/Qwen3.5-27B-bf16) is roughly 55 GB.

## Install and run

Run the commands from a checkout of this repository; it is not an installable
Python package.

```bash
uv sync
uv run python classify.py --help
```

Run an eight-record per-matrix smoke benchmark. The first run downloads the
default 55GB model if it is not already cached:

```bash
uv run python classify.py \
  --backend per_matrix --batch-size 8 --limit 8 \
  --length-bucketing \
  --out artifacts/pubmed_27b_smoke
```

Run the full bundled dataset with the per-matrix backend:

```bash
uv run python classify.py \
  --backend per_matrix --batch-size 8 \
  --length-bucketing \
  --out artifacts/pubmed_27b_per_matrix
```

To use the layer backend, download Qwen3.5-27B BF16 **(55GB!)** and create a
layer-organized copy. Both copies need roughly 110GB in total. Replace the
example paths with locations on a drive with enough free space:

```bash
uvx --from huggingface_hub hf download mlx-community/Qwen3.5-27B-bf16 \
  --local-dir ./models/Qwen3.5-27B-bf16
uv run python helper/repack_by_layer.py ./models/Qwen3.5-27B-bf16 ./models/Qwen3.5-27B-by-layer
```

The repacker converts the model into individual layer files for sequential SSD
reading and records tensor offsets in an index.

Run the per-layer GPU backend with the class-only five-row head:

```bash
uv run python classify.py \
  --model ./models/Qwen3.5-27B-by-layer \
  --backend per_layer --batch-size 8 --limit 8 \
  --length-bucketing --class-only-head \
  --out artifacts/pubmed_27b_per_layer_class_only
```

The classification prompt and class definitions are in
`prompts/pubmed_classification.txt` and `prompts/pubmed_categories.json`.

Add `--save-representations` to write the per-article layer residuals, final
hidden states and output logits to `representations.npz`.

Pass `--model` to use another local checkpoint or Hugging Face model id. The
streaming backends require checkpoints matching the implemented Qwen3.5 tensor
names and operations.

