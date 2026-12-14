# Qwen3.5-27B on a 16GB MacBook Air

*... with caveats*

This repository is a PoC of using a too-big-to-fit LLM on a device with 16GB of memory. The demonstrated use case is classification of scientific publication abstracts with a natural language input.

[Qwen3.5-27B-BF16](https://huggingface.co/Qwen/Qwen3.5-27B) is an open-weight, unquantized 27 billion parameter model that surpasses GPT-5 mini on some benchmarks reported in its model card. Loading its weights in full typically requires a machine with 64GB of RAM. So what gives?

## Cutting corners -  all prefill, no decode

When processing a prompt, an LLM _prefills_ the model state by passing the prompt through the model, layer by layer. The output of the last layer is a hidden representation of the prompt. It is converted to logits for the possible next tokens. In this demo, abstracts are classified into five groups based on their field.

In essence, we request a classification result as the first token and read its logits without performing the decoding phase. This drastically lowers computation requirements, while leveraging the massive training large models have undergone. We hypothesize that these zero-shot classification results are akin to what a non-thinking model would output as text, but this remains unvalidated. For background on prefill and decode, see [SARATHI](https://arxiv.org/abs/2308.16369).

## Making it fit -  loading a layer at a time

A model such as Qwen3.5-27B consists of 64 layers. To fit it on a device with limited memory, a fast SSD can load the next layer asynchronously while the GPU processes the previous one. In our tests, the layered model used around 1GB of memory allocated by [MLX](https://github.com/ml-explore/mlx), Apple's machine-learning framework for Apple silicon. This is not the total system memory used. Batching allows the GPU to process several abstracts while each set of weights is loaded. At 60 useful tokens per second and 800 tokens per abstract, the theoretical throughput is approximately 270 abstracts per hour.

[FlexGen](https://proceedings.mlr.press/v202/sheng23a.html) is related work on running large models with limited accelerator memory using offloading and batching.

## The caveat

Obviously, the major restriction of this approach is that no tokens (or text) are generated after the first-token logits are read. So, this is not a chatbot.

---

## Description

Several steps were taken to make this work. Below is a bit more formal description:

| Optimization type | What it includes | Rationale |
|---|---|---|
| **Fit model computation into memory** | Stream weights one matrix or one layer at a time. | The full model exceeds the available memory. |
| **Hide the SSD latency** | Prefetch the next matrix or layer while the GPU evaluates the current one. | Overlap loading and computation. |
| **Avoid repeating input computation** | Batch abstracts, group similar-length inputs, and compute a shared prompt prefix once. | Reduce repeated work and padding. |
| **Reduce output work** | Optionally score only the five class-token logits. | Avoid reading and projecting the full vocabulary. |

Both GPU streaming backends have been evaluated: the layer backend reads one
layer at a time; the matrix backend reads one matrix at a time.

## Computing environment

The proof of concept was run on an Apple MacBook Air with an M4 chip and 16 GiB
of unified memory. Model files were stored on a 2 TB Kingston SSD in an Acasis
TB405 Air Thunderbolt enclosure.

## What it does

- Classifies PubMed abstracts into five research-topic categories from title
  and abstract text.
- Computes final-position logits and derives class probabilities, top three
  classes, margin and entropy. Permitted probability mass is reported with the
  full output head and is unavailable with the class-only head. Confidence
  metrics are not calibrated.
- Writes `results.jsonl`, `summary.json`, and optionally `representations.npz`.

Shared-prefix execution is always used. Each prompt must contain at least two
tokens, and prompts in a batch must share their first token.

## Classification prompt

Each article's title and abstract are inserted into this template, which is
then wrapped in the model's chat format:

```text
You are classifying a biomedical research article into exactly one of five mutually exclusive categories.

Categories: {categories}

Choose the most specific category that describes the article's primary research objective. When multiple categories apply, prefer the more specific category (for example, category 1 over category 2 when ancestry inference is the primary objective).

Article title: {title}
Abstract: {abstract}

Reply with exactly one digit from 1 to 5 and nothing else. Do not explain your answer.
```

`{title}` and `{abstract}` come from the article. `{categories}` contains
these labels and their descriptions:

1. Genetic population structure and ancestry inference
2. Other statistical genetics and genomics
3. Other bioinformatics and computational biology
4. Clinical research and epidemiology
5. Other research

Within a batch (here 8), the tokenized prompts share a common beginning. Conceptually:

```text
    [ shared | abstract 1 ],
    [ shared | abstract 2  ],
    [ shared | abstract 3  ],
    [ shared | abstract 4  ],
    [ shared | abstract 5   ],
    [ shared | abstract 6    ],
    [ shared | abstract 7     ],
    [ shared | abstract 8      ]
```

The shared prefix is processed once. Its exact boundary is determined from the
tokenized prompts and can vary between batches.

## Results and limits

Below is a shortened example from a single-article, class-only run. The model
produces logits; the classification script calculates the class probabilities
and adds the article metadata and predicted label.

```json
{
  "class_probabilities": [0.0000243, 0.0007089, 0.9982028, 0.0002608, 0.0008033],
  "raw_logits": [17.75, 21.125, 28.375, 20.125, 21.25],
  ...
  "pmid": "40713495",
  "title": "Soft graph clustering for single-cell RNA sequencing data.",
  "backend": "per_matrix",
  "batch_size": 1,
  "token_count": 817,
  ...
  "predicted_class_id": 3,
  "predicted_class_label": "Other bioinformatics and computational biology",
  "top1_confidence": 0.9982
}
```

The model predicts class 3 with confidence 0.9982. This is a prediction, not
an accuracy measurement: the dataset has no ground-truth labels.

Qwen3.5-27B BF16 on the M4 Air, using length bucketing and a shared prefix:

| Backend | Abstracts | Batch | Time | Useful tokens/s | Abstracts/min | Peak MLX |
|---|---:|---:|---:|---:|---:|---:|
| Per-matrix | 98 | 8 | 1,148 s | 58.91 | 5.12 | 1.156 GiB |


## Future work

- **Multi-variable classification:** Explore scoring separate groups of class
  tokens from a single next-token logit vector, producing a distribution for
  each variable in one prefill. This requires distinct token groups and
  validation that their normalized scores meaningfully represent each variable.
- **Newer Apple chips:** Benchmark M5, M5 Pro and M6 against the M4 Air. Prefill
  involves substantial GPU computation, especially large matrix multiplications.
- **Apple Neural Engine:** Explore an ANE implementation alongside the GPU.
  Potential gains depend on operation support, transfer overhead and shared
  memory bandwidth; this has not been validated.
- **Newer models:** Add and benchmark [Qwen3.8](https://github.com/QwenLM/Qwen3.8)
  and [Qwen4](https://huggingface.co/blog/qwen4). They may improve classification,
  but require implementation changes and evaluation. Qwen4's mixture-of-experts
  architecture is not supported by the current backends.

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

## Dataset

`data/pubmed.jsonl` is included as the benchmark input. It contains records
retrieved from PubMed using the query set in `helper/fetch_abstracts.py`.
To retrieve a fresh sample, inspect the query and count options first:

```bash
uv run python helper/fetch_abstracts.py --help
```

## Validation

The tests use tiny synthetic checkpoints and fake tokenizers; they do not
require downloading the 27B weights. Run them with:

```bash
uv run pytest -q
```
