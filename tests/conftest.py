"""Shared helpers for creating test models, checkpoints and tokenizers."""

from __future__ import annotations

import json
import struct
from dataclasses import asdict
from pathlib import Path

import numpy as np


def make_tiny_model(tie_word_embeddings: bool = True) -> TextModel:
    import mlx.core as mx
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    args = TextModelArgs(
        model_type="qwen3_5_text",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        max_position_embeddings=128,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        tie_word_embeddings=tie_word_embeddings,
        rms_norm_eps=1e-6,
        rope_parameters={
            "type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    model = TextModel(args)
    model.eval()
    mx.eval(model.parameters())
    return model


def _make_bf16_tiny_model(tie_word_embeddings: bool = True):
    import mlx.core as mx
    model = make_tiny_model(tie_word_embeddings=tie_word_embeddings)
    model.set_dtype(mx.bfloat16)
    for layer in model.layers:
        if layer.is_linear:
            # Match the real checkpoint: A_log remains FP32.
            layer.linear_attn.A_log = layer.linear_attn.A_log.astype(mx.float32)
    mx.eval(model.parameters())
    return model


def _raw_tensor(array: mx.array):
    import mlx.core as mx
    dtype = str(array.dtype).replace("mlx.core.", "")
    if dtype == "bfloat16":
        return "BF16", tuple(array.shape), np.asarray(array.view(mx.uint16)).tobytes()
    if dtype == "float32":
        return "F32", tuple(array.shape), np.asarray(array).tobytes()
    if dtype == "float16":
        return "F16", tuple(array.shape), np.asarray(array).tobytes()
    if dtype == "int32":
        return "I32", tuple(array.shape), np.asarray(array).tobytes()
    raise ValueError(f"Unsupported test dtype: {dtype}")


def write_safetensors(path: str | Path, tensors: dict) -> None:
    path = Path(path)
    header = {}
    offset = 0
    data = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        data.append(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((-len(header_bytes)) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for raw in data:
            handle.write(raw)


def write_tiny_checkpoint(model_dir: str | Path, model) -> None:
    from mlx.utils import tree_flatten
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, parameter in tree_flatten(model.parameters()):
        tensors[f"language_model.{name}"] = _raw_tensor(parameter)
    config = {"model_type": "qwen3_5", "text_config": asdict(model.args)}
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    write_safetensors(model_dir / "model.safetensors", tensors)
    weight_map = {name: "model.safetensors" for name in tensors}
    index = {
        "metadata": {"total_size": sum(len(value[2]) for value in tensors.values())},
        "weight_map": weight_map,
    }
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )


def write_tiny_by_layer_checkpoint(model_dir: str | Path, model) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, parameter in tree_flatten(model.parameters()):
        prefixed = f"language_model.{name}"
        tensors[prefixed] = _raw_tensor(parameter)
    tensors["vision_tower.dummy"] = _raw_tensor(
        mx.zeros((1,), dtype=mx.bfloat16)
    )

    files = {}
    for name, value in tensors.items():
        if "embed_tokens.weight" in name:
            filename = "embeddings.safetensors"
        elif "lm_head.weight" in name:
            filename = "output-head.safetensors"
        elif name.endswith("model.norm.weight"):
            filename = "final-norm.safetensors"
        elif "vision_tower" in name:
            filename = "vision.safetensors"
        else:
            marker = "model.layers."
            if marker not in name:
                raise ValueError(f"Unexpected tensor name: {name}")
            layer = int(name.split(marker, 1)[1].split(".", 1)[0])
            filename = f"layer-{layer:03d}.safetensors"
        files.setdefault(filename, {})[name] = value

    for filename, values in files.items():
        write_safetensors(model_dir / filename, values)

    config = {"model_type": "qwen3_5", "text_config": asdict(model.args)}
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weight_map = {
        name: filename
        for filename, values in files.items()
        for name in values
    }
    index = {
        "metadata": {
            "total_size": sum(len(value[2]) for value in tensors.values())
        },
        "weight_map": weight_map,
    }
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )


LABEL_IDS = {"1": 16, "2": 17, "3": 18, "4": 19, "5": 20}


class FakePipelineTokenizer:
    prompt_ids = [1, 2, 3, 4, 5]
    suffix = "</think>\n\n"

    def __init__(self):
        self.chat_template = "fake-template"
        self.eos_token = "<eos>"
        self.eos_token_id = 0
        self.pad_token = "<pad>"
        self.name_or_path = "fake-tiny"

    def apply_chat_template(self, messages, tokenize=True, **kwargs):
        text = "USER:" + messages[0]["content"] + self.suffix
        return list(self.prompt_ids) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        if text in LABEL_IDS:
            return [LABEL_IDS[text]]
        assert text.startswith("USER:")
        body = text.split(self.suffix, 1)[1]
        if body:
            return list(self.prompt_ids) + [LABEL_IDS[body]]
        return list(self.prompt_ids)

    def decode(self, ids):
        reverse = {value: key for key, value in LABEL_IDS.items()}
        return reverse.get(ids[0], "")

    def __len__(self):
        return 128
