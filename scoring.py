"""Prompt construction, response-token resolution and five-class scoring."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from results import to_numpy_float32

RESPONSE_SCORES = (1, 2, 3, 4, 5)
RESPONSE_LABELS = ("1", "2", "3", "4", "5")
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
PROMPT_TEMPLATE = (PROMPT_DIR / "pubmed_classification.txt").read_text(encoding="utf-8")


@dataclass(frozen=True)
class ResponseToken:
    score: int
    label: str
    token_id: int
    token: str


def build_chat_prompt(tokenizer: Any, user_content: str) -> Tuple[str, List[int]]:
    """Apply the model chat template with thinking disabled."""
    messages = [{"role": "user", "content": user_content}]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    prompt_ids = [int(token_id) for token_id in prompt_ids]
    if not prompt_text.endswith("</think>\n\n"):
        raise ValueError(
            "Expected a closed, empty thinking block at the end of the prompt; "
            f"got suffix {prompt_text[-32:]!r}. Thinking is not disabled."
        )
    return prompt_text, prompt_ids


def resolve_response_tokens(
    tokenizer: Any, prompt_text: str, prompt_ids: Sequence[int]
) -> List[ResponseToken]:
    """Resolve and verify the five single-token response labels.

    The check is deliberately against ``prompt_text + label`` so that the
    response token is verified in its exact suffix context.  Qwen tokenizers
    are sensitive to whether a leading space is present.
    """
    prompt_ids = [int(token_id) for token_id in prompt_ids]
    resolved: List[ResponseToken] = []
    for score, label in zip(RESPONSE_SCORES, RESPONSE_LABELS):
        standalone_ids = tokenizer.encode(label, add_special_tokens=False)
        if len(standalone_ids) != 1:
            raise ValueError(
                f"Response label {label!r} is not a single token: {standalone_ids}"
            )
        full_ids = tokenizer.encode(prompt_text + label, add_special_tokens=False)
        if full_ids[:-1] != prompt_ids or len(full_ids) != len(prompt_ids) + 1:
            raise ValueError(
                f"Response label {label!r} does not append as exactly one token "
                f"to the prompt suffix. Prompt tokens={len(prompt_ids)}, "
                f"full tokens={len(full_ids)}, appended={full_ids[len(prompt_ids):]}"
            )
        token_id = int(full_ids[-1])
        if token_id != int(standalone_ids[0]):
            raise ValueError(
                f"Contextual token id {token_id} for {label!r} differs from its "
                f"standalone token id {standalone_ids[0]}"
            )
        resolved.append(
            ResponseToken(
                score=score,
                label=label,
                token_id=token_id,
                token=tokenizer.decode([token_id]),
            )
        )
    token_ids = [token.token_id for token in resolved]
    if len(set(token_ids)) != len(token_ids):
        raise ValueError(f"Response token ids are not unique: {token_ids}")
    return resolved


def compute_classification_metrics(
    logits: np.ndarray,
    response_ids: Sequence[int],
) -> Dict[str, Any]:
    """Compute full-softmax and conditional statistics for the five class tokens."""
    logits = to_numpy_float32(logits).astype(np.float64)
    if logits.ndim != 1:
        raise ValueError(f"Expected a 1-D vocabulary logit vector, got {logits.shape}")
    response_ids = [int(token_id) for token_id in response_ids]
    if len(response_ids) != len(RESPONSE_SCORES):
        raise ValueError(
            f"Expected {len(RESPONSE_SCORES)} response token ids, "
            f"got {len(response_ids)}"
        )
    if len(set(response_ids)) != len(response_ids):
        raise ValueError(f"Duplicate response token ids: {response_ids}")
    if min(response_ids) < 0 or max(response_ids) >= logits.shape[0]:
        raise ValueError(
            f"Response token id outside vocabulary of size {logits.shape[0]}: "
            f"{response_ids}"
        )

    # Full-vocabulary softmax, in float64 for stable probability arithmetic.
    shifted = logits - np.max(logits)
    exponentials = np.exp(shifted)
    probabilities = exponentials / exponentials.sum()

    unconditional = probabilities[response_ids]
    permitted_mass = float(unconditional.sum())
    if not np.isfinite(permitted_mass) or permitted_mass <= 0.0:
        raise ValueError(f"Permitted response mass is not positive: {permitted_mass}")

    conditional = unconditional / permitted_mass
    conditional_entropy = float(
        -np.sum(conditional * np.log(np.maximum(conditional, 1e-300)))
    )
    best = int(np.argmax(conditional))

    return {
        "unconditional_probabilities": [float(value) for value in unconditional],
        "permitted_mass": permitted_mass,
        "conditional_probabilities": [float(value) for value in conditional],
        "conditional_entropy_nats": conditional_entropy,
        "most_probable_score": RESPONSE_SCORES[best],
        "most_probable_label": RESPONSE_LABELS[best],
        "most_probable_token_id": int(response_ids[best]),
    }


def _load_classes(path: str | Path) -> Tuple[Dict[str, Any], ...]:
    classes = tuple(json.loads(Path(path).read_text(encoding="utf-8")))
    if len(classes) != 5 or [item.get("id") for item in classes] != list(range(1, 6)):
        raise ValueError("Class definitions must have IDs 1 through 5 in order")
    if any(
        not isinstance(item.get(key), str) or not item[key]
        for item in classes
        for key in ("label", "short_label")
    ):
        raise ValueError("Each class must have a label and short_label")
    return classes


CLASSES = _load_classes(PROMPT_DIR / "pubmed_categories.json")


def _category_block() -> str:
    return "\n".join(
        f"{item['id']}. {item['label']}\n   Primary objective: {item['description']}"
        for item in CLASSES
    )


def render_article_prompt(title: str, abstract: str) -> str:
    categories = _category_block() if "{categories}" in PROMPT_TEMPLATE else ""
    return PROMPT_TEMPLATE.format(categories=categories, title=title, abstract=abstract)


def class_only_scores(five_logits: Any) -> Dict[str, Any]:
    """Score five class logits directly, without a full-vocabulary denominator."""
    logits = to_numpy_float32(five_logits).astype(np.float64)
    if logits.shape != (len(CLASSES),):
        raise ValueError(
            f"Expected {len(CLASSES)} class logits, got shape {logits.shape}"
        )
    shifted = logits - np.max(logits)
    exponentials = np.exp(shifted)
    probabilities = exponentials / exponentials.sum()
    order = sorted(range(len(probabilities)), key=lambda i: (-probabilities[i], i))
    top_classes = [
        {
            "class_id": int(CLASSES[index]["id"]),
            "label": CLASSES[index]["label"],
            "short_label": CLASSES[index]["short_label"],
            "probability": float(probabilities[index]),
        }
        for index in order[:3]
    ]
    entropy = float(
        -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-300)))
    )
    normalized_entropy_confidence = 1.0 - entropy / math.log(len(CLASSES))
    normalized_entropy_confidence = max(
        0.0, min(1.0, normalized_entropy_confidence)
    )
    margin = float(probabilities[order[0]] - probabilities[order[1]])
    return {
        "raw_logits": [float(value) for value in logits],
        "class_probabilities": [float(value) for value in probabilities],
        "top_classes": top_classes,
        "predicted_class_id": int(CLASSES[order[0]]["id"]),
        "predicted_class_label": CLASSES[order[0]]["label"],
        "predicted_class_short": CLASSES[order[0]]["short_label"],
        "top1_confidence": float(probabilities[order[0]]),
        "margin": margin,
        "normalized_entropy_confidence": normalized_entropy_confidence,
        "permitted_mass": None,
    }


def multiclass_scores(
    full_logits: Any, class_token_ids: Sequence[int]
) -> Dict[str, Any]:
    """Score the selected classes and their total full-vocabulary probability."""
    logits = to_numpy_float32(full_logits).astype(np.float64)
    if len(class_token_ids) != len(CLASSES):
        raise ValueError("Expected five class token ids")
    metrics = compute_classification_metrics(logits, class_token_ids)
    scores = class_only_scores(logits[list(class_token_ids)])
    scores["permitted_mass"] = float(metrics["permitted_mass"])
    return scores
