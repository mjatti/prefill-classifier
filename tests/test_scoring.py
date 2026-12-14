import math
import numpy as np
import pytest
from classify import compute_classification_metrics, multiclass_scores
import classify as cp
from classify import RESPONSE_LABELS, build_chat_prompt, render_article_prompt, resolve_response_tokens


RESPONSE_IDS = [16, 17, 18, 19, 20]


def test_uniform_logits_give_uniform_conditional_distribution():
    logits = np.zeros(1000, dtype=np.float32)
    metrics = compute_classification_metrics(logits, RESPONSE_IDS)

    assert metrics["permitted_mass"] == pytest.approx(5 / 1000)
    assert metrics["conditional_probabilities"] == pytest.approx([0.2] * 5)
    assert metrics["conditional_entropy_nats"] == pytest.approx(math.log(5))
    assert metrics["most_probable_score"] == 1
    scores = multiclass_scores(logits, RESPONSE_IDS)
    assert scores["class_probabilities"] == pytest.approx([0.2] * 5)
    assert scores["margin"] == pytest.approx(0.0)
    assert scores["normalized_entropy_confidence"] == pytest.approx(0.0)
    assert [item["class_id"] for item in scores["top_classes"]] == [1, 2, 3]


def test_entropy_for_concentrated_mass():
    logits = np.full(1000, -100.0, dtype=np.float32)
    logits[20] = 100.0  # response token for score 5
    metrics = compute_classification_metrics(logits, RESPONSE_IDS)

    assert metrics["permitted_mass"] == pytest.approx(1.0, abs=1e-12)
    assert metrics["conditional_probabilities"][-1] == pytest.approx(1.0)
    assert metrics["conditional_entropy_nats"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["most_probable_score"] == 5
    assert metrics["most_probable_label"] == "5"
    assert metrics["most_probable_token_id"] == 20
    scores = multiclass_scores(logits, RESPONSE_IDS)
    assert scores["predicted_class_id"] == 5
    assert scores["top1_confidence"] == pytest.approx(1.0)
    assert scores["margin"] == pytest.approx(1.0)
    assert scores["normalized_entropy_confidence"] == pytest.approx(1.0)


def test_unconditional_probabilities_come_from_full_vocabulary_softmax():
    # A huge non-response logit makes the permitted mass small, but conditional
    # probabilities must still renormalise over the five responses.
    logits = np.zeros(100, dtype=np.float64)
    logits[0] = 20.0
    logits[16:21] = [0.0, 1.0, 2.0, 3.0, 4.0]
    metrics = compute_classification_metrics(logits, RESPONSE_IDS)

    full_probs = np.exp(logits - logits.max())
    full_probs /= full_probs.sum()
    assert metrics["unconditional_probabilities"] == pytest.approx(
        full_probs[16:21].tolist()
    )
    assert metrics["permitted_mass"] == pytest.approx(full_probs[16:21].sum())
    assert sum(metrics["conditional_probabilities"]) == pytest.approx(1.0)


def test_bf16_mlx_logits_are_cast_for_numpy():
    mx = pytest.importorskip("mlx.core")
    logits = mx.zeros((1000,), dtype=mx.bfloat16)
    metrics = compute_classification_metrics(logits, RESPONSE_IDS)
    assert metrics["permitted_mass"] == pytest.approx(5 / 1000)
    assert metrics["conditional_probabilities"] == pytest.approx([0.2] * 5)


def test_conditional_distribution_sums_to_one():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=500)
    metrics = compute_classification_metrics(logits, RESPONSE_IDS)
    assert sum(metrics["conditional_probabilities"]) == pytest.approx(1.0)
    assert 0.0 <= metrics["conditional_entropy_nats"] <= math.log(5)


@pytest.mark.parametrize(
    "response_ids",
    [
        [16, 17],  # wrong number of responses
        [16, 16, 17, 18, 19],  # duplicate
        [16, 17, 18, 19, 2000],  # outside vocabulary
        [16, 17, 18, 19, -1],  # negative
    ],
)
def test_invalid_response_ids_raise(response_ids):
    with pytest.raises(ValueError):
        compute_classification_metrics(np.zeros(1000), response_ids)


def test_non_vector_logits_raise():
    with pytest.raises(ValueError):
        compute_classification_metrics(np.zeros((2, 1000)), RESPONSE_IDS)


def test_class_definitions_are_five_ordered_categories():
    assert [item["id"] for item in cp.CLASSES] == [1, 2, 3, 4, 5]
    assert len({item["label"] for item in cp.CLASSES}) == 5


def test_prompt_uses_only_title_and_abstract():
    prompt = cp.render_article_prompt("A title", "An abstract")
    assert "A title" in prompt
    assert "An abstract" in prompt
    assert "source_queries" not in prompt
    assert "journal" not in prompt.lower()
    assert "doi" not in prompt.lower()
    assert "Reply with exactly one digit from 1 to 5" in prompt


class FakeTokenizer:
    """Small tokenizer stub for prompt-suffix and schema tests."""

    def __init__(self, labels=("1", "2", "3", "4", "5"), two_token_label=None):
        self.labels = labels
        self.two_token_label = two_token_label
        self.prompt_id = 100
        self.suffix = "</think>\n\n"

    def apply_chat_template(self, messages, tokenize=True, **kwargs):
        text = "USER:" + messages[0]["content"] + self.suffix
        if tokenize:
            return [self.prompt_id]
        return text

    def encode(self, text, add_special_tokens=False):
        if not text.startswith("USER:"):
            assert text in self.labels
            return [ord("0") + int(text)]
        ids = [self.prompt_id]
        body = text.split(self.suffix, 1)[1]
        if body:
            if body == self.two_token_label:
                return ids + [9, 9]
            ids.append(ord("0") + int(body))
        return ids

    def decode(self, ids):
        return chr(ord("0") + ids[0] - ord("0"))

    def __len__(self):
        return 1000


def test_render_prompt_and_chat_template_disable_thinking():
    tokenizer = FakeTokenizer()
    prompt = render_article_prompt("A", "B")
    text, ids = build_chat_prompt(tokenizer, prompt)
    assert "Article title: A" in text
    assert text.endswith("</think>\n\n")
    assert ids == [100]


def test_response_tokens_are_verified_in_prompt_suffix():
    tokenizer = FakeTokenizer()
    text, ids = build_chat_prompt(tokenizer, "hello")
    tokens = resolve_response_tokens(tokenizer, text, ids)
    assert [token.label for token in tokens] == list(RESPONSE_LABELS)
    assert [token.token_id for token in tokens] == [ord("0") + i for i in range(1, 6)]


def test_two_token_response_label_is_rejected():
    tokenizer = FakeTokenizer(two_token_label="2")
    text, ids = build_chat_prompt(tokenizer, "hello")
    try:
        resolve_response_tokens(tokenizer, text, ids)
    except ValueError as exc:
        assert "single token" in str(exc) or "exactly one token" in str(exc)
    else:
        raise AssertionError("Expected a ValueError for a two-token label")
