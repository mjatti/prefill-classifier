"""Model resolution and loading helpers."""

from __future__ import annotations

from typing import Optional


def resolve_model_revision(model_id: str, requested: Optional[str]) -> Optional[str]:
    if requested:
        return requested
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_id).sha
    except Exception:
        return None


