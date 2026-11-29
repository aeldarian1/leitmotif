"""Extraction and disk caching of L2-normalized Sentence-BERT embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.config import DEFAULT_EMBEDDING_MODEL


def get_device() -> str:
    """Returns 'cuda' when a GPU is available, otherwise 'cpu'."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str | None = None,
) -> Any:
    """Loads the configured Sentence-BERT model onto the target device."""
    from sentence_transformers import SentenceTransformer

    target_device = device or get_device()
    return SentenceTransformer(model_name, device=target_device)


def encode_texts(
    texts: Sequence[str],
    model: Any,
    batch_size: int | None = None,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """Encodes a sequence of texts into an L2-normalized float32 embedding matrix."""
    if batch_size is None:
        batch_size = 128 if str(model.device).startswith("cuda") else 64

    embeddings = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def encode_or_load(
    texts: Sequence[str],
    cache_path: Path,
    model: Any,
    force_recompute: bool = False,
    batch_size: int | None = None,
    save_dtype: Any = np.float32,
) -> np.ndarray:
    """Loads cached embeddings if row count AND embedding dimension match; otherwise encodes and saves."""
    get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    expected_dim = get_dim()
    if not force_recompute and cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == (len(texts), expected_dim):
            return cached.astype(np.float32, copy=False)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings = encode_texts(texts=texts, model=model, batch_size=batch_size)
    np.save(cache_path, embeddings.astype(save_dtype))
    return embeddings
