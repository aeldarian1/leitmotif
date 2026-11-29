"""Ekstrakcija i spremanje L2-normaliziranih Sentence-BERT embeddinga."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.config import DEFAULT_EMBEDDING_MODEL


def get_device() -> str:
    """Vraća 'cuda' ako je dostupan GPU, inače 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str | None = None,
) -> SentenceTransformer:
    """Učitava zadani Sentence-BERT model na odabrani uređaj."""
    target_device = device or get_device()
    return SentenceTransformer(model_name, device=target_device)


def encode_texts(
    texts: Sequence[str],
    model: SentenceTransformer,
    batch_size: int | None = None,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """Kodira sekvencu tekstova u L2-normaliziranu float32 matricu embeddinga."""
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
    model: SentenceTransformer,
    force_recompute: bool = False,
    batch_size: int | None = None,
) -> np.ndarray:
    """Učitava spremljene embeddinge s diska ako odgovaraju broju zapisa ili ih računa i sprema."""
    if not force_recompute and cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == len(texts):
            return cached.astype(np.float32, copy=False)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings = encode_texts(texts=texts, model=model, batch_size=batch_size)
    np.save(cache_path, embeddings)
    return embeddings
