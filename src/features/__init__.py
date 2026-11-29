"""Semantic embedding extraction and cross-modal audio feature mapping (Step 3)."""

from src.features.audio_features import (
    CrossModalAudioMapper,
    build_mood_seed_profiles,
    fit_seed_calibration,
    project_embeddings_to_mood_seeds,
    train_and_predict_track_mood_embeddings,
    train_and_validate_crossmodal_mapper,
)
from src.features.embeddings import encode_or_load, encode_texts, get_device, load_embedding_model
from src.features.text_builders import (
    build_book_texts,
    build_bridge_texts,
    build_spotify_texts,
    format_mood_seed_text,
    format_single_book_text,
)

__all__ = [
    "CrossModalAudioMapper",
    "build_mood_seed_profiles",
    "fit_seed_calibration",
    "project_embeddings_to_mood_seeds",
    "train_and_validate_crossmodal_mapper",
    "encode_or_load",
    "encode_texts",
    "get_device",
    "load_embedding_model",
    "build_book_texts",
    "build_bridge_texts",
    "build_spotify_texts",
    "format_mood_seed_text",
    "format_single_book_text",
]
