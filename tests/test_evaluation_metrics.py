"""Unit tests for evaluation metrics and catalog personalization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    compute_catalog_metrics,
    compute_intra_list_diversity,
    evaluate_single_recommendation,
)
from src.models.filtering import MusicFilterConfig


def test_intra_list_diversity_bounds():
    identical = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    orthogonal = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    assert np.isclose(compute_intra_list_diversity(identical), 0.0, atol=1e-6)
    assert np.isclose(compute_intra_list_diversity(orthogonal), 1.0, atol=1e-6)


def test_evaluate_single_recommendation_compliance_and_mae():
    recs = pd.DataFrame(
        [
            {"track_id": "1", "artists": "A", "track_genre": "ambient", "popularity": 40, "instrumentalness": 0.90, "valence": 0.30, "energy": 0.50, "acousticness": 0.60, "audio_sim": 0.85, "audio_cosine": 0.75, "semantic_raw": 0.35},
            {"track_id": "2", "artists": "B", "track_genre": "piano", "popularity": 50, "instrumentalness": 0.80, "valence": 0.40, "energy": 0.60, "acousticness": 0.70, "audio_sim": 0.80, "audio_cosine": 0.70, "semantic_raw": 0.40},
        ]
    )
    emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    aud = np.array([[0.2, 0.5], [0.3, 0.6]], dtype=np.float32)
    m = evaluate_single_recommendation(
        recs_df=recs,
        target_audio_raw={"valence": 0.35, "energy": 0.55, "acousticness": 0.65},
        rec_text_embeddings=emb,
        rec_audio_scaled=aud,
        filter_config=MusicFilterConfig(vocal_mode="instrumental", instrumental_threshold=0.5),
    )
    assert m["filter_compliance"] == 1.0
    assert np.isclose(m["mae_valence"], 0.05, atol=1e-6)
    assert m["unique_artists"] == 2.0
    assert m["unique_genres"] == 2.0


def test_catalog_personalization_extremes():
    same = compute_catalog_metrics([["a", "b"], ["a", "b"], ["a", "b"]], candidate_pool_size=100)
    disjoint = compute_catalog_metrics([["a", "b"], ["c", "d"], ["e", "f"]], candidate_pool_size=100)
    assert same["personalization"] == 0.0
    assert disjoint["personalization"] == 1.0
    assert disjoint["unique_tracks_recommended"] == 6
