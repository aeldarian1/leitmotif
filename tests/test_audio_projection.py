"""Unit tests for MuSe mood-seed profiles and mean-centered projection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.audio_features import (
    build_mood_seed_profiles,
    fit_seed_calibration,
    project_embeddings_to_mood_seeds,
)


def test_mood_seed_profiles_and_calibrated_projection():
    muse_df = pd.DataFrame(
        [
            {"seeds_list": ["dark", "eerie"], "valence_tags": 2.5, "arousal_tags": 5.5, "dominance_tags": 4.0},
            {"seeds_list": ["peaceful"], "valence_tags": 7.5, "arousal_tags": 2.5, "dominance_tags": 6.5},
        ]
    )
    profiles = build_mood_seed_profiles(muse_df)
    assert list(profiles["seed"]) == ["dark", "eerie", "peaceful"]

    seed_emb = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    corpus_emb = np.array(
        [
            [0.95, 0.31, 0.0],
            [0.10, 0.10, 0.99],
        ],
        dtype=np.float32,
    )
    mean, std = fit_seed_calibration(corpus_emb, seed_emb)
    mood_emb, pred_vad, top_seeds, top_weights = project_embeddings_to_mood_seeds(
        query_embeddings=corpus_emb,
        seed_embeddings=seed_emb,
        seed_profiles=profiles,
        top_k=2,
        temperature=0.05,
        seed_sim_mean=mean,
        seed_sim_std=std,
    )
    assert mood_emb.shape == (2, 3)
    assert pred_vad.shape == (2, 3)
    assert top_seeds[0][0] in ("dark", "eerie")
    assert top_seeds[1][0] == "peaceful"
    assert np.isclose(sum(top_weights[0]), 1.0, atol=1e-3)
