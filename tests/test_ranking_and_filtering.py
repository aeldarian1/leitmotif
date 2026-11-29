"""Unit tests for candidate filtering, hybrid MMR ranking, and explanation generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.explainer import build_track_explanation
from src.models.filtering import MusicFilterConfig, build_candidate_mask, is_children_book
from src.models.ranking import RankingConfig, compute_hybrid_scores, select_diverse_top_k


def _sample_spotify_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"track_id": "1", "artists": "Composer A", "track_name": "Dark Suite", "track_genre": "classical", "genres_list": ["classical"], "genres_text": "classical", "popularity": 50, "instrumentalness": 0.90, "speechiness": 0.04, "valence": 0.25, "energy": 0.55, "acousticness": 0.75},
            {"track_id": "2", "artists": "Composer A", "track_name": "Dark Suite II", "track_genre": "classical", "genres_list": ["classical"], "genres_text": "classical", "popularity": 48, "instrumentalness": 0.88, "speechiness": 0.04, "valence": 0.26, "energy": 0.56, "acousticness": 0.74},
            {"track_id": "3", "artists": "Synth B", "track_name": "Neon Rain", "track_genre": "ambient", "genres_list": ["ambient"], "genres_text": "ambient", "popularity": 42, "instrumentalness": 0.80, "speechiness": 0.03, "valence": 0.30, "energy": 0.50, "acousticness": 0.20},
            {"track_id": "4", "artists": "Band C", "track_name": "Bright Anthem", "track_genre": "rock", "genres_list": ["rock"], "genres_text": "rock", "popularity": 70, "instrumentalness": 0.02, "speechiness": 0.06, "valence": 0.80, "energy": 0.85, "acousticness": 0.05},
            {"track_id": "5", "artists": "Comic D", "track_name": "Standup Bit", "track_genre": "comedy", "genres_list": ["comedy"], "genres_text": "comedy", "popularity": 60, "instrumentalness": 0.00, "speechiness": 0.92, "valence": 0.60, "energy": 0.40, "acousticness": 0.50},
        ]
    )


def test_candidate_filter_modes_and_hygiene():
    df = _sample_spotify_df()

    mask_inst = build_candidate_mask(df, MusicFilterConfig(vocal_mode="instrumental"))
    assert list(df.loc[mask_inst, "track_id"]) == ["1", "2", "3"]

    mask_voc = build_candidate_mask(df, MusicFilterConfig(vocal_mode="vocal"))
    assert list(df.loc[mask_voc, "track_id"]) == ["4"]

    mask_all = build_candidate_mask(df, MusicFilterConfig(vocal_mode="all"))
    assert "5" not in set(df.loc[mask_all, "track_id"])  # comedy & speechiness > 0.66 excluded
    assert len(df.loc[mask_all]) == 4


def test_hybrid_scoring_and_artist_cap_with_mmr():
    rng = np.random.default_rng(7)
    n_cand = 6
    target_audio = np.zeros(6, dtype=np.float32)
    cand_audio = np.array(
        [
            [0.05, 0.05, 0.05, 0.0, 0.0, 0.0],   # closest to target (Artist A)
            [0.06, 0.06, 0.05, 0.0, 0.0, 0.0],   # near-duplicate (Artist A)
            [0.10, -0.05, 0.08, 0.0, 0.0, 0.0],  # strong match (Artist B)
            [0.20, 0.10, -0.10, 0.0, 0.0, 0.0],  # moderate match (Artist C)
            [2.50, 2.50, -2.00, 1.0, 1.0, 0.5],  # distant (Artist D)
            [3.00, -2.50, 2.00, -1.0, -1.0, 0.5],
        ],
        dtype=np.float32,
    )
    book_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    mood_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cand_text = np.array(
        [
            [0.95, 0.31, 0.0, 0.0],
            [0.95, 0.31, 0.0, 0.0],
            [0.90, 0.0, 0.43, 0.0],
            [0.85, 0.0, 0.0, 0.52],
            [0.10, 0.99, 0.0, 0.0],
            [0.05, 0.0, 0.99, 0.0],
        ],
        dtype=np.float32,
    )
    cand_pop = np.array([50, 50, 50, 50, 80, 80], dtype=np.float32)
    artists = np.array(["Artist A", "Artist A", "Artist B", "Artist C", "Artist D", "Artist E"])

    cfg = RankingConfig(use_mmr=True, max_per_artist=1)
    scores = compute_hybrid_scores(target_audio, book_emb, mood_emb, cand_audio, cand_text, cand_pop, cfg)
    selected = select_diverse_top_k(scores["final_score"], cand_text, cand_audio, artists, top_k=3, config=cfg)

    assert len(selected) == 3
    selected_artists = [artists[i] for i in selected]
    assert len(set(selected_artists)) == 3  # max_per_artist=1 enforced
    assert "Artist A" in selected_artists and "Artist B" in selected_artists
    _ = rng


def test_explanation_contains_grounded_details():
    row = _sample_spotify_df().iloc[0]
    exp = build_track_explanation(
        track_row=row,
        book_top_moods=["dark", "eerie", "gothic"],
        book_target_audio={"valence": 0.28, "energy": 0.55, "acousticness": 0.70},
        audio_score=0.91,
        semantic_score=0.84,
        muse_seeds_text="melancholy, eerie",
    )
    assert "dark, eerie, gothic" in exp
    assert "valence=0.25" in exp
    assert "instrumental" in exp
    assert "MuSe mood tags: melancholy, eerie" in exp


def test_contextual_children_book_detection():
    assert is_children_book("Classics, Childrens, Fantasy") is True
    assert is_children_book("Young Adult, Dystopia, Science Fiction") is False
    assert is_children_book("Horror, Gothic, Classics") is False
