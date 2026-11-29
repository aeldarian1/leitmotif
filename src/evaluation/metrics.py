"""Kvantitativne metrike za evaluaciju međumodalnog sustava preporuke glazbe."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.models.filtering import MusicFilterConfig


def _primary_artist(artists_str: str) -> str:
    return str(artists_str).split(";")[0].strip().lower()


def compute_intra_list_diversity(embeddings: np.ndarray) -> float:
    """Računa Intra-List Diversity (ILD): prosječnu kosinusnu udaljenost parova unutar Top-K."""
    n = len(embeddings)
    if n < 2:
        return 0.0
    norms = np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8, None)
    unit = embeddings / norms
    sim_mat = np.clip(unit @ unit.T, -1.0, 1.0)
    upper_tri = sim_mat[np.triu_indices(n, k=1)]
    return float(np.mean(1.0 - upper_tri))


def evaluate_single_recommendation(
    recs_df: pd.DataFrame,
    target_audio_raw: Mapping[str, float],
    rec_text_embeddings: np.ndarray,
    rec_audio_scaled: np.ndarray,
    filter_config: MusicFilterConfig,
) -> dict[str, float]:
    """Izračunava skup metrika kvalitete za jednu Top-K preporuku."""
    k = len(recs_df)
    if k == 0:
        return {}

    # 1. Audio poravnanje prema ciljnom profilu knjige
    mean_audio_cosine = float(recs_df["audio_cosine"].mean())
    mean_audio_sim = float(recs_df["audio_sim"].mean())
    mae_valence = float(np.mean(np.abs(recs_df["valence"].to_numpy() - float(target_audio_raw["valence"]))))
    mae_energy = float(np.mean(np.abs(recs_df["energy"].to_numpy() - float(target_audio_raw["energy"]))))
    mae_acousticness = float(
        np.mean(np.abs(recs_df["acousticness"].to_numpy() - float(target_audio_raw["acousticness"])))
    )

    # 2. Semantičko poravnanje (Sentence-BERT kosinusna sličnost)
    mean_semantic_sim = float(recs_df["semantic_raw"].mean())

    # 3. Raznolikost preporuka (ILD, jedinstveni žanrovi i izvođači)
    ild_semantic = compute_intra_list_diversity(rec_text_embeddings)
    ild_audio = compute_intra_list_diversity(rec_audio_scaled)
    unique_genres = int(recs_df["track_genre"].nunique())
    unique_artists = len({_primary_artist(a) for a in recs_df["artists"].tolist()})

    # 4. Poštivanje korisničkog filtra (instrumentalna vs. vokalna)
    instr = recs_df["instrumentalness"].to_numpy(dtype=np.float32)
    if filter_config.vocal_mode == "instrumental":
        compliant = instr >= filter_config.instrumental_threshold
    elif filter_config.vocal_mode == "vocal":
        upper = (
            filter_config.vocal_max_instrumentalness
            if filter_config.vocal_max_instrumentalness is not None
            else filter_config.instrumental_threshold
        )
        compliant = instr < upper
    else:
        compliant = np.ones(k, dtype=bool)

    filter_compliance = float(np.mean(compliant))

    return {
        "audio_cosine": mean_audio_cosine,
        "audio_sim": mean_audio_sim,
        "semantic_sim": mean_semantic_sim,
        "mae_valence": mae_valence,
        "mae_energy": mae_energy,
        "mae_acousticness": mae_acousticness,
        "ild_semantic": ild_semantic,
        "ild_audio": ild_audio,
        "unique_genres": float(unique_genres),
        "unique_artists": float(unique_artists),
        "mean_popularity": float(recs_df["popularity"].mean()),
        "filter_compliance": filter_compliance,
    }


def compute_catalog_metrics(
    recommended_track_lists: Sequence[Sequence[str]],
    candidate_pool_size: int,
) -> dict[str, Any]:
    """Računa globalnu pokrivenost kataloga i međuknjižnu personalizaciju (1 - Jaccard)."""
    flat_ids = [tid for rec_list in recommended_track_lists for tid in rec_list]
    unique_ids = set(flat_ids)
    counts = Counter(flat_ids)

    # Prosječna međusobna različitost preporuka između različitih knjiga (Personalization = 1 - mean Jaccard)
    sets = [set(rec_list) for rec_list in recommended_track_lists if rec_list]
    jaccard_vals = []
    n_books = len(sets)
    for i in range(n_books):
        for j in range(i + 1, n_books):
            union = len(sets[i] | sets[j])
            if union > 0:
                jaccard_vals.append(len(sets[i] & sets[j]) / union)

    personalization = float(1.0 - np.mean(jaccard_vals)) if jaccard_vals else 0.0
    most_common_share = (counts.most_common(1)[0][1] / max(len(recommended_track_lists), 1)) if counts else 0.0

    return {
        "unique_tracks_recommended": int(len(unique_ids)),
        "catalog_coverage_pct": round(100.0 * len(unique_ids) / max(candidate_pool_size, 1), 3),
        "personalization": round(personalization, 4),
        "max_track_frequency_pct": round(100.0 * most_common_share, 2),
    }
