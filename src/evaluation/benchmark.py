"""Ablacijski benchmark (baseline vs. hibridni modeli) i kvalitativna studija slučaja."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import AUDIO_TARGET_FEATURES, RANDOM_STATE
from src.evaluation.metrics import compute_catalog_metrics, evaluate_single_recommendation
from src.features.audio_features import project_embeddings_to_mood_seeds
from src.models.filtering import MusicFilterConfig, VocalMode, build_candidate_mask
from src.models.ranking import RankingConfig, compute_hybrid_scores
from src.models.recommender import BookMusicRecommender

BENCHMARK_GENRES: list[str] = [
    "Fantasy",
    "Horror",
    "Romance",
    "Science Fiction",
    "Mystery",
    "Classics",
    "Historical Fiction",
    "Young Adult",
    "Nonfiction",
    "Philosophy",
]

QUALITATIVE_CASE_TITLES: list[str] = [
    "Dracula",
    "1984",
    "The Little Prince",
    "The Hobbit",
    "The Hunger Games",
    "Dune",
    "The Shining",
    "Pride and Prejudice",
]


def sample_stratified_books(
    books_df: pd.DataFrame,
    n_books: int = 100,
    random_state: int = RANDOM_STATE,
) -> list[int]:
    """Odabire stratificiran, raznolik uzorak poznatih knjiga kroz 10 glavnih žanrova."""
    rng = np.random.default_rng(random_state)
    per_genre = max(1, n_books // len(BENCHMARK_GENRES))
    selected: list[int] = []
    seen: set[int] = set()

    # Koristimo gornji dio popularnijih knjiga (numRatings >= 5000) radi realističnog benchmarka
    popular_mask = books_df["numRatings"].fillna(0) >= 5_000
    pool_df = books_df[popular_mask]

    for genre in BENCHMARK_GENRES:
        g_matches = pool_df[pool_df["genres_list"].map(lambda gl: genre in gl)]
        candidates = [int(idx) for idx in g_matches.index if int(idx) not in seen]
        if not candidates:
            continue
        take = min(per_genre, len(candidates))
        chosen = rng.choice(candidates, size=take, replace=False).tolist()
        selected.extend(chosen)
        seen.update(chosen)

    # Dopuna do točno n_books ako neki žanr ima manje kandidata
    if len(selected) < n_books:
        remaining = [int(idx) for idx in pool_df.index if int(idx) not in seen]
        need = min(n_books - len(selected), len(remaining))
        if need > 0:
            selected.extend(rng.choice(remaining, size=need, replace=False).tolist())

    return selected[:n_books]


def _evaluate_baseline_strategy(
    recommender: BookMusicRecommender,
    strategy: str,
    book_indices: list[int],
    top_k: int,
    filter_config: MusicFilterConfig,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Evaluira baseline strategiju ('random' ili 'popularity') na istom skupu knjiga."""
    rng = np.random.default_rng(random_state)
    cand_mask = build_candidate_mask(recommender.spotify_df, filter_config)
    cand_indices = np.flatnonzero(cand_mask)
    cand_audio = recommender.spotify_audio_scaled[cand_indices]
    cand_text = recommender.spotify_text_embeddings[cand_indices]
    cand_pred_mood = (
        recommender.spotify_pred_mood_embeddings[cand_indices]
        if recommender.spotify_pred_mood_embeddings is not None
        else None
    )
    cand_pop = recommender.spotify_df["popularity"].to_numpy(dtype=np.float32)[cand_indices]

    # Predračunati top-K indeksi za Popularity baseline
    pop_top_rel = np.argsort(-cand_pop)[:top_k]

    per_book_metrics: list[dict[str, float]] = []
    rec_id_lists: list[list[str]] = []
    r_cfg = RankingConfig(use_mmr=False)

    for b_idx in book_indices:
        prof = recommender.book_profiles_df.iloc[b_idx]
        book_emb = recommender.book_embeddings[b_idx].astype(np.float32, copy=False)
        mood_emb, _, _, _ = project_embeddings_to_mood_seeds(
            query_embeddings=book_emb[None, :],
            seed_embeddings=recommender.seed_embeddings,
            seed_profiles=recommender.seed_profiles_df,
            top_k=8,
            temperature=0.04,
            seed_sim_mean=recommender.mapper.seed_sim_mean,
            seed_sim_std=recommender.mapper.seed_sim_std,
        )
        target_audio_scaled = np.array(
            [float(prof[f"pred_scaled_{f}"]) for f in AUDIO_TARGET_FEATURES], dtype=np.float32
        )
        target_audio_raw = {f: float(prof[f"pred_{f}"]) for f in AUDIO_TARGET_FEATURES}

        if strategy == "random":
            sel_rel = rng.choice(len(cand_indices), size=min(top_k, len(cand_indices)), replace=False)
        elif strategy == "popularity":
            sel_rel = pop_top_rel
        else:
            raise ValueError(f"Nepoznata baseline strategija: {strategy}")

        sel_global = cand_indices[sel_rel]
        sel_joint_sim = (
            recommender.spotify_joint_embeddings[sel_global] @ recommender.book_joint_embeddings[b_idx]
            if (
                recommender.spotify_joint_embeddings is not None
                and recommender.book_joint_embeddings is not None
            )
            else None
        )
        sel_scores = compute_hybrid_scores(
            target_audio_scaled=target_audio_scaled,
            book_embedding=book_emb,
            mood_embedding=mood_emb[0],
            cand_audio_scaled=cand_audio[sel_rel],
            cand_text_embeddings=cand_text[sel_rel],
            cand_popularity=cand_pop[sel_rel],
            config=r_cfg,
            audio_weights=recommender.audio_weights,
            cand_pred_mood_embeddings=cand_pred_mood[sel_rel] if cand_pred_mood is not None else None,
            precomputed_joint_sim=sel_joint_sim,
        )

        recs = recommender.spotify_df.iloc[sel_global][
            [
                "track_id",
                "artists",
                "track_genre",
                "popularity",
                "instrumentalness",
                "valence",
                "energy",
                "acousticness",
            ]
        ].copy()
        recs["audio_sim"] = sel_scores["audio_sim"]
        recs["audio_cosine"] = sel_scores["audio_cosine"]
        recs["semantic_raw"] = sel_scores["semantic_raw"]
        recs["joint_sim"] = sel_scores["joint_sim"]

        m = evaluate_single_recommendation(
            recs_df=recs,
            target_audio_raw=target_audio_raw,
            rec_text_embeddings=cand_text[sel_rel].astype(np.float32, copy=False),
            rec_audio_scaled=cand_audio[sel_rel],
            filter_config=filter_config,
        )
        per_book_metrics.append(m)
        rec_id_lists.append(recs["track_id"].astype(str).tolist())

    agg = {k: round(float(np.mean([d[k] for d in per_book_metrics])), 4) for k in per_book_metrics[0]}
    agg.update(compute_catalog_metrics(rec_id_lists, candidate_pool_size=len(cand_indices)))
    return agg


def _evaluate_ranking_strategy(
    recommender: BookMusicRecommender,
    book_indices: list[int],
    top_k: int,
    filter_config: MusicFilterConfig,
    ranking_config: RankingConfig,
) -> dict[str, Any]:
    """Evaluira model preporuke s danom konfiguracijom rangiranja na uzorku knjiga."""
    track_id_to_idx = {
        tid: idx for idx, tid in enumerate(recommender.spotify_df["track_id"].astype(str).tolist())
    }
    per_book_metrics: list[dict[str, float]] = []
    rec_id_lists: list[list[str]] = []
    pool_size = 0

    for b_idx in book_indices:
        res = recommender.recommend_for_book_index(
            book_index=b_idx,
            top_k=top_k,
            filter_config=filter_config,
            ranking_config=ranking_config,
        )
        pool_size = res.candidate_pool_size
        rec_ids = res.recommendations["track_id"].astype(str).tolist()
        global_idx = [track_id_to_idx[tid] for tid in rec_ids]

        m = evaluate_single_recommendation(
            recs_df=res.recommendations,
            target_audio_raw=res.book_info["target_audio"],
            rec_text_embeddings=recommender.spotify_text_embeddings[global_idx].astype(np.float32, copy=False),
            rec_audio_scaled=recommender.spotify_audio_scaled[global_idx],
            filter_config=filter_config,
        )
        per_book_metrics.append(m)
        rec_id_lists.append(rec_ids)

    agg = {k: round(float(np.mean([d[k] for d in per_book_metrics])), 4) for k in per_book_metrics[0]}
    agg.update(compute_catalog_metrics(rec_id_lists, candidate_pool_size=pool_size))
    return agg


def run_ablation_benchmark(
    recommender: BookMusicRecommender,
    n_books: int = 100,
    top_k: int = 10,
    vocal_mode: VocalMode = "all",
) -> tuple[pd.DataFrame, list[int]]:
    """Pokreće ablacijsku usporedbu 6 strategija na istom stratificiranom uzorku knjiga."""
    book_indices = sample_stratified_books(recommender.books_df, n_books=n_books)
    f_cfg = MusicFilterConfig(vocal_mode=vocal_mode)

    strategies: list[tuple[str, str | RankingConfig]] = [
        ("Random (baseline)", "random"),
        ("Popularity (baseline)", "popularity"),
        (
            "Audio-only",
            RankingConfig(weight_audio=1.0, weight_semantic=0.0, weight_popularity=0.0, use_mmr=False, max_per_artist=10),
        ),
        (
            "Semantic-only",
            RankingConfig(weight_audio=0.0, weight_semantic=1.0, weight_popularity=0.0, use_mmr=False, max_per_artist=10),
        ),
        (
            "Hybrid v2 (no Dual-Enc)",
            RankingConfig(
                weight_audio=0.48,
                weight_semantic=0.47,
                weight_popularity=0.05,
                use_mmr=True,
                mmr_lambda=0.75,
                max_per_artist=1,
                use_dual_encoder=False,
            ),
        ),
        (
            "Hybrid (no MMR)",
            RankingConfig(weight_audio=0.48, weight_semantic=0.47, weight_popularity=0.05, use_mmr=False, max_per_artist=10),
        ),
        (
            "Hybrid + MMR (Leitmotif)",
            RankingConfig(weight_audio=0.48, weight_semantic=0.47, weight_popularity=0.05, use_mmr=True, mmr_lambda=0.75, max_per_artist=1),
        ),
    ]

    rows = []
    for name, spec in strategies:
        if isinstance(spec, str):
            metrics = _evaluate_baseline_strategy(
                recommender=recommender,
                strategy=spec,
                book_indices=book_indices,
                top_k=top_k,
                filter_config=f_cfg,
            )
        else:
            metrics = _evaluate_ranking_strategy(
                recommender=recommender,
                book_indices=book_indices,
                top_k=top_k,
                filter_config=f_cfg,
                ranking_config=spec,
            )
        rows.append({"strategy": name, **metrics})

    return pd.DataFrame(rows), book_indices


def run_vocal_mode_evaluation(
    recommender: BookMusicRecommender,
    book_indices: list[int],
    top_k: int = 10,
) -> pd.DataFrame:
    """Provjerava stabilnost i 100% poštivanje filtra našeg sustava kroz sva 3 načina (all/instrumental/vocal)."""
    r_cfg = RankingConfig()
    rows = []
    for mode in ("all", "instrumental", "vocal"):
        f_cfg = MusicFilterConfig(vocal_mode=mode)
        metrics = _evaluate_ranking_strategy(
            recommender=recommender,
            book_indices=book_indices,
            top_k=top_k,
            filter_config=f_cfg,
            ranking_config=r_cfg,
        )
        rows.append({"vocal_mode": mode, **metrics})
    return pd.DataFrame(rows)


def run_qualitative_case_studies(
    recommender: BookMusicRecommender,
    titles: list[str] = QUALITATIVE_CASE_TITLES,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Prikuplja kvalitativne studije slučaja na poznatim knjigama u instrumentalnom i vokalnom načinu."""
    cases = []
    for title in titles:
        idx = recommender.find_book_index(title)
        inst_res = recommender.recommend_for_book_index(idx, top_k=top_k, vocal_mode="instrumental")
        voc_res = recommender.recommend_for_book_index(idx, top_k=top_k, vocal_mode="vocal")
        cases.append(
            {
                "book_info": inst_res.book_info,
                "instrumental_mean_valence": round(float(inst_res.recommendations["valence"].mean()), 3),
                "instrumental_mean_energy": round(float(inst_res.recommendations["energy"].mean()), 3),
                "instrumental_mean_acousticness": round(float(inst_res.recommendations["acousticness"].mean()), 3),
                "instrumental_top": inst_res.recommendations[
                    ["rank", "track_name", "artists", "track_genre", "instrumentalness", "valence", "energy", "acousticness", "final_score", "explanation"]
                ].to_dict(orient="records"),
                "vocal_top": voc_res.recommendations[
                    ["rank", "track_name", "artists", "track_genre", "instrumentalness", "valence", "energy", "acousticness", "final_score", "explanation"]
                ].to_dict(orient="records"),
            }
        )
    return cases
