"""Hibridno bodovanje i MMR rangiranje s kontrolom raznolikosti izvođača i žanrova."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import AUDIO_TARGET_FEATURES

# Empirijske težine audio značajki proporcionalne Pearson r iz 5-fold CV (Korak 3)
# Redoslijed: [valence, energy, acousticness, danceability, loudness, tempo]
DEFAULT_CV_AUDIO_WEIGHTS: dict[str, float] = {
    "valence": 0.4935,
    "energy": 0.5625,
    "acousticness": 0.4854,
    "danceability": 0.3638,
    "loudness": 0.4451,
    "tempo": 0.0644,
}


@dataclass(frozen=True)
class RankingConfig:
    """Hiperparametri hibridnog bodovanja i MMR diverzifikacije."""

    weight_audio: float = 0.48
    weight_semantic: float = 0.47
    weight_popularity: float = 0.05
    semantic_book_share: float = 0.70  # Omjer direktnog book embeddinga vs. mood embeddinga
    audio_rbf_sigma: float = 1.10      # Širina RBF jezgre u ponderiranom z-score audio prostoru
    use_mmr: bool = True
    mmr_lambda: float = 0.75           # Balans relevantnosti (1.0) i raznolikosti (0.0)
    mmr_pool_size: int = 250
    max_per_artist: int = 1

    def validate(self) -> None:
        total = self.weight_audio + self.weight_semantic + self.weight_popularity
        if total <= 0:
            raise ValueError("Zbroj težina rangiranja mora biti pozitivan.")
        if not (0.0 <= self.mmr_lambda <= 1.0):
            raise ValueError("mmr_lambda mora biti u intervalu [0, 1].")
        if self.max_per_artist < 1:
            raise ValueError("max_per_artist mora biti barem 1.")


def get_normalized_audio_weights(
    feature_names: tuple[str, ...] | list[str] = AUDIO_TARGET_FEATURES,
    custom_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Vraća normalizirani vektor težina audio značajki čiji je zbroj 1."""
    source = custom_weights or DEFAULT_CV_AUDIO_WEIGHTS
    raw = np.array([max(float(source.get(f, 0.1)), 0.0) for f in feature_names], dtype=np.float32)
    total = float(raw.sum())
    if total <= 0:
        return np.full(len(feature_names), 1.0 / len(feature_names), dtype=np.float32)
    return (raw / total).astype(np.float32)


def _tail_preserving_minmax(values: np.ndarray) -> np.ndarray:
    """Skalira niz u [0, 1] bez rezanja gornjeg repa (čuva punu rezoluciju najboljih kandidata)."""
    if values.size == 0:
        return values.astype(np.float32)
    lo = float(np.percentile(values, 5.0))
    hi = float(np.max(values))
    if hi - lo < 1e-8:
        return np.full_like(values, 0.5, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _zscore(values: np.ndarray) -> np.ndarray:
    """Standardizira signal za pravedno spajanje bez gubitka razlučivosti na vrhu rang-liste."""
    if values.size == 0:
        return values.astype(np.float32)
    mean = float(np.mean(values))
    std = max(float(np.std(values)), 1e-8)
    return ((values - mean) / std).astype(np.float32)


def compute_hybrid_scores(
    target_audio_scaled: np.ndarray,
    book_embedding: np.ndarray,
    mood_embedding: np.ndarray,
    cand_audio_scaled: np.ndarray,
    cand_text_embeddings: np.ndarray,
    cand_popularity: np.ndarray,
    config: RankingConfig,
    audio_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Izračunava komponente sličnosti i konačni hibridni rezultat za sve kandidate.

    Returns:
        Rječnik nizova duljine N_candidates:
        - `audio_sim`: RBF sličnost u ponderiranom z-score audio prostoru (0, 1]
        - `audio_cosine`: Kosinusna sličnost u ponderiranom audio prostoru [-1, 1] (za evaluaciju)
        - `semantic_raw`: Sirova kosinusna sličnost (book + mood ↔ spotify text)
        - `audio_norm`, `semantic_norm`, `popularity_norm`: Uravnotežene komponente u [0, 1]
        - `final_score`: Ponderirani konačni rezultat
    """
    config.validate()
    w = audio_weights if audio_weights is not None else get_normalized_audio_weights()

    # 1. Audio bliskost (ponderirana RBF sličnost u z-score prostoru)
    diff = cand_audio_scaled - target_audio_scaled[None, :]
    weighted_dist = np.sqrt(np.sum(w[None, :] * (diff ** 2), axis=1)).astype(np.float32)
    audio_sim = np.exp(-weighted_dist / max(config.audio_rbf_sigma, 1e-6)).astype(np.float32)

    # Također računamo kosinusnu sličnost u ponderiranom audio prostoru (korisno za Korak 5)
    sqrt_w = np.sqrt(w)
    t_w = target_audio_scaled * sqrt_w
    c_w = cand_audio_scaled * sqrt_w[None, :]
    t_norm = max(float(np.linalg.norm(t_w)), 1e-8)
    c_norms = np.clip(np.linalg.norm(c_w, axis=1), 1e-8, None)
    audio_cosine = ((c_w @ t_w) / (c_norms * t_norm)).astype(np.float32)

    # 2. Semantička sličnost (izravni opis knjige + MuSe emocionalni vektor ↔ Spotify tekst/žanr/tagovi)
    book_sim = (cand_text_embeddings @ book_embedding).astype(np.float32)
    mood_sim = (cand_text_embeddings @ mood_embedding).astype(np.float32)
    semantic_raw = (
        config.semantic_book_share * book_sim + (1.0 - config.semantic_book_share) * mood_sim
    ).astype(np.float32)

    # 3. Uravnoteženo z-score spajanje (bez zasićenja vrha) + [0, 1] skale za prikaz
    audio_norm = _tail_preserving_minmax(audio_sim)
    semantic_norm = _tail_preserving_minmax(semantic_raw)
    popularity_norm = np.clip(cand_popularity.astype(np.float32) / 100.0, 0.0, 1.0)

    w_sum = config.weight_audio + config.weight_semantic + config.weight_popularity
    combined_z = (
        (config.weight_audio / w_sum) * _zscore(audio_sim)
        + (config.weight_semantic / w_sum) * _zscore(semantic_raw)
        + (config.weight_popularity / w_sum) * _zscore(popularity_norm)
    ).astype(np.float32)
    final_score = _tail_preserving_minmax(combined_z)

    return {
        "audio_sim": audio_sim,
        "audio_cosine": audio_cosine,
        "semantic_raw": semantic_raw,
        "audio_norm": audio_norm,
        "semantic_norm": semantic_norm,
        "popularity_norm": popularity_norm,
        "final_score": final_score,
    }


def _primary_artist(artists_str: str) -> str:
    """Izdvaja primarnog izvođača iz Spotify stringa (npr. 'Artist A;Artist B' -> 'artist a')."""
    if not artists_str:
        return ""
    return str(artists_str).split(";")[0].strip().lower()


def select_diverse_top_k(
    final_scores: np.ndarray,
    cand_text_embeddings: np.ndarray,
    cand_audio_scaled: np.ndarray,
    cand_artists: np.ndarray,
    top_k: int = 10,
    config: RankingConfig = RankingConfig(),
) -> np.ndarray:
    """Odabire top-K kandidata pomoću MMR diverzifikacije i ograničenja broja pjesama po izvođaču.

    Returns:
        Indeksi odabranih zapisa unutar filtriranog skupa kandidata (duljine <= top_k).
    """
    n_cand = len(final_scores)
    if n_cand == 0 or top_k <= 0:
        return np.array([], dtype=np.int64)

    pool_n = min(max(config.mmr_pool_size, top_k * 5), n_cand)
    if pool_n < n_cand:
        pool_idx = np.argpartition(-final_scores, kth=pool_n - 1)[:pool_n]
        pool_idx = pool_idx[np.argsort(-final_scores[pool_idx])]
    else:
        pool_idx = np.argsort(-final_scores)

    if not config.use_mmr:
        selected: list[int] = []
        artist_counts: dict[str, int] = {}
        for idx in pool_idx:
            art = _primary_artist(cand_artists[idx])
            if artist_counts.get(art, 0) >= config.max_per_artist:
                continue
            selected.append(int(idx))
            artist_counts[art] = artist_counts.get(art, 0) + 1
            if len(selected) >= top_k:
                break
        return np.array(selected, dtype=np.int64)

    # Priprema matrice sličnosti parova u poolu (50% semantička + 50% audio sličnost)
    pool_scores = final_scores[pool_idx]
    pool_text = cand_text_embeddings[pool_idx]
    pool_audio = cand_audio_scaled[pool_idx]
    pool_artists = [_primary_artist(cand_artists[i]) for i in pool_idx]

    text_sim_mat = np.clip(pool_text @ pool_text.T, 0.0, 1.0)
    audio_norm_vecs = pool_audio / np.clip(np.linalg.norm(pool_audio, axis=1, keepdims=True), 1e-8, None)
    audio_sim_mat = np.clip((audio_norm_vecs @ audio_norm_vecs.T + 1.0) * 0.5, 0.0, 1.0)
    item_sim_mat = 0.5 * text_sim_mat + 0.5 * audio_sim_mat

    selected_local: list[int] = []
    artist_counts = {}
    lam = config.mmr_lambda

    for _ in range(min(top_k, pool_n)):
        best_local = -1
        best_mmr = -np.inf
        for i in range(pool_n):
            if i in selected_local:
                continue
            art = pool_artists[i]
            if artist_counts.get(art, 0) >= config.max_per_artist:
                continue
            if not selected_local:
                mmr_val = float(pool_scores[i])
            else:
                max_sim = float(np.max(item_sim_mat[i, selected_local]))
                mmr_val = lam * float(pool_scores[i]) - (1.0 - lam) * max_sim
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_local = i

        if best_local == -1:
            break
        selected_local.append(best_local)
        art = pool_artists[best_local]
        artist_counts[art] = artist_counts.get(art, 0) + 1

    return pool_idx[np.array(selected_local, dtype=np.int64)]
