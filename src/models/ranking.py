"""Hybrid z-score fusion and Maximal Marginal Relevance (MMR) diversification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import AUDIO_TARGET_FEATURES

# Empirical audio feature weights proportional to 5-fold CV Pearson r (Step 3)
# Order: [valence, energy, acousticness, danceability, loudness, tempo]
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
    """Hyperparameters controlling hybrid scoring and MMR diversification."""

    weight_audio: float = 0.48
    weight_semantic: float = 0.47
    weight_popularity: float = 0.05
    semantic_book_share: float = 0.70  # Direct book embedding vs. mood-projected embedding share
    audio_rbf_sigma: float = 1.10      # RBF kernel bandwidth in weighted z-score audio space
    use_mmr: bool = True
    mmr_lambda: float = 0.75           # Relevance (1.0) vs. diversity (0.0) trade-off
    mmr_pool_size: int = 250
    max_per_artist: int = 1
    use_dual_encoder: bool = True      # Use v3 PyTorch 256D Contrastive Dual-Encoder joint space
    dual_encoder_share: float = 0.50   # Weight of Dual-Encoder vs. direct BGE text inside semantic pillar

    def validate(self) -> None:
        total = self.weight_audio + self.weight_semantic + self.weight_popularity
        if total <= 0:
            raise ValueError("Sum of ranking weights must be positive.")
        if not (0.0 <= self.mmr_lambda <= 1.0):
            raise ValueError("mmr_lambda must be in [0, 1].")
        if self.max_per_artist < 1:
            raise ValueError("max_per_artist must be at least 1.")


def get_normalized_audio_weights(
    feature_names: tuple[str, ...] | list[str] = AUDIO_TARGET_FEATURES,
    custom_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Returns a normalized audio-feature weight vector summing to 1."""
    source = custom_weights or DEFAULT_CV_AUDIO_WEIGHTS
    raw = np.array([max(float(source.get(f, 0.1)), 0.0) for f in feature_names], dtype=np.float32)
    total = float(raw.sum())
    if total <= 0:
        return np.full(len(feature_names), 1.0 / len(feature_names), dtype=np.float32)
    return (raw / total).astype(np.float32)


def _tail_preserving_minmax(values: np.ndarray) -> np.ndarray:
    """Scales values into [0, 1] without clipping the upper tail (preserves top-rank resolution)."""
    if values.size == 0:
        return values.astype(np.float32)
    lo = float(np.percentile(values, 5.0))
    hi = float(np.max(values))
    if hi - lo < 1e-8:
        return np.full_like(values, 0.5, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _zscore(values: np.ndarray) -> np.ndarray:
    """Standardizes a signal for balanced cross-modal fusion without upper-tail saturation."""
    if values.size == 0:
        return values.astype(np.float32)
    mean = float(np.mean(values))
    std = max(float(np.std(values)), 1e-8)
    return ((values - mean) / std).astype(np.float32)


def _batched_dot(matrix: np.ndarray, vector: np.ndarray, chunk_size: int = 65_536) -> np.ndarray:
    """Memory-efficient float32 dot product supporting float16 embedding matrices."""
    n = len(matrix)
    vec32 = vector.astype(np.float32, copy=False)
    if matrix.dtype == np.float32 and n <= chunk_size:
        return (matrix @ vec32).astype(np.float32)
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = matrix[start:end].astype(np.float32, copy=False) @ vec32
    return out


def compute_hybrid_scores(
    target_audio_scaled: np.ndarray,
    book_embedding: np.ndarray,
    mood_embedding: np.ndarray,
    cand_audio_scaled: np.ndarray,
    cand_text_embeddings: np.ndarray | None,
    cand_popularity: np.ndarray,
    config: RankingConfig,
    audio_weights: np.ndarray | None = None,
    cand_pred_mood_embeddings: np.ndarray | None = None,
    precomputed_book_sim: np.ndarray | None = None,
    precomputed_emotion_sim: np.ndarray | None = None,
    precomputed_joint_sim: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Computes audio proximity, v3 Dual-Encoder joint alignment, semantic similarity, and fused hybrid scores."""
    config.validate()
    w = audio_weights if audio_weights is not None else get_normalized_audio_weights()

    # 1. Weighted RBF proximity in standardized audio space
    diff = cand_audio_scaled - target_audio_scaled[None, :]
    weighted_dist = np.sqrt(np.sum(w[None, :] * (diff ** 2), axis=1)).astype(np.float32)
    audio_sim = np.exp(-weighted_dist / max(config.audio_rbf_sigma, 1e-6)).astype(np.float32)

    # Weighted cosine similarity in target audio space (used for reporting & evaluation)
    sqrt_w = np.sqrt(w)
    t_w = target_audio_scaled * sqrt_w
    c_w = cand_audio_scaled * sqrt_w[None, :]
    t_norm = max(float(np.linalg.norm(t_w)), 1e-8)
    c_norms = np.clip(np.linalg.norm(c_w, axis=1), 1e-8, None)
    audio_cosine = ((c_w @ t_w) / (c_norms * t_norm)).astype(np.float32)

    # 2. Semantic + Bidirectional Emotional Alignment (supports zero-copy precomputed BLAS dot products)
    book_sim = (
        precomputed_book_sim
        if precomputed_book_sim is not None
        else _batched_dot(cand_text_embeddings, book_embedding)
    )
    if precomputed_emotion_sim is not None:
        semantic_raw = (0.62 * precomputed_emotion_sim + 0.38 * book_sim).astype(np.float32)
    elif cand_pred_mood_embeddings is not None:
        emotion_sim = _batched_dot(cand_pred_mood_embeddings, mood_embedding)
        semantic_raw = (0.62 * emotion_sim + 0.38 * book_sim).astype(np.float32)
    else:
        mood_sim = _batched_dot(cand_text_embeddings, mood_embedding)
        semantic_raw = (
            config.semantic_book_share * book_sim + (1.0 - config.semantic_book_share) * mood_sim
        ).astype(np.float32)

    # 3. Balanced z-score fusion (with v3 PyTorch Dual-Encoder isotropic joint space when enabled)
    audio_norm = _tail_preserving_minmax(audio_sim)
    popularity_norm = np.clip(cand_popularity.astype(np.float32) / 100.0, 0.0, 1.0)

    if config.use_dual_encoder and precomputed_joint_sim is not None:
        joint_sim = precomputed_joint_sim.astype(np.float32, copy=False)
        de_share = float(np.clip(config.dual_encoder_share, 0.0, 1.0))
        semantic_pillar_z = (
            de_share * _zscore(joint_sim) + (1.0 - de_share) * _zscore(book_sim)
        ).astype(np.float32)
        semantic_norm = _tail_preserving_minmax(semantic_pillar_z)
    else:
        joint_sim = (
            precomputed_joint_sim.astype(np.float32, copy=False)
            if precomputed_joint_sim is not None
            else semantic_raw
        )
        semantic_pillar_z = _zscore(semantic_raw)
        semantic_norm = _tail_preserving_minmax(semantic_raw)

    w_sum = config.weight_audio + config.weight_semantic + config.weight_popularity
    combined_z = (
        (config.weight_audio / w_sum) * _zscore(audio_sim)
        + (config.weight_semantic / w_sum) * semantic_pillar_z
        + (config.weight_popularity / w_sum) * _zscore(popularity_norm)
    ).astype(np.float32)
    final_score = _tail_preserving_minmax(combined_z)

    return {
        "audio_sim": audio_sim,
        "audio_cosine": audio_cosine,
        "semantic_raw": semantic_raw,
        "joint_sim": joint_sim,
        "audio_norm": audio_norm,
        "semantic_norm": semantic_norm,
        "popularity_norm": popularity_norm,
        "final_score": final_score,
    }


def _primary_artist(artists_str: str) -> str:
    """Extracts the primary artist name from a semicolon-delimited Spotify artist string."""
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
    """Selects Top-K candidates via MMR diversification and a per-artist cap."""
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

    # Pairwise similarity matrix inside the candidate pool (50% semantic + 50% audio)
    pool_scores = final_scores[pool_idx]
    pool_text = cand_text_embeddings[pool_idx].astype(np.float32, copy=False)
    pool_audio = cand_audio_scaled[pool_idx].astype(np.float32, copy=False)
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
