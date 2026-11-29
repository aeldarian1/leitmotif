"""Skaliranje Spotify audio značajki i međumodalno mapiranje tekst → emocije/audio profil."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from src.config import AUDIO_TARGET_FEATURES, RANDOM_STATE, VAD_COLUMNS


def build_mood_seed_profiles(
    muse_df: pd.DataFrame,
    bridge_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Računa empirijski prosječni VAD profil (i audio profil kad postoji) za svaki MuSe seed tag."""
    exploded = muse_df[["seeds_list", *VAD_COLUMNS]].explode("seeds_list").rename(columns={"seeds_list": "seed"})
    exploded["seed"] = exploded["seed"].astype(str).str.strip()
    exploded = exploded[exploded["seed"] != ""]

    seed_vad = (
        exploded.groupby("seed", as_index=False)
        .agg(
            muse_count=("valence_tags", "size"),
            valence_tags=("valence_tags", "mean"),
            arousal_tags=("arousal_tags", "mean"),
            dominance_tags=("dominance_tags", "mean"),
        )
        .sort_values("seed")
        .reset_index(drop=True)
    )

    if bridge_df is not None and not bridge_df.empty:
        b_exp = (
            bridge_df[["seeds_list", *AUDIO_TARGET_FEATURES]]
            .explode("seeds_list")
            .rename(columns={"seeds_list": "seed"})
        )
        b_exp["seed"] = b_exp["seed"].astype(str).str.strip()
        seed_audio = b_exp.groupby("seed", as_index=False).agg(
            bridge_count=("valence", "size"),
            **{f"audio_{col}": (col, "mean") for col in AUDIO_TARGET_FEATURES},
        )
        seed_vad = seed_vad.merge(seed_audio, on="seed", how="left")
        seed_vad["bridge_count"] = seed_vad["bridge_count"].fillna(0).astype(int)

    return seed_vad


def fit_seed_calibration(
    corpus_embeddings: np.ndarray,
    seed_embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Računa srednju vrijednost i standardnu devijaciju sličnosti za svaki MuSe tag na korpusu knjiga.

    Z-score kalibracija uklanja efekt čvorišta (hubness) u kosinusnoj sličnosti, tj. sprječava
    da općeniti književni pridjevi (npr. 'brooding') dominiraju nad specifičnim emocijama knjige.
    """
    sims = corpus_embeddings @ seed_embeddings.T
    mean = sims.mean(axis=0).astype(np.float32)
    std = np.clip(sims.std(axis=0), 1e-6, None).astype(np.float32)
    return mean, std


def project_embeddings_to_mood_seeds(
    query_embeddings: np.ndarray,
    seed_embeddings: np.ndarray,
    seed_profiles: pd.DataFrame,
    top_k: int = 8,
    temperature: float = 0.04,
    seed_sim_mean: np.ndarray | None = None,
    seed_sim_std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[list[str]], list[list[float]]]:
    """Projicira semantičke embeddinge na prostor 276 MuSe emocionalnih tagova.

    Ako je zadan `seed_sim_mean`, primjenjuje se centriranje po srednjoj vrijednosti
    (CSLS-stil uklanjanja efekta čvorišta bez prenapuhavanja rijetkih leksičkih podudaranja).

    Returns:
        mood_embeddings: L2-normalizirana matrica (N, D) projicirana u prostor emocionalnih tagova.
        predicted_vad: Predviđene vrijednosti (N, 3) za [valence_tags, arousal_tags, dominance_tags].
        top_seeds: Lista top-K emocionalnih tagova za svaki zapis.
        top_weights: Softmax težine pripadajućih top-K tagova.
    """
    sims = query_embeddings @ seed_embeddings.T  # (N, num_seeds)
    if seed_sim_mean is not None:
        scores = sims - seed_sim_mean[None, :]
    else:
        scores = sims

    n_queries = scores.shape[0]
    k = min(top_k, scores.shape[1])

    # Top-k indeksi po retku (brzo putem argpartition + sort)
    part_idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    row_arange = np.arange(n_queries)[:, None]
    part_scores = scores[row_arange, part_idx]
    order = np.argsort(-part_scores, axis=1)
    top_idx = part_idx[row_arange, order]
    top_scores = part_scores[row_arange, order]

    # Temperaturno skalirani softmax nad top-k vrijednostima
    scaled = (top_scores - top_scores[:, :1]) / max(temperature, 1e-6)
    exp_s = np.exp(scaled)
    weights = exp_s / np.sum(exp_s, axis=1, keepdims=True)  # (N, k)

    # Softmax-ponderirani VAD profil
    seed_vad_matrix = seed_profiles[VAD_COLUMNS].to_numpy(dtype=np.float32)  # (S, 3)
    selected_vad = seed_vad_matrix[top_idx]  # (N, k, 3)
    predicted_vad = np.einsum("nk,nkd->nd", weights, selected_vad).astype(np.float32)

    # Softmax-ponderirani semantički vektor emocionalnih tagova (L2-normaliziran)
    selected_emb = seed_embeddings[top_idx]  # (N, k, D)
    mood_emb = np.einsum("nk,nkd->nd", weights, selected_emb).astype(np.float32)
    norms = np.linalg.norm(mood_emb, axis=1, keepdims=True)
    mood_emb = mood_emb / np.clip(norms, 1e-8, None)

    seed_names = seed_profiles["seed"].to_numpy()
    top_seeds = [seed_names[row].tolist() for row in top_idx]
    top_weights = [np.round(row, 4).tolist() for row in weights]

    return mood_emb, predicted_vad, top_seeds, top_weights


@dataclass
class CrossModalAudioMapper:
    """Međumodalni model koji mapira semantički + VAD profil u standardizirani Spotify audio prostor."""

    audio_scaler: StandardScaler
    vad_scaler: StandardScaler
    ridge_model: RidgeCV
    knn_model: KNeighborsRegressor
    blend_alpha: float = 0.7  # Težina Ridge modela (1 - blend_alpha za k-NN)
    seed_sim_mean: np.ndarray | None = None
    seed_sim_std: np.ndarray | None = None
    audio_features: tuple[str, ...] = tuple(AUDIO_TARGET_FEATURES)
    vad_features: tuple[str, ...] = tuple(VAD_COLUMNS)

    def _build_features(self, text_embeddings: np.ndarray, vad_values: np.ndarray) -> np.ndarray:
        vad_scaled = self.vad_scaler.transform(vad_values)
        return np.hstack([text_embeddings, vad_scaled]).astype(np.float32)

    def predict_scaled(self, text_embeddings: np.ndarray, vad_values: np.ndarray) -> np.ndarray:
        """Predviđa ciljne audio značajke u standardiziranom (z-score) prostoru."""
        x = self._build_features(text_embeddings, vad_values)
        pred_ridge = self.ridge_model.predict(x)
        pred_knn = self.knn_model.predict(x)
        return (self.blend_alpha * pred_ridge + (1.0 - self.blend_alpha) * pred_knn).astype(np.float32)

    def predict_raw(self, text_embeddings: np.ndarray, vad_values: np.ndarray) -> np.ndarray:
        """Predviđa ciljne audio značajke u izvornim Spotify jedinicama."""
        pred_scaled = self.predict_scaled(text_embeddings, vad_values)
        pred_raw = self.audio_scaler.inverse_transform(pred_scaled)
        # Ograničavanje značajki u fizikalno valjane granice
        col_idx = {name: i for i, name in enumerate(self.audio_features)}
        for bounded in ("valence", "energy", "acousticness", "danceability"):
            if bounded in col_idx:
                pred_raw[:, col_idx[bounded]] = np.clip(pred_raw[:, col_idx[bounded]], 0.0, 1.0)
        if "tempo" in col_idx:
            pred_raw[:, col_idx["tempo"]] = np.clip(pred_raw[:, col_idx["tempo"]], 40.0, 220.0)
        if "loudness" in col_idx:
            pred_raw[:, col_idx["loudness"]] = np.clip(pred_raw[:, col_idx["loudness"]], -40.0, 0.0)
        return pred_raw.astype(np.float32)

    def save(self, path: str | Any) -> None:
        """Sprema trenirani mapper i skalere na disk."""
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Any) -> "CrossModalAudioMapper":
        """Učitava spremljeni mapper s diska."""
        return joblib.load(path)


def _evaluate_predictions(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    audio_scaler: StandardScaler,
    feature_names: list[str],
) -> dict[str, Any]:
    """Računa R², MAE (u izvornim jedinicama) i Pearson r po svakoj audio značajci."""
    y_true_raw = audio_scaler.inverse_transform(y_true_scaled)
    y_pred_raw = audio_scaler.inverse_transform(y_pred_scaled)

    per_feature: dict[str, dict[str, float]] = {}
    r2_list, r_list = [], []
    for i, feat in enumerate(feature_names):
        r2 = float(r2_score(y_true_scaled[:, i], y_pred_scaled[:, i]))
        mae = float(mean_absolute_error(y_true_raw[:, i], y_pred_raw[:, i]))
        corr, _ = pearsonr(y_true_scaled[:, i], y_pred_scaled[:, i])
        corr = float(0.0 if np.isnan(corr) else corr)
        per_feature[feat] = {
            "r2": round(r2, 4),
            "pearson_r": round(corr, 4),
            "mae_raw": round(mae, 4),
        }
        r2_list.append(r2)
        r_list.append(corr)

    return {
        "macro_r2": round(float(np.mean(r2_list)), 4),
        "macro_pearson_r": round(float(np.mean(r_list)), 4),
        "per_feature": per_feature,
    }


def train_and_validate_crossmodal_mapper(
    spotify_df: pd.DataFrame,
    bridge_df: pd.DataFrame,
    bridge_text_embeddings: np.ndarray,
    n_splits: int = 5,
    knn_neighbors: int = 25,
) -> tuple[CrossModalAudioMapper, np.ndarray, dict[str, Any]]:
    """Trenira i 5-strukom kros-validacijom uspoređuje Ridge, k-NN i hibridni model.

    Returns:
        mapper: Trenirani `CrossModalAudioMapper` na svim zapisima Spotify–MuSe mosta.
        spotify_audio_scaled: Standardizirana matrica (N_spotify, 6) za cijeli Spotify katalog.
        cv_report: Kros-validacijski izvještaj (R², Pearson r, MAE) za sva 3 modela.
    """
    # 1. Fit audio skalera na cijelom očišćenom Spotify katalogu
    audio_scaler = StandardScaler()
    spotify_audio_scaled = audio_scaler.fit_transform(
        spotify_df[AUDIO_TARGET_FEATURES].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    # 2. Priprema X (embedding + VAD) i y (skalirane audio značajke) na mostu
    y_bridge_scaled = audio_scaler.transform(
        bridge_df[AUDIO_TARGET_FEATURES].to_numpy(dtype=np.float32)
    ).astype(np.float32)
    vad_bridge = bridge_df[VAD_COLUMNS].to_numpy(dtype=np.float32)

    alphas = np.logspace(0, 4, 25)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    oof_ridge = np.zeros_like(y_bridge_scaled)
    oof_knn = np.zeros_like(y_bridge_scaled)

    for train_idx, val_idx in kf.split(bridge_text_embeddings):
        fold_vad_scaler = StandardScaler()
        vad_tr = fold_vad_scaler.fit_transform(vad_bridge[train_idx])
        vad_va = fold_vad_scaler.transform(vad_bridge[val_idx])

        x_tr = np.hstack([bridge_text_embeddings[train_idx], vad_tr]).astype(np.float32)
        x_va = np.hstack([bridge_text_embeddings[val_idx], vad_va]).astype(np.float32)
        y_tr = y_bridge_scaled[train_idx]

        ridge = RidgeCV(alphas=alphas)
        ridge.fit(x_tr, y_tr)
        oof_ridge[val_idx] = ridge.predict(x_va)

        knn = KNeighborsRegressor(n_neighbors=knn_neighbors, metric="cosine", weights="distance")
        knn.fit(x_tr, y_tr)
        oof_knn[val_idx] = knn.predict(x_va)

    # Odabir najboljeg blend koeficijenta (alpha) na OOF predikcijama
    best_alpha = 0.7
    best_r2 = -np.inf
    for candidate_alpha in (0.0, 0.25, 0.5, 0.7, 0.85, 1.0):
        oof_blend = candidate_alpha * oof_ridge + (1.0 - candidate_alpha) * oof_knn
        score = float(np.mean([r2_score(y_bridge_scaled[:, i], oof_blend[:, i]) for i in range(y_bridge_scaled.shape[1])]))
        if score > best_r2:
            best_r2 = score
            best_alpha = candidate_alpha

    oof_hybrid = best_alpha * oof_ridge + (1.0 - best_alpha) * oof_knn

    cv_report = {
        "n_bridge_samples": int(len(bridge_df)),
        "n_splits": int(n_splits),
        "selected_blend_alpha_ridge": float(best_alpha),
        "models": {
            "ridge_cv": _evaluate_predictions(y_bridge_scaled, oof_ridge, audio_scaler, AUDIO_TARGET_FEATURES),
            "knn_cosine": _evaluate_predictions(y_bridge_scaled, oof_knn, audio_scaler, AUDIO_TARGET_FEATURES),
            "hybrid_ridge_knn": _evaluate_predictions(y_bridge_scaled, oof_hybrid, audio_scaler, AUDIO_TARGET_FEATURES),
        },
    }

    # 3. Finalni fit na cijelom Spotify–MuSe mostu
    final_vad_scaler = StandardScaler()
    vad_all_scaled = final_vad_scaler.fit_transform(vad_bridge)
    x_all = np.hstack([bridge_text_embeddings, vad_all_scaled]).astype(np.float32)

    final_ridge = RidgeCV(alphas=alphas)
    final_ridge.fit(x_all, y_bridge_scaled)

    final_knn = KNeighborsRegressor(n_neighbors=knn_neighbors, metric="cosine", weights="distance")
    final_knn.fit(x_all, y_bridge_scaled)

    mapper = CrossModalAudioMapper(
        audio_scaler=audio_scaler,
        vad_scaler=final_vad_scaler,
        ridge_model=final_ridge,
        knn_model=final_knn,
        blend_alpha=best_alpha,
    )
    return mapper, spotify_audio_scaled, cv_report
