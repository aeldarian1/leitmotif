"""Audio feature scaling, MuSe mood projection, and bidirectional cross-modal mapping (v2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack as sparse_hstack
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    AUDIO_TARGET_FEATURES,
    EXCLUDED_BOOK_MOOD_SEEDS,
    RANDOM_STATE,
    SPOTIFY_AUDIO_FEATURES,
    VAD_COLUMNS,
)


def build_mood_seed_profiles(
    muse_df: pd.DataFrame,
    bridge_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Computes empirical mean VAD (and audio profile when bridged) for every MuSe mood seed."""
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
    seed_vad["use_for_book_projection"] = ~seed_vad["seed"].str.lower().isin(EXCLUDED_BOOK_MOOD_SEEDS)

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
    """Computes corpus-level mean and std cosine similarity per MuSe seed to remove hubness."""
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
    allowed_seed_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[list[str]], list[list[float]]]:
    """Projects semantic embeddings onto MuSe emotional seeds using mean-centered hubness removal."""
    _ = seed_sim_std
    sims = query_embeddings @ seed_embeddings.T  # (N, num_seeds)
    if seed_sim_mean is not None:
        scores = sims - seed_sim_mean[None, :]
    else:
        scores = sims.copy()

    # Mask out non-emotional/lexical-trap seeds if requested or flagged in seed_profiles
    if allowed_seed_mask is None and "use_for_book_projection" in seed_profiles.columns:
        allowed_seed_mask = seed_profiles["use_for_book_projection"].to_numpy(dtype=bool)
    if allowed_seed_mask is not None and np.any(allowed_seed_mask):
        scores = scores.copy()
        scores[:, ~allowed_seed_mask] = -1e9

    n_queries = scores.shape[0]
    k = min(top_k, int(np.sum(allowed_seed_mask)) if allowed_seed_mask is not None else scores.shape[1])

    part_idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    row_arange = np.arange(n_queries)[:, None]
    part_scores = scores[row_arange, part_idx]
    order = np.argsort(-part_scores, axis=1)
    top_idx = part_idx[row_arange, order]
    top_scores = part_scores[row_arange, order]

    scaled = (top_scores - top_scores[:, :1]) / max(temperature, 1e-6)
    exp_s = np.exp(scaled)
    weights = exp_s / np.sum(exp_s, axis=1, keepdims=True)

    seed_vad_matrix = seed_profiles[VAD_COLUMNS].to_numpy(dtype=np.float32)
    selected_vad = seed_vad_matrix[top_idx]
    predicted_vad = np.einsum("nk,nkd->nd", weights, selected_vad).astype(np.float32)

    selected_emb = seed_embeddings[top_idx]
    mood_emb = np.einsum("nk,nkd->nd", weights, selected_emb).astype(np.float32)
    norms = np.linalg.norm(mood_emb, axis=1, keepdims=True)
    mood_emb = mood_emb / np.clip(norms, 1e-8, None)

    seed_names = seed_profiles["seed"].to_numpy()
    top_seeds = [seed_names[row].tolist() for row in top_idx]
    top_weights = [np.round(row, 4).tolist() for row in weights]

    return mood_emb, predicted_vad, top_seeds, top_weights


@dataclass
class CrossModalAudioMapper:
    """Cross-modal ensemble mapping semantic mood + VAD -> standardized Spotify audio space."""

    audio_scaler: StandardScaler
    vad_scaler: StandardScaler
    ridge_model: RidgeCV
    knn_model: KNeighborsRegressor
    mlp_model: MLPRegressor | None = None
    blend_weights: tuple[float, float, float] = (0.7, 0.0, 0.3)  # (ridge, mlp, knn)
    blend_alpha: float = 0.7  # Legacy compatibility
    seed_sim_mean: np.ndarray | None = None
    seed_sim_std: np.ndarray | None = None
    feature_cv_weights: dict[str, float] = field(default_factory=dict)
    audio_features: tuple[str, ...] = tuple(AUDIO_TARGET_FEATURES)
    vad_features: tuple[str, ...] = tuple(VAD_COLUMNS)

    def _build_features(self, text_embeddings: np.ndarray, vad_values: np.ndarray) -> np.ndarray:
        vad_scaled = self.vad_scaler.transform(vad_values)
        return np.hstack([text_embeddings, vad_scaled]).astype(np.float32)

    def predict_scaled(self, text_embeddings: np.ndarray, vad_values: np.ndarray) -> np.ndarray:
        """Predicts target audio features in standardized (z-score) space."""
        x = self._build_features(text_embeddings, vad_values)
        w_r, w_m, w_k = self.blend_weights
        pred = np.zeros((len(x), len(self.audio_features)), dtype=np.float32)
        if w_r > 0:
            pred += w_r * self.ridge_model.predict(x).astype(np.float32)
        if w_m > 0 and self.mlp_model is not None:
            pred += w_m * self.mlp_model.predict(x).astype(np.float32)
        if w_k > 0:
            pred += w_k * self.knn_model.predict(x).astype(np.float32)
        return pred

    def predict_raw(self, text_embeddings: np.ndarray, vad_values: np.ndarray) -> np.ndarray:
        """Predicts target audio features in original Spotify units."""
        pred_scaled = self.predict_scaled(text_embeddings, vad_values)
        pred_raw = self.audio_scaler.inverse_transform(pred_scaled)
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
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Any) -> "CrossModalAudioMapper":
        return joblib.load(path)


def _evaluate_predictions(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    audio_scaler: StandardScaler,
    feature_names: list[str],
) -> dict[str, Any]:
    """Computes R², raw MAE, and Pearson r per audio feature."""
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
    knn_neighbors: int = 30,
) -> tuple[CrossModalAudioMapper, np.ndarray, dict[str, Any]]:
    """Trains and 5-fold cross-validates RidgeCV, MLPRegressor, cosine k-NN, and optimal ensemble."""
    audio_scaler = StandardScaler()
    spotify_audio_scaled = audio_scaler.fit_transform(
        spotify_df[AUDIO_TARGET_FEATURES].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    y_bridge_scaled = audio_scaler.transform(
        bridge_df[AUDIO_TARGET_FEATURES].to_numpy(dtype=np.float32)
    ).astype(np.float32)
    vad_bridge = bridge_df[VAD_COLUMNS].to_numpy(dtype=np.float32)

    alphas = np.logspace(0, 4, 25)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    oof_ridge = np.zeros_like(y_bridge_scaled)
    oof_mlp = np.zeros_like(y_bridge_scaled)
    oof_knn = np.zeros_like(y_bridge_scaled)

    for fold_i, (train_idx, val_idx) in enumerate(kf.split(bridge_text_embeddings)):
        fold_vad_scaler = StandardScaler()
        vad_tr = fold_vad_scaler.fit_transform(vad_bridge[train_idx])
        vad_va = fold_vad_scaler.transform(vad_bridge[val_idx])

        x_tr = np.hstack([bridge_text_embeddings[train_idx], vad_tr]).astype(np.float32)
        x_va = np.hstack([bridge_text_embeddings[val_idx], vad_va]).astype(np.float32)
        y_tr = y_bridge_scaled[train_idx]

        ridge = RidgeCV(alphas=alphas)
        ridge.fit(x_tr, y_tr)
        oof_ridge[val_idx] = ridge.predict(x_va)

        mlp = MLPRegressor(
            hidden_layer_sizes=(256, 64),
            activation="relu",
            alpha=1.5,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=60,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=6,
            random_state=RANDOM_STATE + fold_i,
        )
        mlp.fit(x_tr, y_tr)
        oof_mlp[val_idx] = mlp.predict(x_va)

        knn = KNeighborsRegressor(n_neighbors=knn_neighbors, metric="cosine", weights="distance", n_jobs=-1)
        knn.fit(x_tr, y_tr)
        oof_knn[val_idx] = knn.predict(x_va)

    # Grid-search optimal simplex ensemble weights on OOF predictions
    best_weights = (0.5, 0.5, 0.0)
    best_r2 = -np.inf
    for wr in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
        for wm in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            wk = round(1.0 - wr - wm, 4)
            if wk < -1e-6 or wk > 1.0 + 1e-6:
                continue
            wk = max(0.0, wk)
            oof_blend = wr * oof_ridge + wm * oof_mlp + wk * oof_knn
            score = float(
                np.mean([r2_score(y_bridge_scaled[:, i], oof_blend[:, i]) for i in range(y_bridge_scaled.shape[1])])
            )
            if score > best_r2:
                best_r2 = score
                best_weights = (wr, wm, wk)

    wr, wm, wk = best_weights
    oof_hybrid = wr * oof_ridge + wm * oof_mlp + wk * oof_knn
    hybrid_eval = _evaluate_predictions(y_bridge_scaled, oof_hybrid, audio_scaler, AUDIO_TARGET_FEATURES)

    cv_report = {
        "n_bridge_samples": int(len(bridge_df)),
        "n_splits": int(n_splits),
        "selected_blend_weights": {"ridge": wr, "mlp": wm, "knn": wk},
        "models": {
            "ridge_cv": _evaluate_predictions(y_bridge_scaled, oof_ridge, audio_scaler, AUDIO_TARGET_FEATURES),
            "mlp_regressor": _evaluate_predictions(y_bridge_scaled, oof_mlp, audio_scaler, AUDIO_TARGET_FEATURES),
            "knn_cosine": _evaluate_predictions(y_bridge_scaled, oof_knn, audio_scaler, AUDIO_TARGET_FEATURES),
            "hybrid_ensemble": hybrid_eval,
        },
    }

    # Final fit on full Spotify–MuSe bridge
    final_vad_scaler = StandardScaler()
    vad_all_scaled = final_vad_scaler.fit_transform(vad_bridge)
    x_all = np.hstack([bridge_text_embeddings, vad_all_scaled]).astype(np.float32)

    final_ridge = RidgeCV(alphas=alphas)
    final_ridge.fit(x_all, y_bridge_scaled)

    final_mlp = MLPRegressor(
        hidden_layer_sizes=(256, 64),
        activation="relu",
        alpha=1.5,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=70,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=6,
        random_state=RANDOM_STATE,
    )
    final_mlp.fit(x_all, y_bridge_scaled)

    final_knn = KNeighborsRegressor(n_neighbors=knn_neighbors, metric="cosine", weights="distance", n_jobs=-1)
    final_knn.fit(x_all, y_bridge_scaled)

    cv_feature_weights = {
        feat: max(float(metrics["pearson_r"]), 0.01)
        for feat, metrics in hybrid_eval["per_feature"].items()
    }

    mapper = CrossModalAudioMapper(
        audio_scaler=audio_scaler,
        vad_scaler=final_vad_scaler,
        ridge_model=final_ridge,
        mlp_model=final_mlp,
        knn_model=final_knn,
        blend_weights=best_weights,
        blend_alpha=wr,
        feature_cv_weights=cv_feature_weights,
    )
    return mapper, spotify_audio_scaled, cv_report


def evaluate_audio_predictions(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    audio_scaler: StandardScaler,
    feature_names: list[str],
) -> dict[str, Any]:
    """Public helper computing R², raw MAE, and Pearson r per audio feature."""
    return _evaluate_predictions(y_true_scaled, y_pred_scaled, audio_scaler, feature_names)


def train_and_predict_track_mood_embeddings(
    spotify_df: pd.DataFrame,
    bridge_df: pd.DataFrame,
    bridge_mood_embeddings: np.ndarray,
    n_splits: int = 5,
    return_oof: bool = False,
) -> tuple[np.ndarray, dict[str, float]] | tuple[np.ndarray, dict[str, float], np.ndarray]:
    """Trains a reverse mapper (Spotify audio features + genre -> MuSe mood embedding).

    Places every Spotify track in the same semantic emotional space as books based purely
    on its acoustic properties and genre, eliminating title-word pun bias.
    """
    audio_scaler = StandardScaler()
    genre_encoder = OneHotEncoder(handle_unknown="ignore")

    x_bridge_audio = audio_scaler.fit_transform(
        bridge_df[SPOTIFY_AUDIO_FEATURES].to_numpy(dtype=np.float32)
    )
    x_bridge_genre = genre_encoder.fit_transform(bridge_df[["track_genre"]].fillna("unknown"))
    x_bridge = sparse_hstack([x_bridge_audio, x_bridge_genre]).tocsr()

    # 5-fold CV cosine alignment check
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof_pred = np.zeros_like(bridge_mood_embeddings, dtype=np.float32)
    alphas = np.logspace(1, 4, 15)

    for tr_idx, va_idx in kf.split(x_bridge):
        model = RidgeCV(alphas=alphas)
        model.fit(x_bridge[tr_idx], bridge_mood_embeddings[tr_idx])
        pred = model.predict(x_bridge[va_idx]).astype(np.float32)
        pred /= np.clip(np.linalg.norm(pred, axis=1, keepdims=True), 1e-8, None)
        oof_pred[va_idx] = pred

    cv_cosines = np.sum(oof_pred * bridge_mood_embeddings, axis=1)
    # Compare against shuffled baseline cosine
    rng = np.random.default_rng(RANDOM_STATE)
    shuffled = bridge_mood_embeddings[rng.permutation(len(bridge_mood_embeddings))]
    baseline_cos = float(np.mean(np.sum(oof_pred * shuffled, axis=1)))
    reverse_cv = {
        "n_bridge_samples": int(len(bridge_df)),
        "mean_cv_cosine": round(float(np.mean(cv_cosines)), 4),
        "random_baseline_cosine": round(baseline_cos, 4),
        "lift_over_random": round(float(np.mean(cv_cosines) - baseline_cos), 4),
    }

    # Final fit on all bridge tracks and batch-predict across full Spotify catalog
    final_model = RidgeCV(alphas=alphas)
    final_model.fit(x_bridge, bridge_mood_embeddings)

    x_sp_audio = audio_scaler.transform(spotify_df[SPOTIFY_AUDIO_FEATURES].to_numpy(dtype=np.float32))
    x_sp_genre = genre_encoder.transform(spotify_df[["track_genre"]].fillna("unknown"))
    x_sp = sparse_hstack([x_sp_audio, x_sp_genre]).tocsr()

    n_sp = len(spotify_df)
    dim = bridge_mood_embeddings.shape[1]
    sp_pred_mood = np.empty((n_sp, dim), dtype=np.float16)
    chunk_size = 25_000
    for start in range(0, n_sp, chunk_size):
        end = min(start + chunk_size, n_sp)
        chunk_pred = final_model.predict(x_sp[start:end]).astype(np.float32)
        chunk_pred /= np.clip(np.linalg.norm(chunk_pred, axis=1, keepdims=True), 1e-8, None)
        sp_pred_mood[start:end] = chunk_pred.astype(np.float16)

    if return_oof:
        return sp_pred_mood, reverse_cv, oof_pred
    return sp_pred_mood, reverse_cv
