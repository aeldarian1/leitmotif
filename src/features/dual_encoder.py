"""PyTorch Cross-Modal Contrastive Dual-Encoder (CLIP-style InfoNCE) for Leitmotif v3.

Aligns literary/emotional mood representations (768D BGE mood embedding + 3D MuSe VAD)
and rich musical representations (17D Spotify acoustics/mode/key + 115D genre + 768D metadata)
in a shared L2-normalized 256D joint latent space.

PyTorch imports are kept lazy inside model/training routines so lightweight CI environments
can import pure-NumPy feature and retrieval-metric utilities without installing CUDA PyTorch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import AUDIO_TARGET_FEATURES, JOINT_EMBEDDING_DIM, RANDOM_STATE, VAD_COLUMNS

RICH_AUDIO_FEATURE_NAMES: tuple[str, ...] = (
    "valence",
    "energy",
    "acousticness",
    "danceability",
    "loudness",
    "tempo",
    "instrumentalness",
    "speechiness",
    "liveness",
    "mode",
    "key_sin",
    "key_cos",
    "time_signature",
    "log_duration_sec",
    "valence_x_energy",
    "minor_darkness",
    "acoustic_instrumental",
)


def build_rich_song_audio_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extracts 17 musical/acoustic features per Spotify track, including major/minor mode & key."""
    n = len(df)
    def _col(name: str, default: float = 0.0) -> np.ndarray:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype=np.float32)
        return np.full(n, default, dtype=np.float32)

    valence = np.clip(_col("valence", 0.5), 0.0, 1.0)
    energy = np.clip(_col("energy", 0.5), 0.0, 1.0)
    acousticness = np.clip(_col("acousticness", 0.5), 0.0, 1.0)
    danceability = np.clip(_col("danceability", 0.5), 0.0, 1.0)
    loudness = np.clip(_col("loudness", -10.0), -60.0, 5.0)
    tempo = np.clip(_col("tempo", 120.0), 30.0, 240.0)
    instrumentalness = np.clip(_col("instrumentalness", 0.0), 0.0, 1.0)
    speechiness = np.clip(_col("speechiness", 0.05), 0.0, 1.0)
    liveness = np.clip(_col("liveness", 0.15), 0.0, 1.0)
    mode = np.clip(_col("mode", 1.0), 0.0, 1.0)  # 1 = major, 0 = minor
    key = np.clip(_col("key", 0.0), 0.0, 11.0)
    key_angle = 2.0 * np.pi * (key / 12.0)
    key_sin = np.sin(key_angle).astype(np.float32)
    key_cos = np.cos(key_angle).astype(np.float32)
    time_sig = np.clip(_col("time_signature", 4.0), 1.0, 7.0)
    duration_ms = np.clip(_col("duration_ms", 210_000.0), 1_000.0, 3_600_000.0)
    log_duration_sec = np.log1p(duration_ms / 1000.0).astype(np.float32)

    # Musical-psychology interaction cues
    valence_x_energy = (valence * energy).astype(np.float32)
    minor_darkness = ((1.0 - valence) * (1.0 - mode)).astype(np.float32)
    acoustic_instrumental = (acousticness * instrumentalness).astype(np.float32)

    return np.column_stack(
        [
            valence,
            energy,
            acousticness,
            danceability,
            loudness,
            tempo,
            instrumentalness,
            speechiness,
            liveness,
            mode,
            key_sin,
            key_cos,
            time_sig,
            log_duration_sec,
            valence_x_energy,
            minor_darkness,
            acoustic_instrumental,
        ]
    ).astype(np.float32)


@dataclass
class DualEncoderPreprocessor:
    """Fits and applies scalers/encoders for the PyTorch Cross-Modal Dual-Encoder."""

    audio_scaler: StandardScaler
    genre_encoder: OneHotEncoder
    vad_scaler: StandardScaler
    mood_text_dim: int
    song_text_dim: int
    audio_genre_dim: int

    @classmethod
    def fit(
        cls,
        spotify_df: pd.DataFrame,
        bridge_vad: np.ndarray,
        mood_text_dim: int,
        song_text_dim: int,
    ) -> "DualEncoderPreprocessor":
        rich_audio = build_rich_song_audio_matrix(spotify_df)
        audio_scaler = StandardScaler().fit(rich_audio)
        genre_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        genres_col = spotify_df[["track_genre"]].fillna("unknown").astype(str)
        genre_mat = genre_encoder.fit_transform(genres_col)
        vad_scaler = StandardScaler().fit(bridge_vad.astype(np.float32))
        return cls(
            audio_scaler=audio_scaler,
            genre_encoder=genre_encoder,
            vad_scaler=vad_scaler,
            mood_text_dim=int(mood_text_dim),
            song_text_dim=int(song_text_dim),
            audio_genre_dim=int(rich_audio.shape[1] + genre_mat.shape[1]),
        )

    def transform_mood(self, mood_embeddings: np.ndarray, vad_values: np.ndarray) -> np.ndarray:
        vad_scaled = self.vad_scaler.transform(vad_values.astype(np.float32))
        return np.hstack([mood_embeddings.astype(np.float32, copy=False), vad_scaled]).astype(np.float32)

    def transform_song_audio_genre(self, df: pd.DataFrame) -> np.ndarray:
        rich_audio = self.audio_scaler.transform(build_rich_song_audio_matrix(df))
        genres_col = df[["track_genre"]].fillna("unknown").astype(str)
        genre_oh = self.genre_encoder.transform(genres_col)
        return np.hstack([rich_audio, genre_oh]).astype(np.float32)

    def save(self, path: Path | str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path | str) -> "DualEncoderPreprocessor":
        return joblib.load(path)


def evaluate_crossmodal_retrieval(
    query_vectors: np.ndarray,
    candidate_vectors: np.ndarray,
    seeds_lists: list[list[str]],
    vad_values: np.ndarray,
    k_values: tuple[int, ...] = (10, 50, 100),
) -> dict[str, float]:
    """Computes zero-leakage cross-modal retrieval metrics on a held-out validation fold.

    Metrics:
    - exact_recall@{10,50,100}: exact paired track recall among all unseen fold tracks.
    - exact_median_rank_pct: median percentile rank of the exact paired track (lower is better; random=50%).
    - mood_precision@10 / mood_ndcg@10: ground-truth MuSe mood-tag overlap among top-10 *other* unseen tracks.
    - vad_retrieval_mae@10: mean absolute error between query true VAD and top-10 retrieved unseen tracks' true VAD.
    - positive_cosine / random_cosine / cosine_lift: isotropy & positive-pair separation.
    """
    n = len(query_vectors)
    if n < 2:
        raise ValueError("Need at least 2 validation items for retrieval evaluation.")

    q = query_vectors.astype(np.float32, copy=False)
    c = candidate_vectors.astype(np.float32, copy=False)
    q = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-8, None)
    c = c / np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-8, None)

    sim_matrix = q @ c.T  # (N, N)
    diag_sims = np.diag(sim_matrix)
    pos_cos = float(np.mean(diag_sims))
    # Mean off-diagonal cosine
    rand_cos = float((np.sum(sim_matrix) - np.sum(diag_sims)) / max(n * (n - 1), 1))

    # 1. Exact-track rank (1-indexed; lower is better)
    # Count how many candidates have strictly higher similarity than the diagonal
    ranks = np.sum(sim_matrix > diag_sims[:, None], axis=1) + 1
    out: dict[str, float] = {
        "n_queries": int(n),
        "positive_cosine": round(pos_cos, 4),
        "random_cosine": round(rand_cos, 4),
        "cosine_lift": round(pos_cos - rand_cos, 4),
        "exact_median_rank_pct": round(float(np.median(ranks) / n * 100.0), 2),
        "exact_mrr": round(float(np.mean(1.0 / ranks)), 4),
    }
    for k in k_values:
        out[f"exact_recall@{k}"] = round(float(np.mean(ranks <= k)), 4)

    # 2. Mood-tag & VAD retrieval on top-10 OTHER unseen tracks (exclude self to avoid trivial self-match)
    sim_no_self = sim_matrix.copy()
    np.fill_diagonal(sim_no_self, -1e9)
    top_k = min(10, n - 1)
    part_idx = np.argpartition(-sim_no_self, kth=top_k - 1, axis=1)[:, :top_k]
    row_arange = np.arange(n)[:, None]
    part_scores = sim_no_self[row_arange, part_idx]
    order = np.argsort(-part_scores, axis=1)
    top10_idx = part_idx[row_arange, order]

    seed_sets = [set(str(s).strip().lower() for s in row if str(s).strip()) for row in seeds_lists]
    discounts = 1.0 / np.log2(np.arange(2, top_k + 2, dtype=np.float32))
    idcg_max = float(np.sum(discounts))

    prec_hits = []
    ndcg_scores = []
    vad_maes = []

    for i in range(n):
        q_seeds = seed_sets[i]
        retrieved = top10_idx[i]

        # VAD MAE against retrieved tracks' ground-truth MuSe VAD
        vad_maes.append(float(np.mean(np.abs(vad_values[retrieved] - vad_values[i][None, :]))))

        if not q_seeds:
            continue
        jaccards = np.zeros(top_k, dtype=np.float32)
        hits = 0
        for pos, j in enumerate(retrieved):
            c_seeds = seed_sets[j]
            if not c_seeds:
                continue
            inter = len(q_seeds & c_seeds)
            if inter > 0:
                hits += 1
                jaccards[pos] = inter / float(len(q_seeds | c_seeds))
        prec_hits.append(hits / float(top_k))
        dcg = float(np.sum(jaccards * discounts))
        # Normalize against ideal top-k overlap achievable if exact-match tracks exist; use idcg_max for fair cross-model comparison
        ndcg_scores.append(dcg / idcg_max if idcg_max > 0 else 0.0)

    out["mood_precision@10"] = round(float(np.mean(prec_hits)) if prec_hits else 0.0, 4)
    out["mood_ndcg@10"] = round(float(np.mean(ndcg_scores)) if ndcg_scores else 0.0, 4)
    out["vad_retrieval_mae@10"] = round(float(np.mean(vad_maes)) if vad_maes else 0.0, 4)
    return out


# ---------------------------------------------------------------------------
# PyTorch Neural Architecture & GPU Training (lazy torch import for CI safety)
# ---------------------------------------------------------------------------

def create_dual_encoder_module(
    mood_input_dim: int,
    audio_genre_dim: int,
    song_text_dim: int,
    joint_dim: int = JOINT_EMBEDDING_DIM,
    n_audio_targets: int = len(AUDIO_TARGET_FEATURES),
    dropout: float = 0.22,
    text_modality_dropout: float = 0.25,
) -> Any:
    """Constructs the PyTorch CrossModalDualEncoder nn.Module."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResidualMLPBlock(nn.Module):
        def __init__(self, dim: int, p_drop: float) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Dropout(p_drop),
                nn.Linear(dim, dim),
                nn.Dropout(p_drop),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.block(x)

    class CrossModalDualEncoder(nn.Module):
        """CLIP-style Dual-Encoder aligning book/mood embeddings with Spotify music acoustics + metadata."""

        def __init__(self) -> None:
            super().__init__()
            self.mood_input_dim = mood_input_dim
            self.audio_genre_dim = audio_genre_dim
            self.song_text_dim = song_text_dim
            self.joint_dim = joint_dim
            self.n_audio_targets = n_audio_targets
            self.text_modality_dropout = text_modality_dropout

            # Tower A: Literary / MuSe Mood Tower -> 256D joint space + auxiliary audio/mode heads
            self.mood_stem = nn.Sequential(
                nn.LayerNorm(mood_input_dim),
                nn.Linear(mood_input_dim, 512),
                nn.GELU(),
                nn.Dropout(dropout),
                ResidualMLPBlock(512, dropout),
            )
            self.mood_proj = nn.Sequential(
                nn.LayerNorm(512),
                nn.Linear(512, joint_dim),
            )
            self.aux_audio_head = nn.Linear(512, n_audio_targets)
            self.aux_mode_head = nn.Linear(512, 1)

            # Tower B: Music Tower (Acoustic+Mode+Genre branch + Track Metadata Text branch)
            self.audio_branch = nn.Sequential(
                nn.LayerNorm(audio_genre_dim),
                nn.Linear(audio_genre_dim, 384),
                nn.GELU(),
                nn.Dropout(dropout * 0.8),
                nn.Linear(384, 256),
                nn.LayerNorm(256),
                nn.GELU(),
            )
            self.song_text_branch = nn.Sequential(
                nn.LayerNorm(song_text_dim),
                nn.Linear(song_text_dim, 256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(256),
            )
            self.music_fusion = nn.Sequential(
                nn.Linear(512, 512),
                nn.GELU(),
                nn.Dropout(dropout),
                ResidualMLPBlock(512, dropout),
                nn.LayerNorm(512),
                nn.Linear(512, joint_dim),
            )

            # Learnable CLIP logit scale (initialized to 1 / 0.07 ≈ 14.3)
            self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

        def encode_mood(self, mood_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.mood_stem(mood_x)
            z_mood = F.normalize(self.mood_proj(h), p=2, dim=-1)
            pred_audio = self.aux_audio_head(h)
            pred_mode_logit = self.aux_mode_head(h).squeeze(-1)
            return z_mood, pred_audio, pred_mode_logit

        def encode_music(
            self,
            audio_genre_x: torch.Tensor,
            song_text_x: torch.Tensor,
        ) -> torch.Tensor:
            h_audio = self.audio_branch(audio_genre_x)
            h_text = self.song_text_branch(song_text_x)
            if self.training and self.text_modality_dropout > 0.0:
                keep_mask = (
                    torch.rand((h_text.size(0), 1), device=h_text.device) >= self.text_modality_dropout
                ).to(h_text.dtype)
                h_text = h_text * keep_mask / max(1.0 - self.text_modality_dropout, 1e-4)
            fused = torch.cat([h_audio, h_text], dim=-1)
            return F.normalize(self.music_fusion(fused), p=2, dim=-1)

        def forward(
            self,
            mood_x: torch.Tensor,
            audio_genre_x: torch.Tensor,
            song_text_x: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            z_mood, pred_audio, pred_mode_logit = self.encode_mood(mood_x)
            z_music = self.encode_music(audio_genre_x, song_text_x)
            scale = self.logit_scale.exp().clamp(max=50.0)
            logits = scale * (z_mood @ z_music.T)
            return {
                "z_mood": z_mood,
                "z_music": z_music,
                "logits": logits,
                "pred_audio": pred_audio,
                "pred_mode_logit": pred_mode_logit,
                "logit_scale": scale,
            }

    return CrossModalDualEncoder()


def compute_multipositive_clip_loss(
    logits: Any,
    raw_mood_emb: Any,
    pred_audio: Any,
    target_audio: Any,
    pred_mode_logit: Any,
    target_mode: Any,
    soft_temp: float = 0.025,
    audio_loss_weight: float = 0.35,
    mode_loss_weight: float = 0.05,
) -> tuple[Any, dict[str, float]]:
    """Symmetric soft multi-positive InfoNCE loss + auxiliary audio Huber & mode BCE losses.

    Using soft targets derived from pairwise mood similarity ensures songs sharing identical
    or synonymous MuSe tags in the same mini-batch are treated as co-positives rather than
    false negatives.
    """
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        mood_norm = F.normalize(raw_mood_emb, p=2, dim=-1)
        mood_sim = mood_norm @ mood_norm.T
        # Ensure diagonal is always the strongest positive
        eye = torch.eye(mood_sim.size(0), device=mood_sim.device, dtype=mood_sim.dtype)
        mood_sim = torch.maximum(mood_sim, eye)
        targets = F.softmax((mood_sim - 1.0) / max(soft_temp, 1e-4), dim=-1)

    log_prob_m2s = F.log_softmax(logits, dim=-1)
    log_prob_s2m = F.log_softmax(logits.T, dim=-1)
    clip_loss = 0.5 * (-(targets * log_prob_m2s).sum(dim=-1).mean() - (targets * log_prob_s2m).sum(dim=-1).mean())

    audio_loss = F.smooth_l1_loss(pred_audio, target_audio)
    mode_loss = F.binary_cross_entropy_with_logits(pred_mode_logit, target_mode)
    total = clip_loss + audio_loss_weight * audio_loss + mode_loss_weight * mode_loss
    return total, {
        "clip_loss": float(clip_loss.detach().item()),
        "audio_loss": float(audio_loss.detach().item()),
        "mode_loss": float(mode_loss.detach().item()),
        "total_loss": float(total.detach().item()),
    }


def _train_single_dual_encoder(
    mood_x_tr: np.ndarray,
    raw_mood_tr: np.ndarray,
    audio_genre_tr: np.ndarray,
    song_text_tr: np.ndarray,
    y_audio_tr: np.ndarray,
    y_mode_tr: np.ndarray,
    mood_x_va: np.ndarray | None = None,
    raw_mood_va: np.ndarray | None = None,
    audio_genre_va: np.ndarray | None = None,
    song_text_va: np.ndarray | None = None,
    y_audio_va: np.ndarray | None = None,
    y_mode_va: np.ndarray | None = None,
    joint_dim: int = JOINT_EMBEDDING_DIM,
    epochs: int = 28,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    weight_decay: float = 1.5e-2,
    device: str | None = None,
    seed: int = RANDOM_STATE,
) -> tuple[Any, dict[str, Any]]:
    """Trains a single CrossModalDualEncoder on GPU/CPU with CosineAnnealingLR and best-val checkpointing."""
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = create_dual_encoder_module(
        mood_input_dim=mood_x_tr.shape[1],
        audio_genre_dim=audio_genre_tr.shape[1],
        song_text_dim=song_text_tr.shape[1],
        joint_dim=joint_dim,
        n_audio_targets=y_audio_tr.shape[1],
    ).to(target_device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    t_mood = torch.from_numpy(mood_x_tr).to(target_device)
    t_raw_mood = torch.from_numpy(raw_mood_tr).to(target_device)
    t_ag = torch.from_numpy(audio_genre_tr).to(target_device)
    t_st = torch.from_numpy(song_text_tr).to(target_device)
    t_ya = torch.from_numpy(y_audio_tr).to(target_device)
    t_ym = torch.from_numpy(y_mode_tr).to(target_device)

    has_val = mood_x_va is not None and audio_genre_va is not None and song_text_va is not None
    if has_val:
        v_mood = torch.from_numpy(mood_x_va).to(target_device)
        v_raw_mood = torch.from_numpy(raw_mood_va).to(target_device)
        v_ag = torch.from_numpy(audio_genre_va).to(target_device)
        v_st = torch.from_numpy(song_text_va).to(target_device)
        v_ya = torch.from_numpy(y_audio_va).to(target_device)
        v_ym = torch.from_numpy(y_mode_va).to(target_device)

    n_train = len(mood_x_tr)
    rng = np.random.default_rng(seed)
    best_val_loss = float("inf")
    best_state = None
    best_epoch = epochs

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(n_train)).to(target_device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 8:
                continue
            optimizer.zero_grad(set_to_none=True)
            out = model(t_mood[idx], t_ag[idx], t_st[idx])
            loss, _ = compute_multipositive_clip_loss(
                logits=out["logits"],
                raw_mood_emb=t_raw_mood[idx],
                pred_audio=out["pred_audio"],
                target_audio=t_ya[idx],
                pred_mode_logit=out["pred_mode_logit"],
                target_mode=t_ym[idx],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

        if has_val:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for start in range(0, len(v_mood), 512):
                    sl = slice(start, start + 512)
                    out_v = model(v_mood[sl], v_ag[sl], v_st[sl])
                    v_loss, _ = compute_multipositive_clip_loss(
                        logits=out_v["logits"],
                        raw_mood_emb=v_raw_mood[sl],
                        pred_audio=out_v["pred_audio"],
                        target_audio=v_ya[sl],
                        pred_mode_logit=out_v["pred_mode_logit"],
                        target_mode=v_ym[sl],
                    )
                    val_losses.append(float(v_loss.item()))
            mean_val = float(np.mean(val_losses))
            if mean_val < best_val_loss:
                best_val_loss = mean_val
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": int(best_epoch), "best_val_loss": round(best_val_loss, 4) if has_val else None}


def predict_dual_encoder_mood(
    model: Any,
    mood_x: np.ndarray,
    batch_size: int = 2048,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs batched inference through the Mood Tower -> (z_mood [N,256], pred_audio [N,6], pred_mode_prob [N])."""
    import torch

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(target_device)
    model.eval()
    n = len(mood_x)
    z_out = np.empty((n, model.joint_dim), dtype=np.float32)
    a_out = np.empty((n, model.n_audio_targets), dtype=np.float32)
    m_out = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.from_numpy(mood_x[start:end].astype(np.float32, copy=False)).to(target_device)
            z, pa, pm = model.encode_mood(xb)
            z_out[start:end] = z.cpu().numpy()
            a_out[start:end] = pa.cpu().numpy()
            m_out[start:end] = torch.sigmoid(pm).cpu().numpy()
    return z_out, a_out, m_out


def predict_dual_encoder_music(
    model: Any,
    audio_genre_x: np.ndarray,
    song_text_x: np.ndarray,
    batch_size: int = 4096,
    device: str | None = None,
) -> np.ndarray:
    """Runs batched inference through the Music Tower -> z_music [N, 256] L2-normalized float32."""
    import torch

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(target_device)
    model.eval()
    n = len(audio_genre_x)
    z_out = np.empty((n, model.joint_dim), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            ag_b = torch.from_numpy(audio_genre_x[start:end].astype(np.float32, copy=False)).to(target_device)
            st_b = torch.from_numpy(song_text_x[start:end].astype(np.float32, copy=False)).to(target_device)
            z = model.encode_music(ag_b, st_b)
            z_out[start:end] = z.cpu().numpy()
    return z_out


def train_and_evaluate_dual_encoder_cv(
    spotify_df: pd.DataFrame,
    bridge_df: pd.DataFrame,
    bridge_mood_embeddings: np.ndarray,
    bridge_song_text_embeddings: np.ndarray,
    y_bridge_audio_scaled: np.ndarray,
    oof_ridge_pred_mood: np.ndarray | None = None,
    n_splits: int = 5,
    joint_dim: int = JOINT_EMBEDDING_DIM,
    epochs: int = 28,
    device: str | None = None,
) -> tuple[Any, DualEncoderPreprocessor, np.ndarray, dict[str, Any]]:
    """Runs 5-fold CV for the PyTorch Dual-Encoder, computes zero-leakage retrieval benchmarks, and fits final model.

    Returns:
        (final_model, final_preprocessor, oof_pred_audio_scaled, report_dict)
    """
    vad_bridge = bridge_df[VAD_COLUMNS].to_numpy(dtype=np.float32)
    mode_bridge = pd.to_numeric(bridge_df["mode"], errors="coerce").fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float32)
    seeds_lists = bridge_df["seeds_list"].tolist()

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    n_bridge = len(bridge_df)

    oof_pred_audio = np.zeros_like(y_bridge_audio_scaled, dtype=np.float32)
    oof_pred_mode = np.zeros(n_bridge, dtype=np.float32)

    fold_retrieval_dual: list[dict[str, float]] = []
    fold_retrieval_bge: list[dict[str, float]] = []
    fold_retrieval_ridge: list[dict[str, float]] = []
    fold_retrieval_random: list[dict[str, float]] = []
    best_epochs: list[int] = []

    rng_rand = np.random.default_rng(RANDOM_STATE)

    for fold_i, (train_idx, val_idx) in enumerate(kf.split(bridge_mood_embeddings)):
        # Fit scalers strictly on training fold (plus Spotify catalog genre vocabulary) to avoid leakage
        fold_preproc = DualEncoderPreprocessor.fit(
            spotify_df=spotify_df,
            bridge_vad=vad_bridge[train_idx],
            mood_text_dim=bridge_mood_embeddings.shape[1],
            song_text_dim=bridge_song_text_embeddings.shape[1],
        )
        # Re-fit audio scaler strictly on bridge train_idx for zero fold leakage
        fold_preproc.audio_scaler = StandardScaler().fit(
            build_rich_song_audio_matrix(bridge_df.iloc[train_idx])
        )

        mood_x_tr = fold_preproc.transform_mood(bridge_mood_embeddings[train_idx], vad_bridge[train_idx])
        mood_x_va = fold_preproc.transform_mood(bridge_mood_embeddings[val_idx], vad_bridge[val_idx])
        ag_tr = fold_preproc.transform_song_audio_genre(bridge_df.iloc[train_idx])
        ag_va = fold_preproc.transform_song_audio_genre(bridge_df.iloc[val_idx])
        st_tr = bridge_song_text_embeddings[train_idx]
        st_va = bridge_song_text_embeddings[val_idx]

        fold_model, fold_info = _train_single_dual_encoder(
            mood_x_tr=mood_x_tr,
            raw_mood_tr=bridge_mood_embeddings[train_idx],
            audio_genre_tr=ag_tr,
            song_text_tr=st_tr,
            y_audio_tr=y_bridge_audio_scaled[train_idx],
            y_mode_tr=mode_bridge[train_idx],
            mood_x_va=mood_x_va,
            raw_mood_va=bridge_mood_embeddings[val_idx],
            audio_genre_va=ag_va,
            song_text_va=st_va,
            y_audio_va=y_bridge_audio_scaled[val_idx],
            y_mode_va=mode_bridge[val_idx],
            joint_dim=joint_dim,
            epochs=epochs,
            device=device,
            seed=RANDOM_STATE + fold_i,
        )
        best_epochs.append(int(fold_info["best_epoch"]))

        z_mood_va, pred_audio_va, pred_mode_va = predict_dual_encoder_mood(fold_model, mood_x_va, device=device)
        z_music_va = predict_dual_encoder_music(fold_model, ag_va, st_va, device=device)

        oof_pred_audio[val_idx] = pred_audio_va
        oof_pred_mode[val_idx] = pred_mode_va

        val_seeds = [seeds_lists[i] for i in val_idx]
        val_vad = vad_bridge[val_idx]

        fold_retrieval_dual.append(
            evaluate_crossmodal_retrieval(z_mood_va, z_music_va, val_seeds, val_vad)
        )
        fold_retrieval_bge.append(
            evaluate_crossmodal_retrieval(bridge_mood_embeddings[val_idx], st_va, val_seeds, val_vad)
        )
        if oof_ridge_pred_mood is not None:
            fold_retrieval_ridge.append(
                evaluate_crossmodal_retrieval(
                    bridge_mood_embeddings[val_idx], oof_ridge_pred_mood[val_idx], val_seeds, val_vad
                )
            )
        rand_q = rng_rand.standard_normal((len(val_idx), 32)).astype(np.float32)
        rand_c = rng_rand.standard_normal((len(val_idx), 32)).astype(np.float32)
        fold_retrieval_random.append(evaluate_crossmodal_retrieval(rand_q, rand_c, val_seeds, val_vad))

    def _avg_metrics(fold_list: list[dict[str, float]]) -> dict[str, float]:
        if not fold_list:
            return {}
        keys = fold_list[0].keys()
        avg = {}
        for k in keys:
            vals = [m[k] for m in fold_list]
            avg[k] = int(round(float(np.mean(vals)))) if k == "n_queries" else round(float(np.mean(vals)), 4)
        return avg

    mode_acc = float(np.mean((oof_pred_mode >= 0.5) == (mode_bridge >= 0.5)))
    final_epochs = max(14, int(round(float(np.median(best_epochs)))))

    # Fit final preprocessor & model on 100% of bridged tracks (catalog audio scaler on full Spotify)
    final_preproc = DualEncoderPreprocessor.fit(
        spotify_df=spotify_df,
        bridge_vad=vad_bridge,
        mood_text_dim=bridge_mood_embeddings.shape[1],
        song_text_dim=bridge_song_text_embeddings.shape[1],
    )
    mood_x_all = final_preproc.transform_mood(bridge_mood_embeddings, vad_bridge)
    ag_all = final_preproc.transform_song_audio_genre(bridge_df)

    final_model, _ = _train_single_dual_encoder(
        mood_x_tr=mood_x_all,
        raw_mood_tr=bridge_mood_embeddings,
        audio_genre_tr=ag_all,
        song_text_tr=bridge_song_text_embeddings,
        y_audio_tr=y_bridge_audio_scaled,
        y_mode_tr=mode_bridge,
        joint_dim=joint_dim,
        epochs=final_epochs,
        device=device,
        seed=RANDOM_STATE,
    )

    retrieval_benchmark = {
        "random_baseline": _avg_metrics(fold_retrieval_random),
        "bge_text_only": _avg_metrics(fold_retrieval_bge),
        "v2_reverse_ridge": _avg_metrics(fold_retrieval_ridge),
        "v3_pytorch_dual_encoder": _avg_metrics(fold_retrieval_dual),
    }
    report = {
        "architecture": "PyTorch CrossModalDualEncoder (256D L2 Joint Space, Multi-Positive InfoNCE + Aux Audio/Mode)",
        "joint_dim": int(joint_dim),
        "n_splits": int(n_splits),
        "n_bridge_samples": int(n_bridge),
        "rich_audio_features": list(RICH_AUDIO_FEATURE_NAMES),
        "median_best_epoch": int(final_epochs),
        "oof_mode_accuracy": round(mode_acc, 4),
        "heldout_retrieval_benchmark": retrieval_benchmark,
    }
    return final_model, final_preproc, oof_pred_audio, report


def save_dual_encoder_checkpoint(model: Any, path: Path | str) -> None:
    """Saves PyTorch model weights and architecture metadata to a portable checkpoint."""
    import torch

    payload = {
        "mood_input_dim": int(model.mood_input_dim),
        "audio_genre_dim": int(model.audio_genre_dim),
        "song_text_dim": int(model.song_text_dim),
        "joint_dim": int(model.joint_dim),
        "n_audio_targets": int(model.n_audio_targets),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def load_dual_encoder_checkpoint(path: Path | str, device: str | None = None) -> Any:
    """Loads a saved CrossModalDualEncoder checkpoint onto CPU or CUDA."""
    import torch

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    payload = torch.load(str(path), map_location=target_device, weights_only=True)
    model = create_dual_encoder_module(
        mood_input_dim=payload["mood_input_dim"],
        audio_genre_dim=payload["audio_genre_dim"],
        song_text_dim=payload["song_text_dim"],
        joint_dim=payload["joint_dim"],
        n_audio_targets=payload["n_audio_targets"],
    )
    model.load_state_dict(payload["state_dict"])
    model.to(target_device)
    model.eval()
    return model
