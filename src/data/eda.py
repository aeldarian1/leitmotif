"""Funkcije za eksplorativnu analizu podataka (EDA) i generiranje vizualizacija."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, INSTRUMENTAL_THRESHOLD, SPOTIFY_CORE_AUDIO_FEATURES

sns.set_theme(style="whitegrid", context="notebook")


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Vraća tablicu broja i postotka nedostajućih vrijednosti po stupcu."""
    missing_count = df.isna().sum()
    missing_pct = (missing_count / max(len(df), 1) * 100.0).round(2)
    summary = pd.DataFrame({"missing_count": missing_count, "missing_pct": missing_pct})
    return summary[summary["missing_count"] > 0].sort_values(by="missing_pct", ascending=False)


def count_list_column(series: pd.Series, top_n: int = 20) -> list[tuple[str, int]]:
    """Broji najčešće elemente u stupcu koji sadrži liste stringova."""
    counter: Counter[str] = Counter()
    for items in series:
        if isinstance(items, (list, tuple, np.ndarray)):
            counter.update(items)
    return counter.most_common(top_n)


def plot_goodreads_eda(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Generira 2x2 preglednu vizualizaciju za Goodreads skup podataka."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # 1. Top 10 languages in raw dataset
    lang_counts = raw_df["language"].fillna("Missing").replace("", "Missing").value_counts().head(10)
    sns.barplot(x=lang_counts.values, y=lang_counts.index, ax=axes[0, 0], palette="viridis", hue=lang_counts.index, legend=False)
    axes[0, 0].set_title("Goodreads (Raw): Top 10 Languages")
    axes[0, 0].set_xlabel("Number of Books")
    axes[0, 0].set_ylabel("Language")

    # 2. Top 15 genres in cleaned dataset
    top_genres = count_list_column(clean_df["genres_list"], top_n=15)
    g_labels, g_counts = zip(*top_genres) if top_genres else ([], [])
    sns.barplot(x=list(g_counts), y=list(g_labels), ax=axes[0, 1], palette="mako", hue=list(g_labels), legend=False)
    axes[0, 1].set_title("Goodreads (Cleaned): Top 15 Genres")
    axes[0, 1].set_xlabel("Number of Books")
    axes[0, 1].set_ylabel("Genre")

    # 3. Description length distribution (capped at 99th percentile)
    p99 = float(clean_df["description_len"].quantile(0.99))
    sns.histplot(clean_df.loc[clean_df["description_len"] <= p99, "description_len"], bins=40, kde=True, ax=axes[1, 0], color="#2a7b9b")
    axes[1, 0].set_title("Goodreads (Cleaned): Description Length (≤ 99th Percentile)")
    axes[1, 0].set_xlabel("Characters")
    axes[1, 0].set_ylabel("Number of Books")

    # 4. Average rating distribution
    sns.histplot(clean_df["rating"].dropna(), bins=35, kde=True, ax=axes[1, 1], color="#d97706")
    axes[1, 1].set_title("Goodreads (Cleaned): Rating Distribution")
    axes[1, 1].set_xlabel("Average Rating")
    axes[1, 1].set_ylabel("Number of Books")

    plt.tight_layout()
    out_path = output_dir / "01_goodreads_eda.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_spotify_audio_distributions(
    clean_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Generira distribucije ključnih Spotify audio značajki."""
    output_dir.mkdir(parents=True, exist_ok=True)
    features = SPOTIFY_CORE_AUDIO_FEATURES
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes_flat = axes.ravel()

    for ax, feat in zip(axes_flat, features):
        sns.histplot(clean_df[feat], bins=40, kde=True, ax=ax, color="#1db954")
        ax.set_title(f"Distribution: {feat}")
        ax.set_xlabel(feat)
        ax.set_ylabel("Tracks")
        if feat == "instrumentalness":
            ax.axvline(INSTRUMENTAL_THRESHOLD, color="#dc2626", linestyle="--", linewidth=1.5, label=f"threshold={INSTRUMENTAL_THRESHOLD}")
            ax.legend()

    plt.tight_layout()
    out_path = output_dir / "02_spotify_audio_distributions.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_spotify_correlations_and_instrumental(
    clean_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Generira korelacijsku matricu audio značajki i udio instrumentalnih pjesama po top žanrovima."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    # 1. Correlation matrix
    corr = clean_df[SPOTIFY_CORE_AUDIO_FEATURES].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=axes[0])
    axes[0].set_title("Spotify (Cleaned): Core Audio Feature Correlations")

    # 2. Top 15 genres by instrumental track share (min 200 tracks)
    genre_stats = (
        clean_df.groupby("track_genre")
        .agg(count=("track_id", "size"), instrumental_share=("is_instrumental", "mean"))
        .query("count >= 200")
        .sort_values(by="instrumental_share", ascending=False)
        .head(15)
    )
    sns.barplot(
        x=genre_stats["instrumental_share"] * 100.0,
        y=genre_stats.index,
        ax=axes[1],
        palette="crest",
        hue=genre_stats.index,
        legend=False,
    )
    axes[1].set_title(f"Top 15 Genres by Instrumental Share (instrumentalness ≥ {INSTRUMENTAL_THRESHOLD})")
    axes[1].set_xlabel("Instrumental Track Share (%)")
    axes[1].set_ylabel("Genre")

    plt.tight_layout()
    out_path = output_dir / "03_spotify_corr_and_instrumental.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_muse_and_bridge_eda(
    muse_df: pd.DataFrame,
    bridge_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Generira vizualizaciju MuSe emocionalnih tagova i veze MuSe VAD ↔ Spotify audio značajke."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))

    # 1. Top 15 emotional seed tags in MuSe
    top_seeds = count_list_column(muse_df["seeds_list"], top_n=15)
    s_labels, s_counts = zip(*top_seeds) if top_seeds else ([], [])
    sns.barplot(x=list(s_counts), y=list(s_labels), ax=axes[0], palette="rocket", hue=list(s_labels), legend=False)
    axes[0].set_title("MuSe (Cleaned): Top 15 Emotional Mood Seeds")
    axes[0].set_xlabel("Number of Tracks")
    axes[0].set_ylabel("Mood Seed")

    # 2. Valence vs Arousal density in MuSe
    sample_muse = muse_df.sample(n=min(15_000, len(muse_df)), random_state=42)
    axes[1].hexbin(sample_muse["valence_tags"], sample_muse["arousal_tags"], gridsize=30, cmap="magma", mincnt=1)
    axes[1].set_title("MuSe: Valence vs. Arousal Distribution (Tags)")
    axes[1].set_xlabel("valence_tags")
    axes[1].set_ylabel("arousal_tags")

    # 3. Cross-modal correlation on Spotify-MuSe bridge
    if len(bridge_df) > 10:
        vad_cols = ["valence_tags", "arousal_tags", "dominance_tags"]
        audio_cols = ["valence", "energy", "acousticness", "instrumentalness", "danceability", "loudness", "tempo"]
        cross_corr = bridge_df[vad_cols + audio_cols].corr().loc[vad_cols, audio_cols]
        sns.heatmap(cross_corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[2])
        axes[2].set_title(f"MuSe ↔ Spotify Bridge (n={len(bridge_df):,}): Correlations")
    else:
        axes[2].text(0.5, 0.5, "Insufficient bridged tracks", ha="center", va="center")
        axes[2].set_axis_off()

    plt.tight_layout()
    out_path = output_dir / "04_muse_and_bridge_eda.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_eda_summary_dict(
    raw_goodreads: pd.DataFrame,
    clean_goodreads_df: pd.DataFrame,
    raw_spotify: pd.DataFrame,
    clean_spotify_df: pd.DataFrame,
    raw_muse: pd.DataFrame,
    clean_muse_df: pd.DataFrame,
    bridge_df: pd.DataFrame,
    bridge_stats: dict[str, int],
    reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Prikuplja sažetak ključnih EDA metrika za spremanje i prikaz."""
    return {
        "cleaning_reports": reports,
        "goodreads": {
            "raw_shape": list(raw_goodreads.shape),
            "clean_shape": list(clean_goodreads_df.shape),
            "top_10_genres": count_list_column(clean_goodreads_df["genres_list"], top_n=10),
            "median_description_chars": float(clean_goodreads_df["description_len"].median()),
            "raw_top_5_languages": raw_goodreads["language"].fillna("Missing").value_counts().head(5).to_dict(),
        },
        "spotify": {
            "raw_shape": list(raw_spotify.shape),
            "clean_shape": list(clean_spotify_df.shape),
            "unique_primary_genres": int(clean_spotify_df["track_genre"].nunique()),
            "instrumental_tracks": int(clean_spotify_df["is_instrumental"].sum()),
            "vocal_tracks": int((~clean_spotify_df["is_instrumental"]).sum()),
            "instrumental_pct": round(float(clean_spotify_df["is_instrumental"].mean() * 100.0), 2),
        },
        "muse": {
            "raw_shape": list(raw_muse.shape),
            "clean_shape": list(clean_muse_df.shape),
            "with_spotify_id": int(clean_muse_df["spotify_id"].notna().sum()),
            "top_10_seeds": count_list_column(clean_muse_df["seeds_list"], top_n=10),
        },
        "spotify_muse_bridge": bridge_stats,
    }
