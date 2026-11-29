"""Evaluation visualizations for ablation benchmarks and qualitative case studies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR

sns.set_theme(style="whitegrid", context="notebook")


def plot_ablation_comparison(
    ablation_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Generates a 2x2 ablation comparison chart across all 6 ranking strategies."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    order = ablation_df["strategy"].tolist()
    base_palette = ["#94a3b8", "#cbd5e1", "#38bdf8", "#a78bfa", "#fb923c", "#f59e0b", "#10b981"]
    palette = base_palette[: len(order)]

    sns.barplot(data=ablation_df, y="strategy", x="audio_cosine", order=order, hue="strategy", palette=palette, legend=False, ax=axes[0, 0])
    axes[0, 0].set_title("Audio Alignment (Cosine Similarity in Target Space) ↑")
    axes[0, 0].set_xlabel("Mean Audio Cosine Similarity")
    axes[0, 0].set_ylabel("")

    sem_col = "joint_sim" if "joint_sim" in ablation_df.columns else "semantic_sim"
    sem_title = (
        "Cross-Modal Joint Alignment (PyTorch Dual-Encoder) ↑"
        if sem_col == "joint_sim"
        else "Semantic Alignment (Sentence-BERT Cosine Similarity) ↑"
    )
    sns.barplot(data=ablation_df, y="strategy", x=sem_col, order=order, hue="strategy", palette=palette, legend=False, ax=axes[0, 1])
    axes[0, 1].set_title(sem_title)
    axes[0, 1].set_xlabel("Mean Cross-Modal Cosine Similarity")
    axes[0, 1].set_ylabel("")

    div_melt = ablation_df.melt(
        id_vars="strategy",
        value_vars=["unique_genres", "unique_artists"],
        var_name="Metric",
        value_name="Count in Top-10",
    )
    div_melt["Metric"] = div_melt["Metric"].map(
        {"unique_genres": "Unique Genres", "unique_artists": "Unique Artists"}
    )
    sns.barplot(data=div_melt, y="strategy", x="Count in Top-10", hue="Metric", order=order, palette="Set2", ax=axes[1, 0])
    axes[1, 0].set_title("Intra-List Diversity within Top-10 ↑")
    axes[1, 0].set_xlim(0, 10.8)
    axes[1, 0].set_ylabel("")

    sns.barplot(data=ablation_df, y="strategy", x="personalization", order=order, hue="strategy", palette=palette, legend=False, ax=axes[1, 1])
    axes[1, 1].set_title("Cross-Book Personalization (1 − Jaccard) ↑")
    axes[1, 1].set_xlabel("Personalization [0–1]")
    axes[1, 1].set_xlim(0, 1.05)
    axes[1, 1].set_ylabel("")

    plt.tight_layout()
    out_path = output_dir / "06_step5_ablation_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pareto_and_case_studies(
    ablation_df: pd.DataFrame,
    case_studies: list[dict[str, Any]],
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plots the Audio vs. Semantic Pareto trade-off and Top-5 recommended audio profiles for iconic books."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    colors = ["#64748b", "#94a3b8", "#0284c7", "#7c3aed", "#ea580c", "#d97706", "#059669"]
    y_col = "joint_sim" if "joint_sim" in ablation_df.columns else "semantic_sim"
    y_label = (
        "Cross-Modal Joint Similarity (PyTorch Dual-Encoder) ↑"
        if y_col == "joint_sim"
        else "Semantic Similarity (Sentence-BERT) ↑"
    )
    for i, row in ablation_df.iterrows():
        size = 110 + 280 * float(row["personalization"])
        is_ours = "Leitmotif" in row["strategy"]
        marker = "*" if is_ours else "o"
        axes[0].scatter(
            row["audio_cosine"],
            row[y_col],
            s=size * (1.4 if marker == "*" else 1.0),
            color=colors[i % len(colors)],
            marker=marker,
            edgecolors="black",
            linewidth=0.9,
            zorder=4,
        )
        dx = -130 if row["audio_cosine"] > float(ablation_df["audio_cosine"].quantile(0.70)) else 8
        dy = 10 if i % 2 == 0 else -16
        axes[0].annotate(
            row["strategy"],
            (row["audio_cosine"], row[y_col]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold" if is_ours else "normal",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
    axes[0].set_title("Audio vs. Cross-Modal Joint Alignment Trade-off (Size = Personalization)")
    axes[0].set_xlabel("Audio Cosine Similarity ↑")
    axes[0].set_ylabel(y_label)
    axes[0].margins(0.18)

    case_rows = []
    for c in case_studies:
        t = c["book_info"]["title"]
        short_t = t if len(t) <= 22 else t[:20] + "…"
        case_rows.append(
            {
                "Book": short_t,
                "valence": c["instrumental_mean_valence"],
                "energy": c["instrumental_mean_energy"],
                "acousticness": c["instrumental_mean_acousticness"],
            }
        )
    case_df = pd.DataFrame(case_rows).set_index("Book")
    sns.heatmap(case_df, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=1.0, ax=axes[1])
    axes[1].set_title("Mean Audio Profile of Top-5 Instrumental Recommendations")
    axes[1].set_xlabel("Spotify Audio Feature")
    axes[1].set_ylabel("")

    plt.tight_layout()
    out_path = output_dir / "07_step5_pareto_and_cases.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
