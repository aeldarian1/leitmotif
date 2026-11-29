"""Step 3 CLI entrypoint (v2): BGE-base embeddings, bidirectional cross-modal mapping, and 5-fold CV."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    AUDIO_TARGET_FEATURES,
    BOOK_EMBEDDINGS_PATH,
    BOOK_TARGET_PROFILES_PATH,
    CROSSMODAL_MAPPER_PATH,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDINGS_DIR,
    FIGURES_DIR,
    MUSE_SEED_EMBEDDINGS_PATH,
    MUSE_SEED_PROFILES_PATH,
    REPORTS_DIR,
    SPOTIFY_AUDIO_SCALED_PATH,
    SPOTIFY_PRED_MOOD_PATH,
    SPOTIFY_TEXT_EMBEDDINGS_PATH,
    VAD_COLUMNS,
)
from src.data.loaders import (
    load_clean_goodreads,
    load_clean_muse,
    load_clean_spotify,
    load_spotify_muse_bridge,
)
from src.features.audio_features import (
    build_mood_seed_profiles,
    fit_seed_calibration,
    project_embeddings_to_mood_seeds,
    train_and_predict_track_mood_embeddings,
    train_and_validate_crossmodal_mapper,
)
from src.features.embeddings import encode_or_load, encode_texts, get_device, load_embedding_model
from src.features.text_builders import (
    build_book_texts,
    build_bridge_texts,
    build_spotify_texts,
    format_mood_seed_text,
)

sns.set_theme(style="whitegrid", context="notebook")

SANITY_CHECK_TITLES: list[str] = [
    "The Hobbit",
    "Dracula",
    "Pride and Prejudice",
    "1984",
    "The Hunger Games",
    "The Little Prince",
    "Dune",
    "The Shining",
]


def plot_step3_diagnostics(
    cv_report: dict,
    sanity_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Generates diagnostic visualization of 5-fold CV results and iconic books in Valence–Energy space."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    rows = []
    model_labels = {
        "ridge_cv": "RidgeCV",
        "mlp_regressor": "MLP (256-64)",
        "knn_cosine": "k-NN (cosine)",
        "hybrid_ensemble": "Hybrid Ensemble",
    }
    for m_key, m_label in model_labels.items():
        if m_key not in cv_report["models"]:
            continue
        for feat, metrics in cv_report["models"][m_key]["per_feature"].items():
            rows.append({"Feature": feat, "Model": m_label, "Pearson r": metrics["pearson_r"]})
    perf_df = pd.DataFrame(rows)
    sns.barplot(data=perf_df, x="Feature", y="Pearson r", hue="Model", ax=axes[0], palette="Set2")
    axes[0].set_title(f"5-Fold CV (n={cv_report['n_bridge_samples']:,}): Text + VAD → Spotify Audio")
    axes[0].set_ylim(0, max(0.70, perf_df["Pearson r"].max() + 0.08))
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(title="Model", loc="upper right")

    if not sanity_df.empty:
        sc = axes[1].scatter(
            sanity_df["pred_valence"],
            sanity_df["pred_energy"],
            s=120,
            c=sanity_df["pred_acousticness"],
            cmap="viridis",
            edgecolors="black",
            linewidth=0.8,
        )
        cbar = fig.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.set_label("Predicted Acousticness")
        for idx_row, (_, row) in enumerate(sanity_df.iterrows()):
            short_title = row["title"] if len(row["title"]) <= 22 else row["title"][:20] + "…"
            is_right_side = row["pred_valence"] > float(sanity_df["pred_valence"].quantile(0.75))
            dx = -120 if is_right_side else 8
            dy = 10 if idx_row % 2 == 0 else -20
            axes[1].annotate(
                f"{short_title}\n({row['top_moods_short']})",
                (row["pred_valence"], row["pred_energy"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.2,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
            )
        axes[1].set_title("Iconic Books in Predicted Valence–Energy Space (v2)")
        axes[1].set_xlabel("Predicted Valence (Positivity)")
        axes[1].set_ylabel("Predicted Energy (Intensity)")
        axes[1].margins(0.26)
    else:
        axes[1].text(0.5, 0.5, "No sanity check titles found", ha="center", va="center")
        axes[1].set_axis_off()

    plt.tight_layout()
    out_path = output_dir / "05_step3_crossmodal_validation.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_step3_pipeline(force_recompute: bool = False) -> dict:
    """Executes the Step 3 v2 pipeline: BGE-base embeddings, forward & reverse cross-modal mappers."""
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"1/7 Loading cleaned datasets and '{DEFAULT_EMBEDDING_MODEL}' (device: {device})...")
    books_df = load_clean_goodreads()
    spotify_df = load_clean_spotify()
    muse_df = load_clean_muse()
    bridge_df = load_spotify_muse_bridge()
    model = load_embedding_model(DEFAULT_EMBEDDING_MODEL, device=device)

    print("2/7 Building empirical MuSe mood-seed profiles and embeddings...")
    seed_profiles = build_mood_seed_profiles(muse_df=muse_df, bridge_df=bridge_df)
    seed_profiles.to_parquet(MUSE_SEED_PROFILES_PATH, index=False)
    seed_texts = [format_mood_seed_text(s) for s in seed_profiles["seed"].tolist()]
    seed_embeddings = encode_or_load(
        texts=seed_texts,
        cache_path=MUSE_SEED_EMBEDDINGS_PATH,
        model=model,
        force_recompute=force_recompute,
        save_dtype=np.float32,
    )
    active_seeds = int(seed_profiles["use_for_book_projection"].sum())
    print(f"    Total MuSe seeds: {len(seed_profiles)} | Active clean mood anchors for books: {active_seeds}")

    print(f"3/7 Encoding books ({len(books_df):,}) and Spotify catalog ({len(spotify_df):,})...")
    book_texts = build_book_texts(books_df)
    book_embeddings = encode_or_load(
        texts=book_texts,
        cache_path=BOOK_EMBEDDINGS_PATH,
        model=model,
        force_recompute=force_recompute,
        save_dtype=np.float16,
    )

    spotify_texts = build_spotify_texts(spotify_df)
    spotify_text_embeddings = encode_or_load(
        texts=spotify_texts,
        cache_path=SPOTIFY_TEXT_EMBEDDINGS_PATH,
        model=model,
        force_recompute=force_recompute,
        save_dtype=np.float16,
    )

    print(f"4/7 Training & 5-fold CV forward mapper (Text+VAD -> Audio) on {len(bridge_df):,} bridged tracks...")
    bridge_texts = build_bridge_texts(bridge_df, include_genre=False)
    bridge_mood_embeddings = encode_texts(bridge_texts, model=model, show_progress_bar=True)

    mapper, spotify_audio_scaled, cv_report = train_and_validate_crossmodal_mapper(
        spotify_df=spotify_df,
        bridge_df=bridge_df,
        bridge_text_embeddings=bridge_mood_embeddings,
    )

    print(f"5/7 Training reverse mapper (Audio+Genre -> Mood Embedding) for all {len(spotify_df):,} Spotify tracks...")
    sp_pred_mood_fp16, reverse_cv = train_and_predict_track_mood_embeddings(
        spotify_df=spotify_df,
        bridge_df=bridge_df,
        bridge_mood_embeddings=bridge_mood_embeddings,
    )
    np.save(SPOTIFY_PRED_MOOD_PATH, sp_pred_mood_fp16)

    print("6/7 Calibrated projection of all books onto clean MuSe mood space & target audio prediction...")
    seed_sim_mean, seed_sim_std = fit_seed_calibration(book_embeddings, seed_embeddings)
    mapper.seed_sim_mean = seed_sim_mean
    mapper.seed_sim_std = seed_sim_std
    mapper.save(CROSSMODAL_MAPPER_PATH)
    np.save(SPOTIFY_AUDIO_SCALED_PATH, spotify_audio_scaled)

    book_mood_emb, book_pred_vad, book_top_seeds, book_top_weights = project_embeddings_to_mood_seeds(
        query_embeddings=book_embeddings,
        seed_embeddings=seed_embeddings,
        seed_profiles=seed_profiles,
        top_k=8,
        temperature=0.04,
        seed_sim_mean=seed_sim_mean,
        seed_sim_std=seed_sim_std,
    )
    book_pred_audio_raw = mapper.predict_raw(book_mood_emb, book_pred_vad)
    book_pred_audio_scaled = mapper.predict_scaled(book_mood_emb, book_pred_vad)

    profiles_df = pd.DataFrame(
        {
            "bookId": books_df["bookId"].values,
            "title": books_df["title"].values,
            "author": books_df["author"].values,
            "top_mood_seeds": book_top_seeds,
            "top_mood_weights": book_top_weights,
            "top_moods_text": [", ".join(seeds[:5]) for seeds in book_top_seeds],
        }
    )
    for i, vad_col in enumerate(VAD_COLUMNS):
        profiles_df[f"pred_{vad_col}"] = book_pred_vad[:, i]
    for i, feat in enumerate(AUDIO_TARGET_FEATURES):
        profiles_df[f"pred_{feat}"] = book_pred_audio_raw[:, i]
        profiles_df[f"pred_scaled_{feat}"] = book_pred_audio_scaled[:, i]
    profiles_df.to_parquet(BOOK_TARGET_PROFILES_PATH, index=False)

    print("7/7 Sanity checking iconic titles and rendering diagnostic figure...")
    sanity_rows = []
    for target_title in SANITY_CHECK_TITLES:
        matches = books_df[books_df["title"].str.lower() == target_title.lower()]
        if matches.empty:
            matches = books_df[books_df["title"].str.lower().str.startswith(target_title.lower())]
        if not matches.empty:
            idx = matches.index[0]
            row = profiles_df.iloc[idx]
            sanity_rows.append(
                {
                    "title": row["title"],
                    "author": row["author"],
                    "top_moods_short": ", ".join(row["top_mood_seeds"][:3]),
                    "top_moods_5": ", ".join(row["top_mood_seeds"][:5]),
                    "pred_valence": round(float(row["pred_valence"]), 3),
                    "pred_energy": round(float(row["pred_energy"]), 3),
                    "pred_acousticness": round(float(row["pred_acousticness"]), 3),
                    "pred_tempo": round(float(row["pred_tempo"]), 1),
                }
            )
    sanity_df = pd.DataFrame(sanity_rows)
    fig_path = plot_step3_diagnostics(cv_report=cv_report, sanity_df=sanity_df, output_dir=FIGURES_DIR)

    summary = {
        "version": "v2",
        "device_used": device,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "active_mood_anchors": active_seeds,
        "embedding_shapes": {
            "books": list(book_embeddings.shape),
            "spotify_text": list(spotify_text_embeddings.shape),
            "spotify_pred_mood": list(sp_pred_mood_fp16.shape),
            "spotify_audio_scaled": list(spotify_audio_scaled.shape),
            "muse_seeds": list(seed_embeddings.shape),
        },
        "cross_validation": cv_report,
        "reverse_mood_cv": reverse_cv,
        "sanity_check_books": sanity_rows,
        "figure": fig_path.relative_to(REPORTS_DIR.parent).as_posix(),
    }
    summary_path = REPORTS_DIR / "step3_crossmodal_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STEP 3 SUMMARY (v2) ===")
    for model_name, metrics in cv_report["models"].items():
        print(
            f"- {model_name:18s} | macro R² = {metrics['macro_r2']:.4f} | "
            f"macro Pearson r = {metrics['macro_pearson_r']:.4f}"
        )
    print(f"- Selected ensemble weights: {cv_report['selected_blend_weights']}")
    print(
        f"- Reverse Audio+Genre -> Mood CV cosine: {reverse_cv['mean_cv_cosine']:.4f} "
        f"(random baseline: {reverse_cv['random_baseline_cosine']:.4f}, lift: +{reverse_cv['lift_over_random']:.4f})"
    )
    print("\n--- Iconic Book Target Profiles (v2) ---")
    if not sanity_df.empty:
        print(
            sanity_df[["title", "top_moods_5", "pred_valence", "pred_energy", "pred_acousticness", "pred_tempo"]]
            .to_string(index=False)
        )
    return summary


if __name__ == "__main__":
    run_step3_pipeline()
