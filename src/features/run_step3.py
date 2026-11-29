"""Step 3 CLI entrypoint (v3): Cleaned book texts, BGE-base embeddings, PyTorch Contrastive Dual-Encoder, and 5-fold CV."""

from __future__ import annotations

import argparse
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
    BOOK_JOINT_EMBEDDINGS_PATH,
    BOOK_TARGET_PROFILES_PATH,
    CROSSMODAL_MAPPER_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DUAL_ENCODER_MODEL_PATH,
    DUAL_ENCODER_PREPROC_PATH,
    EMBEDDINGS_DIR,
    FIGURES_DIR,
    JOINT_EMBEDDING_DIM,
    MUSE_SEED_EMBEDDINGS_PATH,
    MUSE_SEED_PROFILES_PATH,
    REPORTS_DIR,
    SPOTIFY_AUDIO_SCALED_PATH,
    SPOTIFY_JOINT_EMBEDDINGS_PATH,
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
    evaluate_audio_predictions,
    fit_seed_calibration,
    project_embeddings_to_mood_seeds,
    train_and_predict_track_mood_embeddings,
    train_and_validate_crossmodal_mapper,
)
from src.features.dual_encoder import (
    predict_dual_encoder_mood,
    predict_dual_encoder_music,
    save_dual_encoder_checkpoint,
    train_and_evaluate_dual_encoder_cv,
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
    dual_report: dict,
    sanity_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Generates a 3-panel diagnostic figure: 5-fold CV audio r, held-out retrieval benchmark, and iconic books."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.2))

    # Panel 1: 5-Fold CV Forward Audio Prediction (Pearson r)
    rows = []
    model_labels = {
        "ridge_cv": "RidgeCV",
        "mlp_regressor": "MLP (256-64)",
        "knn_cosine": "k-NN (cosine)",
        "pytorch_dual_encoder": "PyTorch Dual-Enc",
        "hybrid_ensemble": "Hybrid Ensemble",
    }
    for m_key, m_label in model_labels.items():
        if m_key not in cv_report["models"]:
            continue
        for feat, metrics in cv_report["models"][m_key]["per_feature"].items():
            rows.append({"Feature": feat, "Model": m_label, "Pearson r": metrics["pearson_r"]})
    perf_df = pd.DataFrame(rows)
    sns.barplot(data=perf_df, x="Feature", y="Pearson r", hue="Model", ax=axes[0], palette="Set2")
    axes[0].set_title(f"5-Fold CV (n={cv_report['n_bridge_samples']:,}): Mood+VAD → Audio")
    axes[0].set_ylim(0, max(0.70, perf_df["Pearson r"].max() + 0.09))
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].legend(title="Model", loc="upper right", fontsize=8)

    # Panel 2: Zero-Leakage Held-Out Cross-Modal Retrieval Benchmark (5-Fold OOF)
    ret = dual_report.get("heldout_retrieval_benchmark", {})
    ret_labels = [
        ("random_baseline", "Random"),
        ("bge_text_only", "v1/v2 BGE Text"),
        ("v2_reverse_ridge", "v2 Reverse Ridge"),
        ("v3_pytorch_dual_encoder", "v3 PyTorch Dual-Enc"),
    ]
    ret_rows = []
    for key, label in ret_labels:
        m = ret.get(key)
        if not m:
            continue
        ret_rows.append({"Method": label, "Metric": "Mood Precision@10", "Score": m["mood_precision@10"]})
        ret_rows.append({"Method": label, "Metric": "Exact Recall@100", "Score": m["exact_recall@100"]})
        ret_rows.append({"Method": label, "Metric": "Cosine Lift (+)", "Score": max(m["cosine_lift"], 0.0)})
    ret_df = pd.DataFrame(ret_rows)
    if not ret_df.empty:
        sns.barplot(data=ret_df, x="Method", y="Score", hue="Metric", ax=axes[1], palette="viridis")
        axes[1].set_title("Zero-Leakage Held-Out Retrieval (5-Fold OOF)")
        axes[1].set_ylim(0, min(1.05, ret_df["Score"].max() + 0.14))
        axes[1].tick_params(axis="x", rotation=14)
        axes[1].legend(title="Retrieval Metric", loc="upper left", fontsize=8.5)
        for p in axes[1].patches:
            h = p.get_height()
            if h > 0.005:
                axes[1].annotate(
                    f"{h:.2f}",
                    (p.get_x() + p.get_width() / 2.0, h),
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    xytext=(0, 2),
                    textcoords="offset points",
                )
    else:
        axes[1].text(0.5, 0.5, "No retrieval benchmark data", ha="center", va="center")
        axes[1].set_axis_off()

    # Panel 3: Iconic Books in Predicted Valence-Energy Space
    if not sanity_df.empty:
        sc = axes[2].scatter(
            sanity_df["pred_valence"],
            sanity_df["pred_energy"],
            s=120,
            c=sanity_df["pred_acousticness"],
            cmap="viridis",
            edgecolors="black",
            linewidth=0.8,
        )
        cbar = fig.colorbar(sc, ax=axes[2], fraction=0.046, pad=0.04)
        cbar.set_label("Predicted Acousticness")
        # Custom non-overlapping offsets per title
        custom_offsets = {
            "Pride and Prejudice": (-128, -28),
            "The Hunger Games": (8, 8),
            "Dune": (10, 6),
            "1984": (10, -14),
            "The Hobbit": (12, 14),
            "Dracula": (12, -16),
            "The Little Prince": (10, -10),
            "The Shining": (10, -26),
        }
        for idx_row, (_, row) in enumerate(sanity_df.iterrows()):
            short_title = row["title"] if len(row["title"]) <= 22 else row["title"][:20] + "…"
            dx, dy = (10, 10 if idx_row % 2 == 0 else -18)
            for prefix, offset in custom_offsets.items():
                if str(row["title"]).startswith(prefix):
                    dx, dy = offset
                    break
            axes[2].annotate(
                f"{short_title}\n({row['top_moods_short']})",
                (row["pred_valence"], row["pred_energy"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.0,
                arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.6, "alpha": 0.7},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
            )
        axes[2].set_title("Iconic Books in Valence–Energy Space (v3)")
        axes[2].set_xlabel("Predicted Valence (Positivity)")
        axes[2].set_ylabel("Predicted Energy (Intensity)")
        axes[2].margins(0.28)
    else:
        axes[2].text(0.5, 0.5, "No sanity check titles found", ha="center", va="center")
        axes[2].set_axis_off()

    plt.tight_layout()
    out_path = output_dir / "05_step3_crossmodal_validation.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_step3_pipeline(
    force_recompute: bool = False,
    force_recompute_books: bool = False,
) -> dict:
    """Executes the Step 3 v3 pipeline: cleaned books, BGE-base, PyTorch Dual-Encoder, and 5-fold CV."""
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"1/8 Loading cleaned datasets and '{DEFAULT_EMBEDDING_MODEL}' (device: {device})...")
    books_df = load_clean_goodreads()
    spotify_df = load_clean_spotify()
    muse_df = load_clean_muse()
    bridge_df = load_spotify_muse_bridge()
    model = load_embedding_model(DEFAULT_EMBEDDING_MODEL, device=device)

    print("2/8 Building empirical MuSe mood-seed profiles and embeddings...")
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
    print(f"    Total MuSe seeds: {len(seed_profiles)} | Active clean mood anchors: {active_seeds}")

    print(f"3/8 Encoding cleaned books ({len(books_df):,}) and loading/encoding Spotify catalog ({len(spotify_df):,})...")
    book_texts = build_book_texts(books_df)
    book_embeddings = encode_or_load(
        texts=book_texts,
        cache_path=BOOK_EMBEDDINGS_PATH,
        model=model,
        force_recompute=(force_recompute or force_recompute_books),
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

    print(f"4/8 Training & 5-fold CV forward mapper (Text+VAD -> Audio) on {len(bridge_df):,} bridged tracks...")
    bridge_texts = build_bridge_texts(bridge_df, include_genre=False)
    bridge_mood_embeddings = encode_texts(bridge_texts, model=model, show_progress_bar=True)

    mapper, spotify_audio_scaled, cv_report = train_and_validate_crossmodal_mapper(
        spotify_df=spotify_df,
        bridge_df=bridge_df,
        bridge_text_embeddings=bridge_mood_embeddings,
    )

    print(f"5/8 Training v2 baseline reverse Ridge mapper (Audio+Genre -> 768D Mood) for comparison...")
    sp_pred_mood_fp16, reverse_cv, oof_ridge_pred_mood = train_and_predict_track_mood_embeddings(
        spotify_df=spotify_df,
        bridge_df=bridge_df,
        bridge_mood_embeddings=bridge_mood_embeddings,
        return_oof=True,
    )
    np.save(SPOTIFY_PRED_MOOD_PATH, sp_pred_mood_fp16)

    print(
        f"6/8 Training & 5-fold CV PyTorch Contrastive Dual-Encoder ({JOINT_EMBEDDING_DIM}D InfoNCE + Audio/Mode) on {device}..."
    )
    sp_id_to_idx = pd.Series(np.arange(len(spotify_df)), index=spotify_df["track_id"].astype(str))
    bridge_sp_indices = sp_id_to_idx.loc[bridge_df["track_id"].astype(str)].to_numpy(dtype=np.int64)
    bridge_song_text_embeddings = spotify_text_embeddings[bridge_sp_indices].astype(np.float32, copy=False)
    y_bridge_audio_scaled = mapper.audio_scaler.transform(
        bridge_df[AUDIO_TARGET_FEATURES].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    dual_model, dual_preproc, oof_dual_audio, dual_report = train_and_evaluate_dual_encoder_cv(
        spotify_df=spotify_df,
        bridge_df=bridge_df,
        bridge_mood_embeddings=bridge_mood_embeddings,
        bridge_song_text_embeddings=bridge_song_text_embeddings,
        y_bridge_audio_scaled=y_bridge_audio_scaled,
        oof_ridge_pred_mood=oof_ridge_pred_mood,
        n_splits=5,
        joint_dim=JOINT_EMBEDDING_DIM,
        epochs=28,
        device=device,
    )
    # Record PyTorch Dual-Encoder's OOF forward audio prediction alongside sklearn models
    cv_report["models"]["pytorch_dual_encoder"] = evaluate_audio_predictions(
        y_bridge_audio_scaled, oof_dual_audio, mapper.audio_scaler, AUDIO_TARGET_FEATURES
    )

    save_dual_encoder_checkpoint(dual_model, DUAL_ENCODER_MODEL_PATH)
    dual_preproc.save(DUAL_ENCODER_PREPROC_PATH)

    print(f"7/8 Projecting all {len(books_df):,} books and {len(spotify_df):,} Spotify tracks into {JOINT_EMBEDDING_DIM}D joint space...")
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

    # Project all books through PyTorch Mood Tower -> (39371, 256)
    book_mood_x = dual_preproc.transform_mood(book_mood_emb, book_pred_vad)
    book_joint_emb, _, book_pred_mode_prob = predict_dual_encoder_mood(dual_model, book_mood_x, device=device)
    np.save(BOOK_JOINT_EMBEDDINGS_PATH, book_joint_emb.astype(np.float16))

    # Project all 268,954 Spotify tracks through PyTorch Music Tower in chunks -> (268954, 256)
    n_sp = len(spotify_df)
    sp_joint_fp16 = np.empty((n_sp, JOINT_EMBEDDING_DIM), dtype=np.float16)
    chunk_size = 32_768
    for start in range(0, n_sp, chunk_size):
        end = min(start + chunk_size, n_sp)
        ag_chunk = dual_preproc.transform_song_audio_genre(spotify_df.iloc[start:end])
        st_chunk = spotify_text_embeddings[start:end].astype(np.float32, copy=False)
        z_chunk = predict_dual_encoder_music(dual_model, ag_chunk, st_chunk, device=device)
        sp_joint_fp16[start:end] = z_chunk.astype(np.float16)
    np.save(SPOTIFY_JOINT_EMBEDDINGS_PATH, sp_joint_fp16)

    profiles_df = pd.DataFrame(
        {
            "bookId": books_df["bookId"].values,
            "title": books_df["title"].values,
            "author": books_df["author"].values,
            "top_mood_seeds": book_top_seeds,
            "top_mood_weights": book_top_weights,
            "top_moods_text": [", ".join(seeds[:5]) for seeds in book_top_seeds],
            "pred_mode_major_prob": book_pred_mode_prob,
        }
    )
    for i, vad_col in enumerate(VAD_COLUMNS):
        profiles_df[f"pred_{vad_col}"] = book_pred_vad[:, i]
    for i, feat in enumerate(AUDIO_TARGET_FEATURES):
        profiles_df[f"pred_{feat}"] = book_pred_audio_raw[:, i]
        profiles_df[f"pred_scaled_{feat}"] = book_pred_audio_scaled[:, i]
    profiles_df.to_parquet(BOOK_TARGET_PROFILES_PATH, index=False)

    print("8/8 Sanity checking iconic titles and rendering diagnostic figure...")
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
                    "pred_mode_major_prob": round(float(row["pred_mode_major_prob"]), 3),
                }
            )
    sanity_df = pd.DataFrame(sanity_rows)
    fig_path = plot_step3_diagnostics(
        cv_report=cv_report,
        dual_report=dual_report,
        sanity_df=sanity_df,
        output_dir=FIGURES_DIR,
    )

    summary = {
        "version": "v3",
        "device_used": device,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "active_mood_anchors": active_seeds,
        "embedding_shapes": {
            "books": list(book_embeddings.shape),
            "book_joint": list(book_joint_emb.shape),
            "spotify_text": list(spotify_text_embeddings.shape),
            "spotify_joint": list(sp_joint_fp16.shape),
            "spotify_pred_mood": list(sp_pred_mood_fp16.shape),
            "spotify_audio_scaled": list(spotify_audio_scaled.shape),
            "muse_seeds": list(seed_embeddings.shape),
        },
        "cross_validation": cv_report,
        "reverse_mood_cv": reverse_cv,
        "dual_encoder": dual_report,
        "sanity_check_books": sanity_rows,
        "figure": fig_path.relative_to(REPORTS_DIR.parent).as_posix(),
    }
    summary_path = REPORTS_DIR / "step3_crossmodal_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STEP 3 SUMMARY (v3) ===")
    for model_name, metrics in cv_report["models"].items():
        print(
            f"- {model_name:20s} | macro R² = {metrics['macro_r2']:.4f} | "
            f"macro Pearson r = {metrics['macro_pearson_r']:.4f}"
        )
    print(f"- Selected sklearn blend weights: {cv_report['selected_blend_weights']}")
    print(f"- Dual-Encoder OOF major/minor mode accuracy: {dual_report['oof_mode_accuracy']:.4f}")
    print("\n--- Zero-Leakage Held-Out Retrieval Benchmark (5-Fold OOF) ---")
    for name, m in dual_report["heldout_retrieval_benchmark"].items():
        print(
            f"- {name:24s} | Mood P@10={m['mood_precision@10']:.4f} | NDCG@10={m['mood_ndcg@10']:.4f} | "
            f"Exact R@50={m['exact_recall@50']:.4f} | R@100={m['exact_recall@100']:.4f} | "
            f"MedRank%={m['exact_median_rank_pct']:.1f}% | CosLift=+{m['cosine_lift']:.4f} | VAD MAE={m['vad_retrieval_mae@10']:.3f}"
        )
    print("\n--- Iconic Book Target Profiles (v3) ---")
    if not sanity_df.empty:
        print(
            sanity_df[
                ["title", "top_moods_5", "pred_valence", "pred_energy", "pred_acousticness", "pred_mode_major_prob"]
            ].to_string(index=False)
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Leitmotif Step 3 (v3) pipeline.")
    parser.add_argument("--force", action="store_true", help="Recompute all cached embeddings.")
    parser.add_argument(
        "--recompute-books",
        action="store_true",
        help="Recompute book embeddings (after blurb cleaning / setting updates) while keeping Spotify text cache.",
    )
    args = parser.parse_args()
    run_step3_pipeline(force_recompute=args.force, force_recompute_books=args.recompute_books)
