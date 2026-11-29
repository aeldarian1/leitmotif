"""Step 2 CLI entrypoint: raw data profiling, cleaning, bridge construction, and EDA plots."""

from __future__ import annotations

import json

import pandas as pd

from src.config import (
    EXTENDED_SPOTIFY_MIN_POPULARITY,
    FIGURES_DIR,
    GOODREADS_CLEAN_PATH,
    GOODREADS_COVERS_PATH,
    MUSE_CLEAN_PATH,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SPOTIFY_CLEAN_PATH,
    SPOTIFY_MUSE_BRIDGE_PATH,
)
from src.data.eda import (
    build_eda_summary_dict,
    plot_goodreads_eda,
    plot_muse_and_bridge_eda,
    plot_spotify_audio_distributions,
    plot_spotify_correlations_and_instrumental,
    summarize_missing_values,
)
from src.data.loaders import (
    load_raw_goodreads,
    load_raw_muse,
    load_raw_spotify,
    load_raw_spotify_extended,
)
from src.data.preprocessing import (
    build_spotify_muse_bridge,
    clean_goodreads,
    clean_muse,
    clean_spotify,
    normalize_key,
)


def _merge_spotify_with_extended(
    raw_spotify: pd.DataFrame,
    raw_extended: pd.DataFrame | None,
    clean_mu: pd.DataFrame,
    min_ext_popularity: int = EXTENDED_SPOTIFY_MIN_POPULARITY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combines the 114k base catalog with high-popularity and MuSe-matched extended tracks.

    Returns:
        combined_catalog_raw: Raw Spotify rows selected for the recommendation catalog.
        bridge_source_raw: Raw Spotify rows covering all potential MuSe matches (including
            lower-popularity MuSe-matched tracks so the cross-modal regressor maximizes training data).
    """
    if raw_extended is None or raw_extended.empty:
        return raw_spotify, raw_spotify

    muse_ids = set(clean_mu["spotify_id"].dropna().astype(str))
    muse_pairs = set(
        zip(
            clean_mu["track"].map(normalize_key),
            clean_mu["artist"].map(normalize_key),
        )
    )

    ext_id_match = raw_extended["track_id"].astype(str).isin(muse_ids)
    ext_pop_keep = pd.to_numeric(raw_extended["popularity"], errors="coerce").fillna(0) >= min_ext_popularity

    # Check normalized (track, artist) overlap only for non-id-matched extended rows with popularity >= 5
    ext_pop_mid = pd.to_numeric(raw_extended["popularity"], errors="coerce").fillna(0) >= 5
    candidate_pair_idx = raw_extended.index[~ext_id_match & ext_pop_mid]
    ext_pair_match = pd.Series(False, index=raw_extended.index)
    if len(candidate_pair_idx) > 0:
        sub_t = raw_extended.loc[candidate_pair_idx, "track_name"].map(normalize_key)
        sub_a = raw_extended.loc[candidate_pair_idx, "artists"].map(normalize_key)
        ext_pair_match.loc[candidate_pair_idx] = [
            (t, a) in muse_pairs for t, a in zip(sub_t.tolist(), sub_a.tolist())
        ]

    ext_muse_keep = ext_id_match | ext_pair_match
    ext_selected = raw_extended[ext_pop_keep | ext_muse_keep].copy()

    print(
        f"    Extended Spotify (2.17M): selected {len(ext_selected):,} curated tracks "
        f"(popularity >= {min_ext_popularity}: {int(ext_pop_keep.sum()):,}, "
        f"MuSe-matched: {int(ext_muse_keep.sum()):,})"
    )
    combined = pd.concat([raw_spotify, ext_selected], ignore_index=True)
    return combined, combined


def run_step2_pipeline() -> dict:
    """Executes the complete Step 2 data cleaning and EDA pipeline."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading raw datasets...")
    raw_goodreads = load_raw_goodreads()
    raw_spotify_base = load_raw_spotify()
    raw_spotify_ext = load_raw_spotify_extended()
    raw_muse = load_raw_muse()

    print("\n--- Missing values in core raw datasets ---")
    for name, df in [("Goodreads", raw_goodreads), ("Spotify (base)", raw_spotify_base), ("MuSe", raw_muse)]:
        miss = summarize_missing_values(df)
        print(f"\n[{name}] shape={df.shape}, columns_with_nulls={len(miss)}")
        if not miss.empty:
            print(miss.head(10).to_string())

    print("\n2/5 Cleaning datasets...")
    clean_gr, gr_report = clean_goodreads(raw_goodreads)
    clean_mu, mu_report = clean_muse(raw_muse)

    raw_spotify_combined, _ = _merge_spotify_with_extended(
        raw_spotify=raw_spotify_base,
        raw_extended=raw_spotify_ext,
        clean_mu=clean_mu,
    )
    clean_sp, sp_report = clean_spotify(raw_spotify_combined)

    print("\n3/5 Building Spotify–MuSe emotional bridge...")
    bridge_df, bridge_stats = build_spotify_muse_bridge(clean_sp, clean_mu)

    print("\n4/5 Saving cleaned Parquet tables to data/processed/...")
    clean_gr.to_parquet(GOODREADS_CLEAN_PATH, index=False)
    if "coverImg" in raw_goodreads.columns:
        covers_df = (
            raw_goodreads[["bookId", "coverImg"]]
            .dropna()
            .drop_duplicates(subset=["bookId"], keep="first")
        )
        clean_gr[["bookId"]].merge(covers_df, on="bookId", how="inner").to_parquet(
            GOODREADS_COVERS_PATH, index=False
        )
    clean_sp.to_parquet(SPOTIFY_CLEAN_PATH, index=False)
    clean_mu.to_parquet(MUSE_CLEAN_PATH, index=False)
    bridge_df.to_parquet(SPOTIFY_MUSE_BRIDGE_PATH, index=False)

    print("5/5 Generating EDA figures in reports/figures/...")
    fig_paths = [
        plot_goodreads_eda(raw_goodreads, clean_gr, FIGURES_DIR),
        plot_spotify_audio_distributions(clean_sp, FIGURES_DIR),
        plot_spotify_correlations_and_instrumental(clean_sp, FIGURES_DIR),
        plot_muse_and_bridge_eda(clean_mu, bridge_df, FIGURES_DIR),
    ]

    summary = build_eda_summary_dict(
        raw_goodreads=raw_goodreads,
        clean_goodreads_df=clean_gr,
        raw_spotify=raw_spotify_combined,
        clean_spotify_df=clean_sp,
        raw_muse=raw_muse,
        clean_muse_df=clean_mu,
        bridge_df=bridge_df,
        bridge_stats=bridge_stats,
        reports=[gr_report.to_dict(), sp_report.to_dict(), mu_report.to_dict()],
    )
    summary["figures"] = [p.relative_to(PROCESSED_DATA_DIR.parent.parent).as_posix() for p in fig_paths]

    summary_path = REPORTS_DIR / "step2_eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STEP 2 SUMMARY (v2) ===")
    for rep in summary["cleaning_reports"]:
        print(
            f"- {rep['dataset_name']}: {rep['initial_rows']:,} -> {rep['final_rows']:,} "
            f"({rep['retention_pct']}% retained)"
        )
        for st in rep["steps"]:
            print(f"    • {st['step']}: {st['rows_remaining']:,}")
    print(
        f"- Spotify–MuSe bridge: {bridge_stats['total_bridge_rows']:,} matched tracks "
        f"(by spotify_id: {bridge_stats['matched_by_spotify_id']:,}, "
        f"by (track, artist): {bridge_stats['matched_by_track_artist']:,})"
    )
    print(
        f"- Spotify catalog split: {summary['spotify']['instrumental_tracks']:,} instrumental "
        f"({summary['spotify']['instrumental_pct']}%) | {summary['spotify']['vocal_tracks']:,} vocal"
    )
    print(f"- Summary written to: {summary_path}")
    return summary


if __name__ == "__main__":
    run_step2_pipeline()
