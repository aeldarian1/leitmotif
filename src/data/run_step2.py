"""Izvršna skripta za Korak 2: učitavanje, čišćenje, spajanje i EDA vizualizacije."""

from __future__ import annotations

import json

from src.config import (
    FIGURES_DIR,
    GOODREADS_CLEAN_PATH,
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
from src.data.loaders import load_raw_goodreads, load_raw_muse, load_raw_spotify
from src.data.preprocessing import (
    build_spotify_muse_bridge,
    clean_goodreads,
    clean_muse,
    clean_spotify,
)


def run_step2_pipeline() -> dict:
    """Pokreće potpuni Korak 2 cjevovod: profiliranje, čišćenje, spremanje i vizualizacije."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Učitavanje izvornih skupova podataka...")
    raw_goodreads = load_raw_goodreads()
    raw_spotify = load_raw_spotify()
    raw_muse = load_raw_muse()

    print("\n--- Nedostajuće vrijednosti u izvornim skupovima ---")
    for name, df in [("Goodreads", raw_goodreads), ("Spotify", raw_spotify), ("MuSe", raw_muse)]:
        miss = summarize_missing_values(df)
        print(f"\n[{name}] dimenzije={df.shape}, stupci s nedostajućim vrijednostima={len(miss)}")
        if not miss.empty:
            print(miss.head(10).to_string())

    print("\n2/5 Čišćenje skupova podataka...")
    clean_gr, gr_report = clean_goodreads(raw_goodreads)
    clean_sp, sp_report = clean_spotify(raw_spotify)
    clean_mu, mu_report = clean_muse(raw_muse)

    print("\n3/5 Izgradnja Spotify–MuSe emocionalnog mosta...")
    bridge_df, bridge_stats = build_spotify_muse_bridge(clean_sp, clean_mu)

    print("\n4/5 Spremanje očišćenih skupova u Parquet format (data/processed/)...")
    clean_gr.to_parquet(GOODREADS_CLEAN_PATH, index=False)
    clean_sp.to_parquet(SPOTIFY_CLEAN_PATH, index=False)
    clean_mu.to_parquet(MUSE_CLEAN_PATH, index=False)
    bridge_df.to_parquet(SPOTIFY_MUSE_BRIDGE_PATH, index=False)

    print("5/5 Generiranje EDA vizualizacija (reports/figures/)...")
    fig_paths = [
        plot_goodreads_eda(raw_goodreads, clean_gr, FIGURES_DIR),
        plot_spotify_audio_distributions(clean_sp, FIGURES_DIR),
        plot_spotify_correlations_and_instrumental(clean_sp, FIGURES_DIR),
        plot_muse_and_bridge_eda(clean_mu, bridge_df, FIGURES_DIR),
    ]

    summary = build_eda_summary_dict(
        raw_goodreads=raw_goodreads,
        clean_goodreads_df=clean_gr,
        raw_spotify=raw_spotify,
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

    print("\n=== SAŽETAK KORAKA 2 ===")
    for rep in summary["cleaning_reports"]:
        print(
            f"- {rep['dataset_name']}: {rep['initial_rows']:,} -> {rep['final_rows']:,} "
            f"({rep['retention_pct']}% zadržano)"
        )
        for st in rep["steps"]:
            print(f"    • {st['step']}: {st['rows_remaining']:,}")
    print(
        f"- Spotify–MuSe most: {bridge_stats['total_bridge_rows']:,} spojenih pjesama "
        f"(po spotify_id: {bridge_stats['matched_by_spotify_id']:,}, "
        f"po (track, artist): {bridge_stats['matched_by_track_artist']:,})"
    )
    print(f"- Sažetak spremljen u: {summary_path}")
    return summary


if __name__ == "__main__":
    run_step2_pipeline()
