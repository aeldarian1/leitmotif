"""Izvršna skripta za Korak 5: ablacijska evaluacija, provjera filtara i kvalitativna analiza."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import FIGURES_DIR, REPORTS_DIR
from src.evaluation.benchmark import (
    run_ablation_benchmark,
    run_qualitative_case_studies,
    run_vocal_mode_evaluation,
)
from src.evaluation.plots import plot_ablation_comparison, plot_pareto_and_case_studies
from src.models.recommender import BookMusicRecommender


def _export_qualitative_markdown(cases: list[dict], out_path: Path) -> None:
    lines = [
        "# Leitmotif — Qualitative Case Studies on Iconic Literary Titles",
        "",
        "Each title is evaluated in both **instrumental** (`instrumentalness >= 0.5`) and **vocal** (`instrumentalness < 0.5`) filter modes.",
        "",
    ]
    for c in cases:
        info = c["book_info"]
        ta = info["target_audio"]
        lines.append(f"## {info['title']} — *{info['author']}*")
        lines.append(
            f"- **Genres:** {info['genres'][:140]}\n"
            f"- **Detected Emotions (MuSe):** `{', '.join(info['top_moods'])}`\n"
            f"- **Target Audio Profile:** `valence={ta['valence']:.2f}`, `energy={ta['energy']:.2f}`, "
            f"`acousticness={ta['acousticness']:.2f}`, `tempo={ta['tempo']:.0f} BPM`"
        )
        lines.append("")
        for label, key in [("Instrumental Recommendations (Top-5)", "instrumental_top"), ("Vocal Recommendations (Top-5)", "vocal_top")]:
            lines.append(f"### {label}")
            lines.append("| # | Track | Artist | Genre | Instr. | Val. | Eng. | Aco. | Explanation |")
            lines.append("|---:|---|---|---|---:|---:|---:|---:|---|")
            for r in c[key]:
                exp = str(r["explanation"]).replace("|", "/")
                lines.append(
                    f"| {r['rank']} | {r['track_name']} | {r['artists']} | {r['track_genre']} | "
                    f"{r['instrumentalness']:.2f} | {r['valence']:.2f} | {r['energy']:.2f} | "
                    f"{r['acousticness']:.2f} | {exp} |"
                )
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_step5_evaluation(n_books: int = 100, top_k: int = 10) -> dict:
    """Pokreće potpuni Korak 5 evaluacijski cjevovod i sprema izvještaje i grafikone."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Učitavanje sustava preporuka...")
    recommender = BookMusicRecommender()

    print(f"2/4 Pokretanje ablacijskog benchmarka ({n_books} stratificiranih knjiga × 6 strategija, Top-{top_k})...")
    ablation_df, book_indices = run_ablation_benchmark(
        recommender=recommender,
        n_books=n_books,
        top_k=top_k,
        vocal_mode="all",
    )

    print("3/4 Evaluacija stabilnosti kroz sva 3 načina filtriranja (all / instrumental / vocal)...")
    modes_df = run_vocal_mode_evaluation(recommender=recommender, book_indices=book_indices, top_k=top_k)

    print("4/4 Kvalitativna evaluacija na 8 poznatih naslova i generiranje grafikona...")
    case_studies = run_qualitative_case_studies(recommender=recommender, top_k=5)

    fig_ablation = plot_ablation_comparison(ablation_df, output_dir=FIGURES_DIR)
    fig_pareto = plot_pareto_and_case_studies(ablation_df, case_studies, output_dir=FIGURES_DIR)

    qual_md_path = REPORTS_DIR / "step5_qualitative_cases.md"
    _export_qualitative_markdown(case_studies, qual_md_path)

    report = {
        "n_books_evaluated": len(book_indices),
        "top_k": top_k,
        "ablation_results": ablation_df.to_dict(orient="records"),
        "vocal_mode_results": modes_df.to_dict(orient="records"),
        "figures": [
            fig_ablation.relative_to(REPORTS_DIR.parent).as_posix(),
            fig_pareto.relative_to(REPORTS_DIR.parent).as_posix(),
        ],
        "qualitative_report_md": qual_md_path.relative_to(REPORTS_DIR.parent).as_posix(),
    }
    metrics_path = REPORTS_DIR / "step5_evaluation_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== ABLACIJSKA USPOREDBA (100 knjiga, Top-10, način: ALL) ===")
    cols_show = [
        "strategy",
        "audio_cosine",
        "semantic_sim",
        "mae_valence",
        "mae_energy",
        "ild_semantic",
        "unique_genres",
        "unique_artists",
        "personalization",
        "unique_tracks_recommended",
    ]
    print(ablation_df[cols_show].to_string(index=False))

    print("\n=== USPOREDBA NAČINA FILTRIRANJA (naš sustav: Hybrid + MMR) ===")
    mode_cols = [
        "vocal_mode",
        "filter_compliance",
        "audio_cosine",
        "semantic_sim",
        "ild_semantic",
        "unique_genres",
        "unique_artists",
        "personalization",
        "unique_tracks_recommended",
    ]
    print(modes_df[mode_cols].to_string(index=False))
    print(f"\n- Metrike spremljene u: {metrics_path}")
    print(f"- Kvalitativni izvještaj: {qual_md_path}")
    print(f"- Grafikoni: {fig_ablation}, {fig_pareto}")
    return report


if __name__ == "__main__":
    run_step5_evaluation()
