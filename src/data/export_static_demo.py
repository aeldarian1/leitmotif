"""Export a self-contained static GitHub Pages showcase bundle in docs/.

Precomputes recommendations across 100 iconic books and 3 custom-text presets in all
three filter modes (instrumental, vocal, all), along with evaluation metrics and figures.

Usage:
    python -m src.data.export_static_demo
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import FIGURES_DIR, GOODREADS_COVERS_PATH, PROJECT_ROOT, REPORTS_DIR
from src.models.filtering import MusicFilterConfig
from src.models.ranking import RankingConfig
from src.models.recommender import BookMusicRecommender, RecommendationResult

DOCS_DIR: Path = PROJECT_ROOT / "docs"
STATIC_SRC_DIR: Path = PROJECT_ROOT / "app" / "static"

ICONIC_PRIORITY_TITLES: list[str] = [
    "Dracula",
    "1984",
    "The Little Prince",
    "The Hobbit, or There and Back Again",
    "Dune",
    "The Hunger Games",
    "The Shining",
    "Pride and Prejudice",
    "Frankenstein",
    "Crime and Punishment",
    "The Great Gatsby",
    "To Kill a Mockingbird",
    "Harry Potter and the Sorcerer's Stone",
    "The Catcher in the Rye",
    "Brave New World",
    "Fahrenheit 451",
    "Jane Eyre",
    "Wuthering Heights",
    "The Picture of Dorian Gray",
    "The Alchemist",
    "Gone Girl",
    "The Da Vinci Code",
    "Murder on the Orient Express",
    "The Name of the Wind",
    "Ender's Game",
    "The Hitchhiker's Guide to the Galaxy",
    "Meditations",
    "The Fault in Our Stars",
    "The Book Thief",
    "The Lord of the Rings",
]

CUSTOM_PRESETS: dict[str, dict[str, str]] = {
    "cyberpunk": {
        "title": "Nocturne of the Glass City",
        "genres": "Cyberpunk, Noir, Mystery, Science Fiction",
        "description": (
            "In a rain-drenched neon metropolis where memories are traded like contraband, "
            "a solitary detective hunts a vanished composer through misty rooftops, lonely jazz clubs, "
            "and shadowy corporate towers."
        ),
    },
    "cozy": {
        "title": "The Lantern Maker's Valley",
        "genres": "Fantasy, Cozy, Adventure, Folklore",
        "description": (
            "In a quiet mountain village surrounded by golden autumn forests, an apprentice lantern maker "
            "discovers ancient music boxes that rekindle forgotten stories, warm friendships, and gentle magic."
        ),
    },
    "gothic": {
        "title": "The Belltower of Ashmoor",
        "genres": "Gothic, Horror, Mystery, Historical Fiction",
        "description": (
            "During a freezing winter storm on the northern cliffs, an archivist arrives at a crumbling abbey "
            "to catalog forbidden manuscripts and uncovers an eerie choral melody echoing from beneath the crypt."
        ),
    },
}


def _pack_recommendation_result(res: RecommendationResult) -> dict[str, Any]:
    recs = res.recommendations
    tracks = []
    for _, row in recs.iterrows():
        tracks.append(
            {
                "rank": int(row["rank"]),
                "track_id": str(row["track_id"]),
                "track_name": str(row["track_name"]),
                "artists": str(row["artists"]),
                "album_name": str(row["album_name"]),
                "track_genre": str(row["track_genre"]),
                "genres_text": str(row["genres_text"]),
                "popularity": int(row["popularity"]),
                "instrumentalness": round(float(row["instrumentalness"]), 3),
                "is_instrumental": bool(float(row["instrumentalness"]) >= res.filter_config.instrumental_threshold),
                "valence": round(float(row["valence"]), 3),
                "energy": round(float(row["energy"]), 3),
                "acousticness": round(float(row["acousticness"]), 3),
                "danceability": round(float(row["danceability"]), 3),
                "tempo": round(float(row["tempo"]), 1),
                "audio_score": round(float(row["audio_score"]), 3),
                "semantic_score": round(float(row["semantic_score"]), 3),
                "audio_cosine": round(float(row["audio_cosine"]), 3),
                "semantic_raw": round(float(row["semantic_raw"]), 3),
                "final_score": round(float(row["final_score"]), 3),
                "explanation": str(row["explanation"]),
                "spotify_url": f"https://open.spotify.com/track/{row['track_id']}",
                "embed_url": f"https://open.spotify.com/embed/track/{row['track_id']}?utm_source=generator&theme=0",
            }
        )
    summary = {
        "mean_valence": round(float(recs["valence"].mean()), 3),
        "mean_energy": round(float(recs["energy"].mean()), 3),
        "mean_acousticness": round(float(recs["acousticness"].mean()), 3),
        "mean_danceability": round(float(recs["danceability"].mean()), 3),
        "mean_tempo": round(float(recs["tempo"].mean()), 1),
        "mean_audio_cosine": round(float(recs["audio_cosine"].mean()), 3),
        "mean_semantic_raw": round(float(recs["semantic_raw"].mean()), 3),
        "unique_genres": int(recs["track_genre"].nunique()),
        "unique_artists": len({str(a).split(";")[0].strip().lower() for a in recs["artists"].tolist()}),
        "candidate_pool_size": int(res.candidate_pool_size),
        "vocal_mode": res.filter_config.vocal_mode,
        "instrumental_threshold": float(res.filter_config.instrumental_threshold),
    }
    return {"summary": summary, "tracks": tracks}


def _select_showcase_book_indices(rec: BookMusicRecommender, target_count: int = 100) -> list[int]:
    selected: list[int] = []
    seen: set[int] = set()

    for title in ICONIC_PRIORITY_TITLES:
        try:
            idx = rec.find_book_index(title)
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
        except LookupError:
            continue

    # Fill remaining slots with most popular diverse titles from Goodreads
    top_popular = rec.books_df.sort_values(by="numRatings", ascending=False).index.tolist()
    for idx in top_popular:
        i = int(idx)
        if i not in seen:
            selected.append(i)
            seen.add(i)
            if len(selected) >= target_count:
                break

    return selected[:target_count]


def export_static_demo(n_books: int = 100, top_k: int = 10) -> None:
    """Exports the complete GitHub Pages live demo site into docs/."""
    (DOCS_DIR / "data").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    print("1/4 Loading recommender and compact book covers...")
    rec = BookMusicRecommender()
    cover_lookup: dict[str, str] = {}
    if GOODREADS_COVERS_PATH.exists():
        cdf = pd.read_parquet(GOODREADS_COVERS_PATH)
        cover_lookup = dict(zip(cdf["bookId"].astype(str), cdf["coverImg"].astype(str)))

    book_indices = _select_showcase_book_indices(rec, target_count=n_books)
    r_cfg = RankingConfig()

    print(f"2/4 Precomputing Top-{top_k} recommendations for {len(book_indices)} iconic books × 3 filter modes...")
    books_payload: list[dict[str, Any]] = []
    for pos, b_idx in enumerate(book_indices):
        row = rec.books_df.iloc[b_idx]
        modes_out: dict[str, Any] = {}
        book_info_ref: dict[str, Any] = {}
        for mode in ("instrumental", "vocal", "all"):
            res = rec.recommend_for_book_index(
                book_index=b_idx,
                top_k=top_k,
                filter_config=MusicFilterConfig(vocal_mode=mode),
                ranking_config=r_cfg,
            )
            modes_out[mode] = _pack_recommendation_result(res)
            if not book_info_ref:
                book_info_ref = res.book_info

        books_payload.append(
            {
                "id": pos,
                "book_index": int(b_idx),
                "title": str(row["title"]),
                "author": str(row["author"]),
                "rating": round(float(row["rating"]), 2) if pd.notna(row["rating"]) else None,
                "numRatings": int(row["numRatings"]) if pd.notna(row["numRatings"]) else 0,
                "genres": str(row["genres_text"]),
                "cover_img": cover_lookup.get(str(row["bookId"]), ""),
                "description": str(row["description"])[:420] + ("…" if len(str(row["description"])) > 420 else ""),
                "top_moods": book_info_ref["top_moods"],
                "target_audio": book_info_ref["target_audio"],
                "modes": modes_out,
            }
        )

    print("3/4 Precomputing 3 custom-text atmosphere presets × 3 filter modes...")
    presets_payload: dict[str, Any] = {}
    for key, pdata in CUSTOM_PRESETS.items():
        modes_out = {}
        info_ref: dict[str, Any] = {}
        for mode in ("instrumental", "vocal", "all"):
            res = rec.recommend_for_text(
                title=pdata["title"],
                genres=pdata["genres"],
                description=pdata["description"],
                top_k=top_k,
                filter_config=MusicFilterConfig(vocal_mode=mode),
                ranking_config=r_cfg,
            )
            modes_out[mode] = _pack_recommendation_result(res)
            if not info_ref:
                info_ref = res.book_info
        presets_payload[key] = {
            **pdata,
            "top_moods": info_ref["top_moods"],
            "target_audio": info_ref["target_audio"],
            "modes": modes_out,
        }

    bundle = {
        "catalog": {
            "total_books": int(len(rec.books_df)),
            "showcase_books": len(books_payload),
            "tracks": int(len(rec.spotify_df)),
            "unique_genres": int(rec.spotify_df["track_genre"].nunique()),
        },
        "featured_ids": list(range(min(8, len(books_payload)))),
        "books": books_payload,
        "presets": presets_payload,
    }
    bundle_path = DOCS_DIR / "data" / "demo_bundle.json"
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"    Saved demo_bundle.json ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)")

    print("4/4 Exporting evaluation JSON, figures, and static stylesheet...")
    figures_meta = [
        ("06_step5_ablation_comparison.png", "Ablation Study Across 6 Ranking Strategies (100 Books, Top-10)", "Evaluation · Ablation"),
        ("07_step5_pareto_and_cases.png", "Audio vs. Semantic Pareto Frontier & 8 Iconic Book Profiles", "Evaluation · Pareto & Cases"),
        ("05_step3_crossmodal_validation.png", "5-Fold CV Text → Spotify Audio Mapping & Famous Books", "Cross-Modal Mapping · CV"),
        ("04_muse_and_bridge_eda.png", "MuSe Emotional Mood Seeds, VAD Density & Spotify Bridge", "Emotional Bridge · MuSe"),
        ("03_spotify_corr_and_instrumental.png", "Spotify Audio Feature Correlations & Most Instrumental Genres", "Audio Analysis · Correlations"),
        ("02_spotify_audio_distributions.png", "Distributions of Core Spotify Audio Features", "Audio Analysis · Distributions"),
        ("01_goodreads_eda.png", "Goodreads Languages, Top Genres, Description Lengths & Ratings", "Book Corpus · Goodreads"),
    ]
    available_figs = []
    for fname, title, stage in figures_meta:
        src_fig = FIGURES_DIR / fname
        if src_fig.exists():
            shutil.copy2(src_fig, DOCS_DIR / "figures" / fname)
            available_figs.append({"file": fname, "title": title, "stage": stage, "url": f"./figures/{fname}"})

    eval_payload = {
        "step2": json.loads((REPORTS_DIR / "step2_eda_summary.json").read_text(encoding="utf-8")),
        "step3": json.loads((REPORTS_DIR / "step3_crossmodal_metrics.json").read_text(encoding="utf-8")),
        "step5": json.loads((REPORTS_DIR / "step5_evaluation_metrics.json").read_text(encoding="utf-8")),
        "figures": available_figs,
    }
    (DOCS_DIR / "data" / "evaluation.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    shutil.copy2(STATIC_SRC_DIR / "styles.css", DOCS_DIR / "styles.css")
    print("Static bundle export complete!")


if __name__ == "__main__":
    export_static_demo()
