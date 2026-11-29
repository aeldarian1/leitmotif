"""FastAPI backend for PageTone — Cross-Modal Literary Soundtrack Recommender.

Run:
    uvicorn app.api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import FIGURES_DIR, GOODREADS_COVERS_PATH, GOODREADS_RAW_PATH, REPORTS_DIR
from src.data.sync_artifacts import ensure_artifacts
from src.models.filtering import MusicFilterConfig
from src.models.ranking import RankingConfig
from src.models.recommender import BookMusicRecommender, RecommendationResult

STATIC_DIR = Path(__file__).resolve().parent / "static"

FEATURED_TITLES: list[str] = [
    "Dracula",
    "1984",
    "The Little Prince",
    "The Hobbit, or There and Back Again",
    "Dune",
    "The Hunger Games",
    "The Shining",
    "Pride and Prejudice",
]


class AppState:
    recommender: BookMusicRecommender | None = None
    cover_lookup: dict[str, str] = {}
    featured_books: list[dict[str, Any]] = []


state = AppState()


def _load_cover_lookup() -> dict[str, str]:
    """Loads bookId -> coverImg URL mapping from compact Parquet (with raw CSV fallback)."""
    if GOODREADS_COVERS_PATH.exists():
        try:
            df = pd.read_parquet(GOODREADS_COVERS_PATH)
            return dict(zip(df["bookId"].astype(str), df["coverImg"].astype(str)))
        except Exception:
            pass
    if not GOODREADS_RAW_PATH.exists():
        return {}
    try:
        df = pd.read_csv(GOODREADS_RAW_PATH, usecols=["bookId", "coverImg"], low_memory=False)
        df = df.dropna(subset=["bookId", "coverImg"])
        return dict(zip(df["bookId"].astype(str), df["coverImg"].astype(str)))
    except Exception:
        return {}


def _serialize_book_row(idx: int, row: pd.Series, include_full_desc: bool = False) -> dict[str, Any]:
    book_id = str(row["bookId"])
    desc = str(row["description"])
    return {
        "book_index": int(idx),
        "bookId": book_id,
        "title": str(row["title"]),
        "author": str(row["author"]),
        "rating": round(float(row["rating"]), 2) if pd.notna(row["rating"]) else None,
        "numRatings": int(row["numRatings"]) if pd.notna(row["numRatings"]) else 0,
        "genres": str(row["genres_text"]),
        "genres_list": (
            list(row["genres_list"])[:6]
            if isinstance(row["genres_list"], (list, tuple))
            else [g.strip() for g in str(row["genres_text"]).split(",")[:6] if g.strip()]
        ),
        "cover_img": state.cover_lookup.get(book_id, ""),
        "description": desc if include_full_desc else (desc[:220] + ("…" if len(desc) > 220 else "")),
    }


def _build_featured_books(rec: BookMusicRecommender) -> list[dict[str, Any]]:
    books_df = rec.books_df
    items: list[dict[str, Any]] = []
    for title in FEATURED_TITLES:
        try:
            idx = rec.find_book_index(title)
            items.append(_serialize_book_row(idx, books_df.iloc[idx], include_full_desc=False))
        except LookupError:
            continue
    return items


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_artifacts()
    rec = BookMusicRecommender()
    state.recommender = rec
    state.cover_lookup = _load_cover_lookup()
    state.featured_books = _build_featured_books(rec)
    yield


app = FastAPI(
    title="PageTone — Cross-Modal Literary Soundtrack Recommender",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


class RecommendParams(BaseModel):
    vocal_mode: Literal["all", "instrumental", "vocal"] = "instrumental"
    top_k: int = Field(default=10, ge=3, le=25)
    instrumental_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    audio_share: float = Field(default=0.50, ge=0.0, le=1.0)
    use_mmr: bool = True
    mmr_lambda: float = Field(default=0.75, ge=0.30, le=1.0)
    max_per_artist: int = Field(default=1, ge=1, le=5)
    min_popularity: int = Field(default=0, ge=0, le=80)


class BookRecommendRequest(RecommendParams):
    book_index: int = Field(..., ge=0)


class TextRecommendRequest(RecommendParams):
    title: str = ""
    genres: str = ""
    description: str = Field(..., min_length=15)


def _configs_from_params(params: RecommendParams) -> tuple[MusicFilterConfig, RankingConfig]:
    f_cfg = MusicFilterConfig(
        vocal_mode=params.vocal_mode,
        instrumental_threshold=params.instrumental_threshold,
        min_popularity=params.min_popularity,
    )
    r_cfg = RankingConfig(
        weight_audio=0.95 * params.audio_share,
        weight_semantic=0.95 * (1.0 - params.audio_share),
        weight_popularity=0.05,
        use_mmr=params.use_mmr,
        mmr_lambda=params.mmr_lambda,
        max_per_artist=params.max_per_artist,
    )
    return f_cfg, r_cfg


def _format_response(
    result: RecommendationResult,
    latency_ms: float,
    extra_book_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    recs = result.recommendations
    book_info = dict(result.book_info)
    if extra_book_meta:
        book_info.update(extra_book_meta)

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
                "is_instrumental": bool(float(row["instrumentalness"]) >= result.filter_config.instrumental_threshold),
                "valence": round(float(row["valence"]), 3),
                "energy": round(float(row["energy"]), 3),
                "acousticness": round(float(row["acousticness"]), 3),
                "danceability": round(float(row["danceability"]), 3),
                "loudness": round(float(row["loudness"]), 2),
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

    playlist_summary = {
        "mean_valence": round(float(recs["valence"].mean()), 3) if not recs.empty else 0.0,
        "mean_energy": round(float(recs["energy"].mean()), 3) if not recs.empty else 0.0,
        "mean_acousticness": round(float(recs["acousticness"].mean()), 3) if not recs.empty else 0.0,
        "mean_danceability": round(float(recs["danceability"].mean()), 3) if not recs.empty else 0.0,
        "mean_tempo": round(float(recs["tempo"].mean()), 1) if not recs.empty else 0.0,
        "mean_audio_cosine": round(float(recs["audio_cosine"].mean()), 3) if not recs.empty else 0.0,
        "mean_semantic_raw": round(float(recs["semantic_raw"].mean()), 3) if not recs.empty else 0.0,
        "unique_genres": int(recs["track_genre"].nunique()) if not recs.empty else 0,
        "unique_artists": len({str(a).split(";")[0].strip().lower() for a in recs["artists"].tolist()}),
        "candidate_pool_size": int(result.candidate_pool_size),
        "vocal_mode": result.filter_config.vocal_mode,
        "instrumental_threshold": float(result.filter_config.instrumental_threshold),
        "latency_ms": round(latency_ms, 1),
    }

    return {
        "book_info": book_info,
        "playlist_summary": playlist_summary,
        "recommendations": tracks,
    }


def _require_recommender() -> BookMusicRecommender:
    if state.recommender is None:
        raise HTTPException(status_code=503, detail="Recommender engine is still initializing.")
    return state.recommender


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/meta")
async def get_meta():
    rec = _require_recommender()
    sp = rec.spotify_df
    return {
        "catalog": {
            "books": int(len(rec.books_df)),
            "tracks": int(len(sp)),
            "instrumental_tracks": int(sp["is_instrumental"].sum()),
            "vocal_tracks": int((~sp["is_instrumental"]).sum()),
            "unique_genres": int(sp["track_genre"].nunique()),
            "mood_seeds": int(len(rec.seed_profiles_df)),
            "bridge_tracks": int(len(rec.bridge_df)),
        },
        "featured_books": state.featured_books,
    }


@app.get("/api/books/search")
async def search_books(
    q: str = Query(default="", max_length=120),
    limit: int = Query(default=12, ge=1, le=30),
):
    rec = _require_recommender()
    books_df = rec.books_df
    query = q.strip().lower()

    if not query:
        return {"results": state.featured_books[:limit]}

    titles_lower = books_df["title"].str.lower()
    authors_lower = books_df["author"].str.lower()
    exact_or_prefix = titles_lower.str.startswith(query)
    contains_mask = titles_lower.str.contains(query, regex=False) | authors_lower.str.contains(query, regex=False)

    matched = books_df[contains_mask].copy()
    if matched.empty:
        return {"results": []}

    matched["_priority"] = exact_or_prefix[contains_mask].astype(int)
    matched = matched.sort_values(by=["_priority", "numRatings"], ascending=[False, False]).head(limit)

    results = [_serialize_book_row(int(idx), row, include_full_desc=False) for idx, row in matched.iterrows()]
    return {"results": results}


@app.post("/api/recommend/book")
async def recommend_book(req: BookRecommendRequest):
    rec = _require_recommender()
    if req.book_index >= len(rec.books_df):
        raise HTTPException(status_code=404, detail="Book index not found in catalog.")

    f_cfg, r_cfg = _configs_from_params(req)
    t0 = time.perf_counter()
    try:
        result = rec.recommend_for_book_index(
            book_index=req.book_index,
            top_k=req.top_k,
            filter_config=f_cfg,
            ranking_config=r_cfg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    row = rec.books_df.iloc[req.book_index]
    extra = {
        "cover_img": state.cover_lookup.get(str(row["bookId"]), ""),
        "description": str(row["description"]),
        "rating": round(float(row["rating"]), 2) if pd.notna(row["rating"]) else None,
        "numRatings": int(row["numRatings"]) if pd.notna(row["numRatings"]) else 0,
    }
    return _format_response(result, latency_ms=elapsed_ms, extra_book_meta=extra)


@app.post("/api/recommend/text")
async def recommend_text(req: TextRecommendRequest):
    rec = _require_recommender()
    f_cfg, r_cfg = _configs_from_params(req)
    t0 = time.perf_counter()
    try:
        result = rec.recommend_for_text(
            title=req.title.strip() or "Untitled Book",
            genres=req.genres.strip(),
            description=req.description.strip(),
            top_k=req.top_k,
            filter_config=f_cfg,
            ranking_config=r_cfg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    extra = {
        "cover_img": "",
        "description": req.description.strip(),
        "rating": None,
        "numRatings": None,
    }
    return _format_response(result, latency_ms=elapsed_ms, extra_book_meta=extra)


@app.get("/api/evaluation")
async def get_evaluation_reports():
    """Returns saved Step 2, 3, and 5 evaluation metrics and available figure URLs."""

    def _read_json(name: str) -> dict[str, Any]:
        p = REPORTS_DIR / name
        if not p.exists():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))

    figures = [
        {
            "file": "06_step5_ablation_comparison.png",
            "title": "Ablation Study Across 6 Ranking Strategies (100 Books, Top-10)",
            "stage": "Step 5 — Evaluation",
        },
        {
            "file": "07_step5_pareto_and_cases.png",
            "title": "Audio vs. Semantic Pareto Frontier & 8 Iconic Book Profiles",
            "stage": "Step 5 — Evaluation",
        },
        {
            "file": "05_step3_crossmodal_validation.png",
            "title": "5-Fold CV Text → Spotify Audio Mapping & Famous Books in Valence–Energy Space",
            "stage": "Step 3 — Features",
        },
        {
            "file": "04_muse_and_bridge_eda.png",
            "title": "MuSe Emotional Mood Seeds, VAD Density & Spotify Bridge Correlations",
            "stage": "Step 2 — EDA",
        },
        {
            "file": "03_spotify_corr_and_instrumental.png",
            "title": "Spotify Audio Feature Correlations & Most Instrumental Genres",
            "stage": "Step 2 — EDA",
        },
        {
            "file": "02_spotify_audio_distributions.png",
            "title": "Distributions of Core Spotify Audio Features",
            "stage": "Step 2 — EDA",
        },
        {
            "file": "01_goodreads_eda.png",
            "title": "Goodreads Languages, Top Genres, Description Lengths & Ratings",
            "stage": "Step 2 — EDA",
        },
    ]
    available_figures = [
        {**item, "url": f"/figures/{item['file']}"}
        for item in figures
        if (FIGURES_DIR / item["file"]).exists()
    ]

    return {
        "step2": _read_json("step2_eda_summary.json"),
        "step3": _read_json("step3_crossmodal_metrics.json"),
        "step5": _read_json("step5_evaluation_metrics.json"),
        "figures": available_figures,
    }
