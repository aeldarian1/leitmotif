"""Modular cleaning, normalization, and cross-dataset joining for Goodreads, Spotify, and MuSe."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_BOOK_LANGUAGES,
    GOODREADS_KEEP_COLUMNS,
    INSTRUMENTAL_THRESHOLD,
    MAX_TRACK_DURATION_MS,
    MIN_BOOK_DESCRIPTION_CHARS,
    MIN_TRACK_DURATION_MS,
    MUSE_KEEP_COLUMNS,
    SPOTIFY_CORE_AUDIO_FEATURES,
    SPOTIFY_KEEP_COLUMNS,
)

_WHITESPACE_RE = re.compile(r"\s+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")


@dataclass
class CleaningReport:
    """Tracks remaining row counts across each preprocessing stage of a dataset."""

    dataset_name: str
    initial_rows: int
    steps: list[tuple[str, int]] = field(default_factory=list)
    final_rows: int = 0

    def record(self, step_name: str, row_count: int) -> None:
        """Records the number of remaining rows after a filtering step."""
        self.steps.append((step_name, int(row_count)))

    def to_dict(self) -> dict[str, Any]:
        """Serializes the report into a JSON-friendly dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "initial_rows": self.initial_rows,
            "steps": [{"step": name, "rows_remaining": count} for name, count in self.steps],
            "final_rows": self.final_rows,
            "retention_pct": round(100.0 * self.final_rows / max(self.initial_rows, 1), 2),
        }


def parse_string_list(value: Any) -> list[str]:
    """Safely parses a stringified Python list (e.g. \"['Fantasy', 'Fiction']\")."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text == "[]":
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    return [part.strip() for part in text.split(",") if part.strip()]


def clean_text(value: Any) -> str:
    """Strips HTML tags and collapses repeated whitespace."""
    if pd.isna(value):
        return ""
    text = _HTML_TAG_RE.sub(" ", str(value))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_key(value: Any) -> str:
    """Normalizes a text key (lowercase, alphanumeric) for deduplication and matching."""
    if pd.isna(value):
        return ""
    text = str(value).lower().strip()
    text = _NON_ALNUM_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_goodreads(
    df: pd.DataFrame,
    allowed_languages: tuple[str, ...] = ALLOWED_BOOK_LANGUAGES,
    min_description_chars: int = MIN_BOOK_DESCRIPTION_CHARS,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Cleans the Goodreads Best Books Ever dataset.

    Steps:
    1. Select verified columns and coerce numeric fields.
    2. Filter to allowed languages (default: English).
    3. Clean descriptions and drop missing or too-short synopses.
    4. Parse multi-label `genres` and drop entries with no genres.
    5. Deduplicate by `bookId` and normalized `(title, author)`, keeping the highest-rated edition.
    """
    report = CleaningReport(dataset_name="Goodreads", initial_rows=len(df))
    out = df[GOODREADS_KEEP_COLUMNS].copy()

    for num_col in ("rating", "numRatings", "likedPercent", "bbeScore", "bbeVotes"):
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    out["title"] = out["title"].map(clean_text)
    out["author"] = out["author"].map(clean_text)
    out["description"] = out["description"].map(clean_text)
    out["language"] = out["language"].fillna("").astype(str).str.strip()

    if allowed_languages:
        out = out[out["language"].isin(allowed_languages)].copy()
        report.record(f"Language filter ({', '.join(allowed_languages)})", len(out))

    out["description_len"] = out["description"].str.len()
    out = out[
        (out["title"].str.len() > 0)
        & (out["author"].str.len() > 0)
        & (out["description_len"] >= min_description_chars)
    ].copy()
    report.record(f"Valid title, author, and description (>= {min_description_chars} chars)", len(out))

    out["genres_list"] = out["genres"].map(parse_string_list)
    out["num_genres"] = out["genres_list"].map(len)
    out = out[out["num_genres"] > 0].copy()
    out["genres_text"] = out["genres_list"].map(lambda items: ", ".join(items))
    report.record("At least one genre tag", len(out))

    out = out.sort_values(by=["numRatings", "bbeScore"], ascending=False, na_position="last")
    out = out.drop_duplicates(subset=["bookId"], keep="first").copy()
    report.record("Deduplication by bookId", len(out))

    out["_title_norm"] = out["title"].map(normalize_key)
    out["_author_norm"] = out["author"].map(normalize_key)
    out = out.drop_duplicates(subset=["_title_norm", "_author_norm"], keep="first").copy()
    out = out.drop(columns=["_title_norm", "_author_norm"]).reset_index(drop=True)
    report.record("Deduplication by (title, author)", len(out))

    report.final_rows = len(out)
    return out, report


def clean_spotify(
    df: pd.DataFrame,
    min_duration_ms: int = MIN_TRACK_DURATION_MS,
    max_duration_ms: int = MAX_TRACK_DURATION_MS,
    instrumental_threshold: float = INSTRUMENTAL_THRESHOLD,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Cleans the Spotify Tracks dataset while preserving multi-genre tags across duplicate rows.

    Steps:
    1. Drop rows missing core metadata or audio features.
    2. Validate audio feature bounds (tempo > 0, unit-interval features, 30s–20min duration).
    3. Aggregate duplicate `track_id` rows by collecting all unique `track_genre` tags.
    4. Deduplicate alternate releases by normalized `(track_name, artists)` keeping highest popularity.
    """
    report = CleaningReport(dataset_name="Spotify", initial_rows=len(df))
    out = df[SPOTIFY_KEEP_COLUMNS].copy()

    required_non_null = ["track_id", "artists", "track_name", "track_genre", *SPOTIFY_CORE_AUDIO_FEATURES]
    out = out.dropna(subset=required_non_null).copy()
    out["track_id"] = out["track_id"].astype(str).str.strip()
    out["track_name"] = out["track_name"].map(clean_text)
    out["artists"] = out["artists"].map(clean_text)
    out["album_name"] = out["album_name"].fillna("").map(clean_text)
    out["track_genre"] = out["track_genre"].astype(str).str.strip().str.lower()
    out = out[(out["track_id"] != "") & (out["track_name"] != "") & (out["artists"] != "")].copy()
    report.record("Non-null core metadata & audio features", len(out))

    unit_interval_cols = [
        "danceability",
        "energy",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
    ]
    valid_mask = (
        (out["tempo"] > 0)
        & (out["duration_ms"] >= min_duration_ms)
        & (out["duration_ms"] <= max_duration_ms)
    )
    for col in unit_interval_cols:
        valid_mask &= out[col].between(0.0, 1.0)
    out = out[valid_mask].copy()
    report.record("Valid audio feature bounds & duration (30s–20min)", len(out))

    out = out.sort_values(by="popularity", ascending=False)
    genres_by_track_id = (
        out.groupby("track_id", sort=False)["track_genre"]
        .apply(lambda s: sorted(set(s)))
        .rename("genres_list")
    )
    out = out.drop_duplicates(subset=["track_id"], keep="first").copy()
    out = out.merge(genres_by_track_id, on="track_id", how="left")
    report.record("Aggregated duplicates by track_id (preserving all genres)", len(out))

    out["_track_norm"] = out["track_name"].map(normalize_key)
    out["_artists_norm"] = out["artists"].map(normalize_key)
    merged_genres = (
        out.groupby(["_track_norm", "_artists_norm"], sort=False)["genres_list"]
        .apply(lambda series: sorted({g for glist in series for g in glist}))
        .rename("_merged_genres")
    )
    out = out.drop_duplicates(subset=["_track_norm", "_artists_norm"], keep="first").copy()
    out = out.merge(merged_genres, on=["_track_norm", "_artists_norm"], how="left")
    out["genres_list"] = out["_merged_genres"]
    out["genres_text"] = out["genres_list"].map(lambda items: ", ".join(items))
    out["num_genres"] = out["genres_list"].map(len)
    out["is_instrumental"] = out["instrumentalness"] >= instrumental_threshold
    out = out.drop(columns=["_track_norm", "_artists_norm", "_merged_genres"]).reset_index(drop=True)
    report.record("Deduplication by (track_name, artists)", len(out))

    report.final_rows = len(out)
    return out, report


def clean_muse(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Cleans the MuSe dataset (emotional seed tags and Valence/Arousal/Dominance scores)."""
    report = CleaningReport(dataset_name="MuSe", initial_rows=len(df))
    out = df[MUSE_KEEP_COLUMNS].copy()

    for col in ("number_of_emotion_tags", "valence_tags", "arousal_tags", "dominance_tags"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["track"] = out["track"].map(clean_text)
    out["artist"] = out["artist"].map(clean_text)
    out["genre"] = out["genre"].fillna("").astype(str).str.strip().str.lower()
    out["spotify_id"] = out["spotify_id"].fillna("").astype(str).str.strip()
    out.loc[out["spotify_id"] == "", "spotify_id"] = np.nan

    out = out.dropna(subset=["valence_tags", "arousal_tags", "dominance_tags"]).copy()
    out = out[(out["track"] != "") & (out["artist"] != "")].copy()
    report.record("Valid metadata and VAD values", len(out))

    out["seeds_list"] = out["seeds"].map(parse_string_list)
    out["num_seeds"] = out["seeds_list"].map(len)
    out = out[out["num_seeds"] > 0].copy()
    out["seeds_text"] = out["seeds_list"].map(lambda items: ", ".join(items))
    report.record("At least one emotional seed tag", len(out))

    out = out.sort_values(by="number_of_emotion_tags", ascending=False, na_position="last")
    out["_track_norm"] = out["track"].map(normalize_key)
    out["_artist_norm"] = out["artist"].map(normalize_key)
    out = out.drop_duplicates(subset=["_track_norm", "_artist_norm"], keep="first").copy()
    out = out.drop(columns=["_track_norm", "_artist_norm"]).reset_index(drop=True)
    report.record("Deduplication by (track, artist)", len(out))

    report.final_rows = len(out)
    return out, report


def build_spotify_muse_bridge(
    spotify_df: pd.DataFrame,
    muse_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Joins cleaned Spotify and MuSe tables for cross-modal audio-mapper training.

    Matching strategy:
    1. Exact join on `spotify_id == track_id`.
    2. Fallback normalized `(track_name, artists)` join for remaining tracks.
    """
    muse_cols = [
        "spotify_id",
        "track",
        "artist",
        "seeds_list",
        "seeds_text",
        "number_of_emotion_tags",
        "valence_tags",
        "arousal_tags",
        "dominance_tags",
        "genre",
    ]
    muse_sub = muse_df[muse_cols].copy()
    muse_sub = muse_sub.rename(columns={"genre": "muse_genre"})

    muse_with_id = (
        muse_sub.dropna(subset=["spotify_id"])
        .sort_values(by="number_of_emotion_tags", ascending=False)
        .drop_duplicates(subset=["spotify_id"], keep="first")
    )
    matched_id = spotify_df.merge(
        muse_with_id,
        left_on="track_id",
        right_on="spotify_id",
        how="inner",
    )
    matched_id["match_method"] = "spotify_id"

    unmatched_spotify = spotify_df[~spotify_df["track_id"].isin(matched_id["track_id"])].copy()
    unmatched_spotify["_track_norm"] = unmatched_spotify["track_name"].map(normalize_key)
    unmatched_spotify["_artist_norm"] = unmatched_spotify["artists"].map(normalize_key)

    muse_keyed = muse_sub.copy()
    muse_keyed["_track_norm"] = muse_keyed["track"].map(normalize_key)
    muse_keyed["_artist_norm"] = muse_keyed["artist"].map(normalize_key)
    muse_keyed = muse_keyed.drop_duplicates(subset=["_track_norm", "_artist_norm"], keep="first")

    matched_name = unmatched_spotify.merge(
        muse_keyed,
        on=["_track_norm", "_artist_norm"],
        how="inner",
    ).drop(columns=["_track_norm", "_artist_norm"])
    matched_name["match_method"] = "track_artist_norm"

    bridge = pd.concat([matched_id, matched_name], ignore_index=True)
    stats = {
        "matched_by_spotify_id": int(len(matched_id)),
        "matched_by_track_artist": int(len(matched_name)),
        "total_bridge_rows": int(len(bridge)),
    }
    return bridge, stats
