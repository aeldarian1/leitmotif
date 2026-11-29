"""Safe loading and schema validation for raw and cleaned datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import (
    GOODREADS_CLEAN_PATH,
    GOODREADS_KEEP_COLUMNS,
    GOODREADS_RAW_PATH,
    MUSE_CLEAN_PATH,
    MUSE_KEEP_COLUMNS,
    MUSE_RAW_PATH,
    SPOTIFY_CLEAN_PATH,
    SPOTIFY_EXTENDED_RAW_PATH,
    SPOTIFY_KEEP_COLUMNS,
    SPOTIFY_MUSE_BRIDGE_PATH,
    SPOTIFY_RAW_PATH,
)


def _validate_columns(df: pd.DataFrame, required_columns: Iterable[str], dataset_name: str) -> None:
    """Verifies that all expected columns exist in the loaded DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset '{dataset_name}' is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def load_raw_goodreads(path: Path = GOODREADS_RAW_PATH) -> pd.DataFrame:
    """Loads the raw Goodreads Best Books Ever CSV dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Goodreads file not found at: {path}")
    df = pd.read_csv(path, low_memory=False)
    _validate_columns(df, GOODREADS_KEEP_COLUMNS, "Goodreads")
    return df


def load_raw_spotify(path: Path = SPOTIFY_RAW_PATH) -> pd.DataFrame:
    """Loads the raw Spotify Tracks CSV dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Spotify file not found at: {path}")
    df = pd.read_csv(path, low_memory=False)
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:") or c == ""]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    _validate_columns(df, SPOTIFY_KEEP_COLUMNS, "Spotify")
    return df


def load_raw_spotify_extended(path: Path = SPOTIFY_EXTENDED_RAW_PATH) -> pd.DataFrame | None:
    """Loads and aligns the optional 2.17M extended Spotify dataset when present."""
    if not path.exists():
        return None
    df = pd.read_csv(path, low_memory=False)
    rename_map = {
        "name": "track_name",
        "artist": "artists",
        "album": "album_name",
        "genre": "track_genre",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns and v not in df.columns})
    _validate_columns(df, SPOTIFY_KEEP_COLUMNS, "Spotify Extended")
    return df[SPOTIFY_KEEP_COLUMNS]


def load_raw_muse(path: Path = MUSE_RAW_PATH) -> pd.DataFrame:
    """Loads the raw MuSe (Musical Sentiment) CSV dataset."""
    if not path.exists():
        raise FileNotFoundError(f"MuSe file not found at: {path}")
    df = pd.read_csv(path, low_memory=False)
    _validate_columns(df, MUSE_KEEP_COLUMNS, "MuSe")
    return df


def load_clean_goodreads(path: Path = GOODREADS_CLEAN_PATH) -> pd.DataFrame:
    """Loads the cleaned Goodreads Parquet table."""
    return pd.read_parquet(path)


def load_clean_spotify(path: Path = SPOTIFY_CLEAN_PATH) -> pd.DataFrame:
    """Loads the cleaned Spotify Parquet table."""
    return pd.read_parquet(path)


def load_clean_muse(path: Path = MUSE_CLEAN_PATH) -> pd.DataFrame:
    """Loads the cleaned MuSe Parquet table."""
    return pd.read_parquet(path)


def load_spotify_muse_bridge(path: Path = SPOTIFY_MUSE_BRIDGE_PATH) -> pd.DataFrame:
    """Loads the joined Spotify–MuSe bridge table used for cross-modal training."""
    return pd.read_parquet(path)
