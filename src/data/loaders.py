"""Funkcije za sigurno učitavanje i validaciju izvornih i očišćenih skupova podataka."""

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
    SPOTIFY_KEEP_COLUMNS,
    SPOTIFY_MUSE_BRIDGE_PATH,
    SPOTIFY_RAW_PATH,
)


def _validate_columns(df: pd.DataFrame, required_columns: Iterable[str], dataset_name: str) -> None:
    """Provjerava postoje li svi očekivani stupci u učitanom DataFrameu."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset '{dataset_name}' ne sadrži očekivane stupce: {missing}. "
            f"Pronađeni stupci: {list(df.columns)}"
        )


def load_raw_goodreads(path: Path = GOODREADS_RAW_PATH) -> pd.DataFrame:
    """Učitava izvorni Goodreads Best Books Ever CSV skup podataka."""
    if not path.exists():
        raise FileNotFoundError(f"Goodreads datoteka nije pronađena na putanji: {path}")
    df = pd.read_csv(path, low_memory=False)
    _validate_columns(df, GOODREADS_KEEP_COLUMNS, "Goodreads")
    return df


def load_raw_spotify(path: Path = SPOTIFY_RAW_PATH) -> pd.DataFrame:
    """Učitava izvorni Spotify Tracks CSV skup podataka."""
    if not path.exists():
        raise FileNotFoundError(f"Spotify datoteka nije pronađena na putanji: {path}")
    df = pd.read_csv(path, low_memory=False)
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:") or c == ""]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    _validate_columns(df, SPOTIFY_KEEP_COLUMNS, "Spotify")
    return df


def load_raw_muse(path: Path = MUSE_RAW_PATH) -> pd.DataFrame:
    """Učitava izvorni MuSe (The Musical Sentiment Dataset) CSV skup podataka."""
    if not path.exists():
        raise FileNotFoundError(f"MuSe datoteka nije pronađena na putanji: {path}")
    df = pd.read_csv(path, low_memory=False)
    _validate_columns(df, MUSE_KEEP_COLUMNS, "MuSe")
    return df


def load_clean_goodreads(path: Path = GOODREADS_CLEAN_PATH) -> pd.DataFrame:
    """Učitava očišćeni Goodreads Parquet skup podataka."""
    return pd.read_parquet(path)


def load_clean_spotify(path: Path = SPOTIFY_CLEAN_PATH) -> pd.DataFrame:
    """Učitava očišćeni Spotify Parquet skup podataka."""
    return pd.read_parquet(path)


def load_clean_muse(path: Path = MUSE_CLEAN_PATH) -> pd.DataFrame:
    """Učitava očišćeni MuSe Parquet skup podataka."""
    return pd.read_parquet(path)


def load_spotify_muse_bridge(path: Path = SPOTIFY_MUSE_BRIDGE_PATH) -> pd.DataFrame:
    """Učitava spojeni Spotify–MuSe skup podataka za međumodalno mapiranje."""
    return pd.read_parquet(path)
