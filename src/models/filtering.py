"""Candidate filtering for instrumental/vocal preferences and audio hygiene."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.config import INSTRUMENTAL_THRESHOLD

VocalMode = Literal["all", "instrumental", "vocal"]

CHILDREN_BOOK_GENRES: frozenset[str] = frozenset(
    {"childrens", "children", "picture books", "middle grade", "fairy tales"}
)
CHILDREN_MUSIC_GENRES: tuple[str, ...] = ("children", "kids", "disney")


def is_children_book(genres_text: str) -> bool:
    """Returns True if a book's genre tags indicate children's or fairy-tale literature."""
    if not genres_text:
        return False
    tokens = {g.strip().lower() for g in str(genres_text).split(",") if g.strip()}
    return bool(tokens & CHILDREN_BOOK_GENRES)


@dataclass(frozen=True)
class MusicFilterConfig:
    """User and hygiene filter parameters applied to the Spotify catalog."""

    vocal_mode: VocalMode = "all"
    instrumental_threshold: float = INSTRUMENTAL_THRESHOLD
    vocal_max_instrumentalness: float | None = None
    max_speechiness: float = 0.66
    exclude_genres: tuple[str, ...] = ("comedy",)
    contextual_children_filter: bool = True
    min_popularity: int = 0
    allowed_genres: tuple[str, ...] | None = None

    def validate(self) -> None:
        """Validates filter configuration bounds."""
        if self.vocal_mode not in ("all", "instrumental", "vocal"):
            raise ValueError(
                f"Invalid vocal_mode='{self.vocal_mode}'. Allowed values: 'all', 'instrumental', 'vocal'."
            )
        if not (0.0 <= self.instrumental_threshold <= 1.0):
            raise ValueError("instrumental_threshold must be in [0, 1].")
        if self.vocal_max_instrumentalness is not None and not (0.0 <= self.vocal_max_instrumentalness <= 1.0):
            raise ValueError("vocal_max_instrumentalness must be in [0, 1].")
        if not (0.0 <= self.max_speechiness <= 1.0):
            raise ValueError("max_speechiness must be in [0, 1].")


def build_candidate_mask(
    spotify_df: pd.DataFrame,
    config: MusicFilterConfig,
) -> np.ndarray:
    """Builds a boolean mask selecting valid Spotify candidates for a filter configuration."""
    config.validate()
    mask = np.ones(len(spotify_df), dtype=bool)

    # 1. Instrumental vs. vocal preference
    instr = spotify_df["instrumentalness"].to_numpy(dtype=np.float32)
    if config.vocal_mode == "instrumental":
        mask &= instr >= config.instrumental_threshold
    elif config.vocal_mode == "vocal":
        upper_bound = (
            config.vocal_max_instrumentalness
            if config.vocal_max_instrumentalness is not None
            else config.instrumental_threshold
        )
        mask &= instr < upper_bound

    # 2. Spoken-word and comedy hygiene filter
    if config.max_speechiness < 1.0:
        mask &= spotify_df["speechiness"].to_numpy(dtype=np.float32) <= config.max_speechiness

    if config.exclude_genres:
        excluded = {g.strip().lower() for g in config.exclude_genres}
        mask &= ~spotify_df["track_genre"].isin(excluded).to_numpy()

    # 3. Optional minimum popularity filter
    if config.min_popularity > 0:
        mask &= spotify_df["popularity"].to_numpy(dtype=np.float32) >= config.min_popularity

    # 4. Optional genre allowlist
    if config.allowed_genres:
        allowed = {g.strip().lower() for g in config.allowed_genres}
        genre_match = spotify_df["genres_list"].map(lambda gl: any(g in allowed for g in gl)).to_numpy(dtype=bool)
        mask &= genre_match

    return mask
