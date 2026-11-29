"""Filtriranje glazbenih kandidata (instrumentalna vs. vokalna glazba i higijenski filtri)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.config import INSTRUMENTAL_THRESHOLD

VocalMode = Literal["all", "instrumental", "vocal"]


@dataclass(frozen=True)
class MusicFilterConfig:
    """Konfiguracija korisničkih i higijenskih filtara nad Spotify katalogom."""

    vocal_mode: VocalMode = "all"
    instrumental_threshold: float = INSTRUMENTAL_THRESHOLD
    vocal_max_instrumentalness: float | None = None
    max_speechiness: float = 0.66
    exclude_genres: tuple[str, ...] = ("comedy",)
    min_popularity: int = 0
    allowed_genres: tuple[str, ...] | None = None

    def validate(self) -> None:
        """Provjerava valjanost parametara filtra."""
        if self.vocal_mode not in ("all", "instrumental", "vocal"):
            raise ValueError(
                f"Neispravan vocal_mode='{self.vocal_mode}'. Dopuštene vrijednosti: 'all', 'instrumental', 'vocal'."
            )
        if not (0.0 <= self.instrumental_threshold <= 1.0):
            raise ValueError("instrumental_threshold mora biti u intervalu [0, 1].")
        if self.vocal_max_instrumentalness is not None and not (0.0 <= self.vocal_max_instrumentalness <= 1.0):
            raise ValueError("vocal_max_instrumentalness mora biti u intervalu [0, 1].")
        if not (0.0 <= self.max_speechiness <= 1.0):
            raise ValueError("max_speechiness mora biti u intervalu [0, 1].")


def build_candidate_mask(
    spotify_df: pd.DataFrame,
    config: MusicFilterConfig,
) -> np.ndarray:
    """Kreira logičku masku valjanih Spotify kandidata prema zadanoj konfiguraciji filtra."""
    config.validate()
    mask = np.ones(len(spotify_df), dtype=bool)

    # 1. Korisnički filtar: instrumentalna vs. vokalna glazba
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

    # 2. Higijenski filtar govornih zapisa (npr. audioknjige / stand-up komedija)
    if config.max_speechiness < 1.0:
        mask &= spotify_df["speechiness"].to_numpy(dtype=np.float32) <= config.max_speechiness

    if config.exclude_genres:
        excluded = {g.strip().lower() for g in config.exclude_genres}
        mask &= ~spotify_df["track_genre"].isin(excluded).to_numpy()

    # 3. Opcionalni filtar minimalne popularnosti
    if config.min_popularity > 0:
        mask &= spotify_df["popularity"].to_numpy(dtype=np.float32) >= config.min_popularity

    # 4. Opcionalni filtar dopuštenih žanrova
    if config.allowed_genres:
        allowed = {g.strip().lower() for g in config.allowed_genres}
        genre_match = spotify_df["genres_list"].map(lambda gl: any(g in allowed for g in gl)).to_numpy(dtype=bool)
        mask &= genre_match

    return mask
