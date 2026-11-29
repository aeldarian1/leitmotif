"""Human-readable, data-grounded match explanations for book-to-music recommendations."""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from src.config import INSTRUMENTAL_THRESHOLD


def _describe_valence(val: float) -> str:
    if val < 0.30:
        return "dark, melancholic tone"
    if val < 0.55:
        return "balanced, nuanced emotional tone"
    return "bright, uplifting tone"


def _describe_energy(eng: float) -> str:
    if eng < 0.35:
        return "calm, restrained energy"
    if eng < 0.65:
        return "moderate intensity"
    return "high energy and dynamic drive"


def _describe_acousticness(aco: float) -> str:
    if aco >= 0.60:
        return "predominantly acoustic texture"
    if aco >= 0.25:
        return "hybrid acoustic–modern production"
    return "electronic or full studio production"


def build_track_explanation(
    track_row: pd.Series,
    book_top_moods: Sequence[str],
    book_target_audio: Mapping[str, float],
    audio_score: float,
    semantic_score: float,
    muse_seeds_text: str = "",
    instrumental_threshold: float = INSTRUMENTAL_THRESHOLD,
) -> str:
    """Builds a concise, transparent explanation of why a track fits the book's atmosphere."""
    val = float(track_row["valence"])
    eng = float(track_row["energy"])
    aco = float(track_row["acousticness"])
    instr = float(track_row["instrumentalness"])
    genres = str(track_row.get("genres_text") or track_row.get("track_genre") or "")

    mood_str = ", ".join(list(book_top_moods)[:3])
    mode_label = (
        f"instrumental (instrumentalness={instr:.2f})"
        if instr >= instrumental_threshold
        else f"vocal (instrumentalness={instr:.2f})"
    )

    diffs = {
        "valence": abs(val - float(book_target_audio.get("valence", val))),
        "energy": abs(eng - float(book_target_audio.get("energy", eng))),
        "acousticness": abs(aco - float(book_target_audio.get("acousticness", aco))),
    }
    closest_dim = min(diffs, key=diffs.get)

    parts = [
        f"Matches the book's {mood_str} atmosphere with a {_describe_valence(val)} "
        f"(valence={val:.2f}) and {_describe_energy(eng)} (energy={eng:.2f}), "
        f"featuring {_describe_acousticness(aco)} (acousticness={aco:.2f}; closest alignment: {closest_dim}).",
        f"Genres: {genres} · {mode_label}.",
    ]
    if muse_seeds_text:
        parts.append(f"MuSe mood tags: {muse_seeds_text}.")

    parts.append(f"[audio={audio_score:.2f}, semantic={semantic_score:.2f}]")
    return " ".join(parts)
