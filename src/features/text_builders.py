"""Funkcije za strukturirano oblikovanje teksta knjiga, emocionalnih tagova i glazbe."""

from __future__ import annotations

import pandas as pd


def format_single_book_text(
    title: str,
    description: str,
    genres: str | list[str] | None = None,
    setting: str | None = None,
) -> str:
    """Oblikuje strukturirani tekstualni opis pojedine knjige za Sentence-BERT.

    Žanrovi se stavljaju ispred opisa kako bi uvijek ostali unutar kontekstnog prozora
    transformera čak i kod vrlo dugih sažetaka.
    """
    parts: list[str] = []
    title_clean = (title or "").strip()
    if title_clean:
        parts.append(f"Book title: {title_clean}.")

    if isinstance(genres, list):
        genres_clean = ", ".join(str(g).strip() for g in genres if str(g).strip())
    else:
        genres_clean = (genres or "").strip()
    if genres_clean:
        parts.append(f"Genres: {genres_clean}.")

    setting_clean = (setting or "").strip()
    if setting_clean and setting_clean != "[]":
        parts.append(f"Setting: {setting_clean}.")

    desc_clean = (description or "").strip()
    if desc_clean:
        parts.append(f"Description: {desc_clean}")

    return " ".join(parts)


def build_book_texts(books_df: pd.DataFrame) -> list[str]:
    """Kreira listu tekstova za sve knjige u očišćenom Goodreads DataFrameu."""
    titles = books_df["title"].fillna("").astype(str).tolist()
    genres = books_df["genres_text"].fillna("").astype(str).tolist()
    descriptions = books_df["description"].fillna("").astype(str).tolist()
    return [
        format_single_book_text(title=t, genres=g, description=d)
        for t, g, d in zip(titles, genres, descriptions)
    ]


def format_mood_seed_text(seed: str) -> str:
    """Oblikuje tekstualnu frazu za pojedini MuSe emocionalni tag."""
    return f"Emotional mood, tone, and atmosphere: {seed.strip()}."


def build_bridge_texts(bridge_df: pd.DataFrame, include_genre: bool = False) -> list[str]:
    """Oblikuje semantički tekst za zapise u Spotify–MuSe mostu.

    Zadano (`include_genre=False`) koristi identičan predložak kao `format_mood_seed_text`
    kako bi prostor treniranja regresora bio potpuno usklađen s projekcijom knjiga na
    MuSe emocionalne tagove bez domenskog pomaka.
    """
    seeds_col = bridge_df["seeds_text"].fillna("").astype(str).tolist()
    if not include_genre:
        return [format_mood_seed_text(seeds) for seeds in seeds_col]

    muse_genre_col = bridge_df["muse_genre"].fillna("").astype(str).tolist()
    sp_genre_col = bridge_df["genres_text"].fillna("").astype(str).tolist()
    texts: list[str] = []
    for seeds, mg, sg in zip(seeds_col, muse_genre_col, sp_genre_col):
        genre_str = mg if mg else sg
        if genre_str:
            texts.append(f"Emotional mood, tone, and atmosphere: {seeds}. Music genre: {genre_str}.")
        else:
            texts.append(format_mood_seed_text(seeds))
    return texts


def build_spotify_texts(
    spotify_df: pd.DataFrame,
    bridge_df: pd.DataFrame | None = None,
) -> list[str]:
    """Oblikuje ujednačen semantički tekst za svaki Spotify zapis iz stvarnih metapodataka.

    Koristi identičan predložak za cijeli katalog (žanrovi, naziv pjesme i albuma) kako bi
    se izbjegla pristranost prema malom podskupu (2,5%) pjesama koje imaju MuSe tagove.
    """
    _ = bridge_df  # Zadržano radi kompatibilnosti potpisa; MuSe tagovi koriste se u mostu i objašnjenjima
    genres = spotify_df["genres_text"].fillna("").astype(str).tolist()
    tracks = spotify_df["track_name"].fillna("").astype(str).tolist()
    albums = spotify_df["album_name"].fillna("").astype(str).tolist()

    texts: list[str] = []
    for g, tr, alb in zip(genres, tracks, albums):
        parts = [f"Music genres: {g}."]
        if tr:
            parts.append(f"Track: {tr}.")
        if alb and alb.lower() != tr.lower():
            parts.append(f"Album: {alb}.")
        texts.append(" ".join(parts))
    return texts
