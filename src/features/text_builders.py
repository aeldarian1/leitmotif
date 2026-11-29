"""Structured text formatters and blurb cleaning for Goodreads books, MuSe moods, and Spotify tracks."""

from __future__ import annotations

import ast
import re

import pandas as pd

# Regex patterns removing Goodreads marketing boilerplate while preserving plot & atmosphere
_MARKETING_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)^\s*(?:an?\s+)?(?:instant\s+)?(?:#\s*1\s+|no\.?\s*1\s+)?(?:new york times|usa today|sunday times|international|national|wall street journal|amazon|goodreads|indie)\b[^.\n]{0,100}\bbestseller\b[^.\n]*[.!?\n]*",
    ),
    re.compile(
        r"(?i)^\s*(?:alternate|alternative)\s+cover\s+edition\s+(?:for|of)\s+isbn[^\n.]*[.\n]*",
    ),
    re.compile(
        r"(?i)^\s*(?:librarian'?s?\s+note|note\s+to\s+readers?|editor'?s?\s+note)\s*:[^\n.]*[.\n]*",
    ),
    re.compile(
        r"(?i)\b(?:over|more\s+than)\s+\d+(?:[.,]\d+)?\s*(?:million|thousand)\s+copies\s+(?:sold|in\s+print)\b[^.\n]*[.]?",
    ),
    re.compile(
        r"(?i)\bnow\s+a\s+major\s+(?:motion\s+picture|netflix|hbo|tv|television|apple\s+tv|amazon)\b[^.\n]*[.]?",
    ),
    re.compile(
        r"(?i)\bwinner\s+of\s+the\s+(?:pulitzer|newbery|booker|national\s+book|hugo|nebula|goodreads\s+choice|costa|carnegie|edgar)\b[^.\n]*[.]?",
    ),
    re.compile(
        r"(?i)\btranslated\s+(?:from\s+the\s+\w+\s+)?into\s+(?:over\s+)?\d+\s+languages\b[^.\n]*[.]?",
    ),
)

_WHITESPACE_RE = re.compile(r"\s+")


def clean_book_blurb(description: str) -> str:
    """Strips Goodreads marketing boilerplate (bestseller banners, ISBN notices, tie-ins) from a synopsis.

    Falls back to the original trimmed description if stripping would remove almost everything.
    """
    raw = (description or "").strip()
    if not raw:
        return ""
    cleaned = raw
    for pat in _MARKETING_LINE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" -–—:;,.")
    if len(cleaned) < 40:
        return _WHITESPACE_RE.sub(" ", raw)
    return cleaned


def parse_setting_text(setting_raw: str | list[str] | None, max_items: int = 3) -> str:
    """Parses and deduplicates Goodreads setting lists into a concise phrase."""
    if setting_raw is None:
        return ""
    items: list[str]
    if isinstance(setting_raw, (list, tuple)):
        items = [str(x).strip() for x in setting_raw if str(x).strip()]
    else:
        raw = str(setting_raw).strip()
        if not raw or raw in ("[]", "nan", "None"):
            return ""
        if raw.startswith("[") and raw.endswith("]"):
            try:
                parsed = ast.literal_eval(raw)
                items = [str(x).strip() for x in parsed if str(x).strip()] if isinstance(parsed, list) else [raw]
            except (ValueError, SyntaxError):
                items = [raw]
        else:
            items = [p.strip() for p in raw.split(",") if p.strip()]

    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(item)
        if len(deduped) >= max_items:
            break
    return "; ".join(deduped)


def format_single_book_text(
    title: str,
    description: str,
    genres: str | list[str] | None = None,
    setting: str | list[str] | None = None,
) -> str:
    """Formats a book's metadata, setting, and cleaned synopsis for Sentence-BERT encoding.

    Genres and setting are placed ahead of the synopsis so they remain inside the transformer's
    context window even for long descriptions.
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

    setting_clean = parse_setting_text(setting)
    if setting_clean:
        parts.append(f"Setting: {setting_clean}.")

    desc_clean = clean_book_blurb(description)
    if desc_clean:
        parts.append(f"Description: {desc_clean}")

    return " ".join(parts)


def build_book_texts(books_df: pd.DataFrame) -> list[str]:
    """Builds formatted semantic texts (including setting and cleaned blurbs) for all Goodreads books."""
    titles = books_df["title"].fillna("").astype(str).tolist()
    genres = books_df["genres_text"].fillna("").astype(str).tolist()
    descriptions = books_df["description"].fillna("").astype(str).tolist()
    settings = (
        books_df["setting"].fillna("").astype(str).tolist()
        if "setting" in books_df.columns
        else [""] * len(books_df)
    )
    return [
        format_single_book_text(title=t, genres=g, setting=s, description=d)
        for t, g, s, d in zip(titles, genres, settings, descriptions)
    ]


def format_mood_seed_text(seed: str) -> str:
    """Formats a single MuSe emotional seed tag into a descriptive prompt."""
    return f"Emotional mood, tone, and atmosphere: {seed.strip()}."


def build_bridge_texts(bridge_df: pd.DataFrame, include_genre: bool = False) -> list[str]:
    """Formats semantic texts for the Spotify–MuSe bridge.

    Defaults to `include_genre=False` so the training prompt exactly matches the
    mood-seed projection space used at inference time.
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
    """Builds a uniform semantic text string for every track in the Spotify catalog.

    Using an identical template across all tracks avoids template-asymmetry bias toward
    the small bridged subset that carries MuSe tags.
    """
    _ = bridge_df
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
