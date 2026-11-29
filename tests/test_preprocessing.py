"""Unit tests for data cleaning, normalization, and Spotify–MuSe bridge building."""

from __future__ import annotations

import pandas as pd

from src.data.preprocessing import (
    build_spotify_muse_bridge,
    clean_goodreads,
    clean_muse,
    clean_spotify,
    parse_string_list,
)


def test_parse_string_list_variants():
    assert parse_string_list("['Fantasy', 'Horror']") == ["Fantasy", "Horror"]
    assert parse_string_list("[]") == []
    assert parse_string_list(None) == []
    assert parse_string_list("ambient, classical") == ["ambient", "classical"]


def test_clean_goodreads_filters_language_length_and_deduplicates():
    raw = pd.DataFrame(
        [
            {
                "bookId": "1",
                "title": "Dune",
                "series": "Dune #1",
                "author": "Frank Herbert",
                "rating": 4.25,
                "description": "Set on the desert planet Arrakis, Dune tells the story of Paul Atreides and imperial politics.",
                "language": "English",
                "genres": "['Science Fiction', 'Fantasy']",
                "pages": 600,
                "numRatings": 500_000,
                "likedPercent": 95,
                "setting": "['Arrakis']",
                "bbeScore": 1000,
                "bbeVotes": 100,
            },
            {
                # Duplicate title/author with fewer ratings -> should be dropped
                "bookId": "1b",
                "title": "Dune",
                "series": "Dune #1",
                "author": "Frank Herbert",
                "rating": 4.20,
                "description": "Set on the desert planet Arrakis, Dune tells the story of Paul Atreides and imperial politics.",
                "language": "English",
                "genres": "['Science Fiction']",
                "pages": 600,
                "numRatings": 10_000,
                "likedPercent": 94,
                "setting": "[]",
                "bbeScore": 100,
                "bbeVotes": 10,
            },
            {
                # Non-English -> should be filtered out
                "bookId": "2",
                "title": "Le Petit Prince",
                "series": "",
                "author": "Antoine de Saint-Exupéry",
                "rating": 4.30,
                "description": "Un pilote s'écrase dans le désert du Sahara et rencontre un petit prince venu d'une autre planète.",
                "language": "French",
                "genres": "['Classics']",
                "pages": 96,
                "numRatings": 900_000,
                "likedPercent": 96,
                "setting": "[]",
                "bbeScore": 2000,
                "bbeVotes": 200,
            },
            {
                # Too short description -> should be filtered out
                "bookId": "3",
                "title": "Short Desc Book",
                "series": "",
                "author": "Someone",
                "rating": 3.5,
                "description": "Too short.",
                "language": "English",
                "genres": "['Fiction']",
                "pages": 120,
                "numRatings": 500,
                "likedPercent": 80,
                "setting": "[]",
                "bbeScore": 5,
                "bbeVotes": 1,
            },
        ]
    )

    cleaned, report = clean_goodreads(raw)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["bookId"] == "1"
    assert cleaned.iloc[0]["genres_list"] == ["Science Fiction", "Fantasy"]
    assert report.initial_rows == 4
    assert report.final_rows == 1


def test_clean_spotify_aggregates_genres_and_filters_invalid_rows():
    base = {
        "album_name": "Night Album",
        "duration_ms": 210_000,
        "explicit": False,
        "danceability": 0.45,
        "energy": 0.60,
        "key": 5,
        "loudness": -9.0,
        "mode": 0,
        "speechiness": 0.04,
        "acousticness": 0.25,
        "instrumentalness": 0.85,
        "liveness": 0.12,
        "valence": 0.30,
        "tempo": 118.0,
        "time_signature": 4,
    }
    raw = pd.DataFrame(
        [
            {"track_id": "t1", "artists": "Artist A", "track_name": "Nocturne", "popularity": 60, "track_genre": "ambient", **base},
            {"track_id": "t1", "artists": "Artist A", "track_name": "Nocturne", "popularity": 55, "track_genre": "classical", **base},
            # Invalid tempo = 0 -> dropped
            {"track_id": "t2", "artists": "Artist B", "track_name": "Broken", "popularity": 40, "track_genre": "piano", **{**base, "tempo": 0.0}},
        ]
    )

    cleaned, report = clean_spotify(raw)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["genres_list"] == ["ambient", "classical"]
    assert bool(cleaned.iloc[0]["is_instrumental"]) is True
    assert report.final_rows == 1


def test_clean_muse_and_bridge_matching():
    raw_muse = pd.DataFrame(
        [
            {
                "track": "Nocturne",
                "artist": "Artist A",
                "seeds": "['dark', 'eerie']",
                "number_of_emotion_tags": 12,
                "valence_tags": 3.2,
                "arousal_tags": 4.8,
                "dominance_tags": 5.0,
                "spotify_id": "t1",
                "genre": "ambient",
            },
            {
                "track": "Sunrise",
                "artist": "Artist B",
                "seeds": "['peaceful']",
                "number_of_emotion_tags": 5,
                "valence_tags": 7.1,
                "arousal_tags": 3.0,
                "dominance_tags": 6.0,
                "spotify_id": "",
                "genre": "acoustic",
            },
        ]
    )
    clean_mu, _ = clean_muse(raw_muse)
    assert len(clean_mu) == 2

    spotify_clean = pd.DataFrame(
        [
            {
                "track_id": "t1",
                "track_name": "Nocturne",
                "artists": "Artist A",
                "track_genre": "ambient",
                "genres_text": "ambient",
                "valence": 0.3,
                "energy": 0.5,
                "acousticness": 0.4,
                "danceability": 0.4,
                "loudness": -10.0,
                "tempo": 110.0,
            },
            {
                "track_id": "t2",
                "track_name": "Sunrise",
                "artists": "Artist B",
                "track_genre": "acoustic",
                "genres_text": "acoustic",
                "valence": 0.7,
                "energy": 0.3,
                "acousticness": 0.8,
                "danceability": 0.5,
                "loudness": -12.0,
                "tempo": 95.0,
            },
        ]
    )
    bridge, stats = build_spotify_muse_bridge(spotify_clean, clean_mu)
    assert stats["matched_by_spotify_id"] == 1
    assert stats["matched_by_track_artist"] == 1
    assert len(bridge) == 2
