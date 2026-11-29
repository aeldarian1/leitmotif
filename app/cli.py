"""CLI interface for Leitmotif — Cross-Modal Literary Soundtrack Recommender.

Examples:
    python -m app.cli --title "Dracula" --mode instrumental --top-k 5
    python -m app.cli --title "Nocturne" --genres "Sci-Fi, Noir" --description "A dark neon city..." --mode instrumental
"""

from __future__ import annotations

import argparse

from src.models.filtering import MusicFilterConfig
from src.models.recommender import BookMusicRecommender


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leitmotif — Cross-Modal Literary Soundtrack Recommender (CLI)."
    )
    parser.add_argument("--title", type=str, default="", help="Book title from the Goodreads catalog or custom input.")
    parser.add_argument("--description", type=str, default="", help="Custom book synopsis/mood description.")
    parser.add_argument("--genres", type=str, default="", help="Comma-separated genres for custom text input.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["all", "instrumental", "vocal"],
        default="instrumental",
        help="Music filter mode: all, instrumental, or vocal (default: instrumental).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of tracks to recommend (default: 5).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Instrumentalness threshold (default: 0.5).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.title and not args.description:
        raise SystemExit("Error: provide --title (Goodreads lookup) or --description (custom text).")

    recommender = BookMusicRecommender()
    f_cfg = MusicFilterConfig(vocal_mode=args.mode, instrumental_threshold=args.threshold)

    if args.description.strip():
        result = recommender.recommend_for_text(
            title=args.title or "Untitled Book",
            genres=args.genres,
            description=args.description,
            top_k=args.top_k,
            filter_config=f_cfg,
        )
    else:
        result = recommender.recommend_for_book_title(
            title_query=args.title,
            top_k=args.top_k,
            filter_config=f_cfg,
        )

    info = result.book_info
    ta = info["target_audio"]
    print("=" * 90)
    print(f"BOOK: {info['title']} | Mode: {args.mode.upper()} | Candidates: {result.candidate_pool_size:,}")
    print(f"Detected moods: {', '.join(info['top_moods'])}")
    print(
        f"Target audio: valence={ta['valence']:.2f}, energy={ta['energy']:.2f}, "
        f"acousticness={ta['acousticness']:.2f}, tempo={ta['tempo']:.0f} BPM"
    )
    print("=" * 90)
    for _, row in result.recommendations.iterrows():
        print(
            f"#{int(row['rank'])}. {row['track_name']} — {row['artists']} "
            f"[{row['track_genre']} | score={row['final_score']:.2f}]"
        )
        print(f"    Spotify: https://open.spotify.com/track/{row['track_id']}")
        print(f"    {row['explanation']}\n")


if __name__ == "__main__":
    main()
