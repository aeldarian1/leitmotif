"""Demonstracijska skripta za Korak 4: testiranje filtra, rangiranja i objašnjenja."""

from __future__ import annotations

from src.models.recommender import BookMusicRecommender


def _print_result(res, show_explanations: int = 2) -> None:
    info = res.book_info
    ta = info["target_audio"]
    print("=" * 95)
    print(
        f"KNJIGA: {info['title']} | Način: {res.filter_config.vocal_mode.upper()} "
        f"| Kandidata: {res.candidate_pool_size:,}"
    )
    print(f"Žanrovi: {info['genres'][:100]}")
    print(
        f"Top emocije: {', '.join(info['top_moods'])} | Ciljni audio: "
        f"val={ta['valence']:.2f}, eng={ta['energy']:.2f}, aco={ta['acousticness']:.2f}, tmp={ta['tempo']:.0f}"
    )
    print("-" * 95)
    cols = [
        "rank",
        "track_name",
        "artists",
        "track_genre",
        "instrumentalness",
        "valence",
        "energy",
        "acousticness",
        "final_score",
    ]
    preview = res.recommendations[cols].copy()
    preview["track_name"] = preview["track_name"].str.slice(0, 28)
    preview["artists"] = preview["artists"].str.slice(0, 22)
    print(preview.to_string(index=False))
    print("\nPrimjeri objašnjenja:")
    for _, row in res.recommendations.head(show_explanations).iterrows():
        print(f"  #{int(row['rank'])} {row['track_name']} — {row['artists']}:")
        print(f"     {row['explanation']}")


def main() -> None:
    rec = BookMusicRecommender()

    # 1. Poznati naslovi s različitim korisničkim filtrima (instrumental vs vocal vs all)
    for title, mode in [
        ("Dracula", "instrumental"),
        ("1984", "instrumental"),
        ("The Little Prince", "instrumental"),
        ("The Hunger Games", "vocal"),
        ("The Hobbit", "all"),
    ]:
        result = rec.recommend_for_book_title(title, top_k=5, vocal_mode=mode)
        _print_result(result, show_explanations=2)

    # 2. Test slobodnog teksta (knjiga izvan baze)
    custom_result = rec.recommend_for_text(
        title="Nocturne of the Glass City",
        genres="Cyberpunk, Noir, Mystery, Science Fiction",
        description=(
            "In a rain-drenched neon metropolis where memories are traded like contraband, "
            "a solitary detective hunts a vanished composer through misty rooftops, lonely jazz clubs, "
            "and shadowy corporate towers."
        ),
        top_k=5,
        vocal_mode="instrumental",
    )
    _print_result(custom_result, show_explanations=2)


if __name__ == "__main__":
    main()
