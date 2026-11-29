"""Jedinstveno sučelje (BookMusicRecommender) za preporuku glazbe iz knjige ili slobodnog teksta."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    AUDIO_TARGET_FEATURES,
    BOOK_EMBEDDINGS_PATH,
    BOOK_TARGET_PROFILES_PATH,
    CROSSMODAL_MAPPER_PATH,
    DEFAULT_EMBEDDING_MODEL,
    MUSE_SEED_EMBEDDINGS_PATH,
    MUSE_SEED_PROFILES_PATH,
    SPOTIFY_AUDIO_SCALED_PATH,
    SPOTIFY_TEXT_EMBEDDINGS_PATH,
)
from src.data.loaders import (
    load_clean_goodreads,
    load_clean_spotify,
    load_spotify_muse_bridge,
)
from src.features.audio_features import CrossModalAudioMapper, project_embeddings_to_mood_seeds
from src.features.embeddings import encode_texts, load_embedding_model
from src.features.text_builders import format_single_book_text
from src.models.explainer import build_track_explanation
from src.models.filtering import MusicFilterConfig, VocalMode, build_candidate_mask
from src.models.ranking import (
    RankingConfig,
    compute_hybrid_scores,
    get_normalized_audio_weights,
    select_diverse_top_k,
)


@dataclass
class RecommendationResult:
    """Rezultat preporuke: profil knjige + rangirana tablica pjesama s objašnjenjima."""

    book_info: dict[str, Any]
    filter_config: MusicFilterConfig
    ranking_config: RankingConfig
    candidate_pool_size: int
    recommendations: pd.DataFrame


class BookMusicRecommender:
    """Međumodalni sustav za preporuku glazbe temeljen na semantičkoj i emocionalnoj analizi knjiga."""

    def __init__(self, embedding_model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.embedding_model_name = embedding_model_name
        self._embedding_model = None  # Lijeno učitavanje samo kod novih tekstualnih upita

        self.books_df = load_clean_goodreads()
        self.spotify_df = load_clean_spotify()
        self.bridge_df = load_spotify_muse_bridge()
        self.book_profiles_df = pd.read_parquet(BOOK_TARGET_PROFILES_PATH)
        self.seed_profiles_df = pd.read_parquet(MUSE_SEED_PROFILES_PATH)

        self.book_embeddings = np.load(BOOK_EMBEDDINGS_PATH).astype(np.float32, copy=False)
        self.spotify_text_embeddings = np.load(SPOTIFY_TEXT_EMBEDDINGS_PATH).astype(np.float32, copy=False)
        self.spotify_audio_scaled = np.load(SPOTIFY_AUDIO_SCALED_PATH).astype(np.float32, copy=False)
        self.seed_embeddings = np.load(MUSE_SEED_EMBEDDINGS_PATH).astype(np.float32, copy=False)
        self.mapper = CrossModalAudioMapper.load(CROSSMODAL_MAPPER_PATH)
        self.audio_weights = get_normalized_audio_weights(AUDIO_TARGET_FEATURES)

        # Brza mapa track_id -> MuSe seeds_text (za dodatna objašnjenja)
        self._bridge_seeds: dict[str, str] = dict(
            zip(
                self.bridge_df["track_id"].astype(str),
                self.bridge_df["seeds_text"].fillna("").astype(str),
            )
        )

    def _get_embedding_model(self):
        if self._embedding_model is None:
            self._embedding_model = load_embedding_model(self.embedding_model_name)
        return self._embedding_model

    def find_book_index(self, title_query: str) -> int:
        """Pronalazi indeks knjige u Goodreads bazi (točno ili djelomično podudaranje po popularnosti)."""
        q = title_query.strip().lower()
        if not q:
            raise ValueError("Naslov knjige ne smije biti prazan.")

        titles_lower = self.books_df["title"].str.lower()
        exact = self.books_df[titles_lower == q]
        if not exact.empty:
            return int(exact.sort_values(by="numRatings", ascending=False).index[0])

        starts = self.books_df[titles_lower.str.startswith(q)]
        if not starts.empty:
            return int(starts.sort_values(by="numRatings", ascending=False).index[0])

        contains = self.books_df[titles_lower.str.contains(q, regex=False)]
        if not contains.empty:
            return int(contains.sort_values(by="numRatings", ascending=False).index[0])

        raise LookupError(f"Knjiga '{title_query}' nije pronađena u očišćenoj Goodreads bazi.")

    def _recommend_from_vectors(
        self,
        book_info: dict[str, Any],
        book_embedding: np.ndarray,
        mood_embedding: np.ndarray,
        target_audio_scaled: np.ndarray,
        target_audio_raw: dict[str, float],
        top_k: int = 10,
        filter_config: MusicFilterConfig | None = None,
        ranking_config: RankingConfig | None = None,
    ) -> RecommendationResult:
        f_cfg = filter_config or MusicFilterConfig()
        r_cfg = ranking_config or RankingConfig()

        cand_mask = build_candidate_mask(self.spotify_df, f_cfg)
        cand_indices = np.flatnonzero(cand_mask)
        if len(cand_indices) == 0:
            raise ValueError("Nijedna pjesma ne zadovoljava zadane filtre.")

        cand_audio = self.spotify_audio_scaled[cand_indices]
        cand_text = self.spotify_text_embeddings[cand_indices]
        cand_pop = self.spotify_df["popularity"].to_numpy(dtype=np.float32)[cand_indices]
        cand_artists = self.spotify_df["artists"].to_numpy()[cand_indices]

        scores = compute_hybrid_scores(
            target_audio_scaled=target_audio_scaled,
            book_embedding=book_embedding,
            mood_embedding=mood_embedding,
            cand_audio_scaled=cand_audio,
            cand_text_embeddings=cand_text,
            cand_popularity=cand_pop,
            config=r_cfg,
            audio_weights=self.audio_weights,
        )

        selected_rel = select_diverse_top_k(
            final_scores=scores["final_score"],
            cand_text_embeddings=cand_text,
            cand_audio_scaled=cand_audio,
            cand_artists=cand_artists,
            top_k=top_k,
            config=r_cfg,
        )
        selected_global = cand_indices[selected_rel]

        recs = self.spotify_df.iloc[selected_global][
            [
                "track_id",
                "track_name",
                "artists",
                "album_name",
                "track_genre",
                "genres_text",
                "popularity",
                "instrumentalness",
                "valence",
                "energy",
                "acousticness",
                "danceability",
                "loudness",
                "tempo",
            ]
        ].copy()
        recs = recs.reset_index(drop=True)
        recs.insert(0, "rank", np.arange(1, len(recs) + 1))

        recs["audio_sim"] = np.round(scores["audio_sim"][selected_rel], 4)
        recs["audio_cosine"] = np.round(scores["audio_cosine"][selected_rel], 4)
        recs["semantic_raw"] = np.round(scores["semantic_raw"][selected_rel], 4)
        recs["audio_score"] = np.round(scores["audio_norm"][selected_rel], 4)
        recs["semantic_score"] = np.round(scores["semantic_norm"][selected_rel], 4)
        recs["final_score"] = np.round(scores["final_score"][selected_rel], 4)

        explanations = []
        top_moods = book_info.get("top_moods", [])
        for _, row in recs.iterrows():
            seeds_txt = self._bridge_seeds.get(str(row["track_id"]), "")
            explanations.append(
                build_track_explanation(
                    track_row=row,
                    book_top_moods=top_moods,
                    book_target_audio=target_audio_raw,
                    audio_score=float(row["audio_score"]),
                    semantic_score=float(row["semantic_score"]),
                    muse_seeds_text=seeds_txt,
                    instrumental_threshold=f_cfg.instrumental_threshold,
                )
            )
        recs["explanation"] = explanations

        return RecommendationResult(
            book_info=book_info,
            filter_config=f_cfg,
            ranking_config=r_cfg,
            candidate_pool_size=int(len(cand_indices)),
            recommendations=recs,
        )

    def recommend_for_book_index(
        self,
        book_index: int,
        top_k: int = 10,
        vocal_mode: VocalMode = "all",
        filter_config: MusicFilterConfig | None = None,
        ranking_config: RankingConfig | None = None,
    ) -> RecommendationResult:
        """Preporučuje glazbu za knjigu zadanu indeksom u očišćenoj Goodreads tablici."""
        f_cfg = filter_config or MusicFilterConfig(vocal_mode=vocal_mode)
        row = self.books_df.iloc[book_index]
        prof = self.book_profiles_df.iloc[book_index]

        book_emb = self.book_embeddings[book_index]
        mood_emb, _, top_seeds, _ = project_embeddings_to_mood_seeds(
            query_embeddings=book_emb[None, :],
            seed_embeddings=self.seed_embeddings,
            seed_profiles=self.seed_profiles_df,
            top_k=8,
            temperature=0.04,
            seed_sim_mean=self.mapper.seed_sim_mean,
            seed_sim_std=self.mapper.seed_sim_std,
        )

        target_audio_scaled = np.array(
            [float(prof[f"pred_scaled_{f}"]) for f in AUDIO_TARGET_FEATURES], dtype=np.float32
        )
        target_audio_raw = {f: round(float(prof[f"pred_{f}"]), 3) for f in AUDIO_TARGET_FEATURES}

        book_info = {
            "source": "goodreads",
            "book_index": int(book_index),
            "bookId": str(row["bookId"]),
            "title": str(row["title"]),
            "author": str(row["author"]),
            "genres": str(row["genres_text"]),
            "top_moods": list(top_seeds[0][:5]),
            "target_audio": target_audio_raw,
        }
        return self._recommend_from_vectors(
            book_info=book_info,
            book_embedding=book_emb,
            mood_embedding=mood_emb[0],
            target_audio_scaled=target_audio_scaled,
            target_audio_raw=target_audio_raw,
            top_k=top_k,
            filter_config=f_cfg,
            ranking_config=ranking_config,
        )

    def recommend_for_book_title(
        self,
        title_query: str,
        top_k: int = 10,
        vocal_mode: VocalMode = "all",
        filter_config: MusicFilterConfig | None = None,
        ranking_config: RankingConfig | None = None,
    ) -> RecommendationResult:
        """Pronalazi knjigu po naslovu u Goodreads bazi i vraća rangirane preporuke."""
        idx = self.find_book_index(title_query)
        return self.recommend_for_book_index(
            book_index=idx,
            top_k=top_k,
            vocal_mode=vocal_mode,
            filter_config=filter_config,
            ranking_config=ranking_config,
        )

    def recommend_for_text(
        self,
        description: str,
        title: str = "",
        genres: str | list[str] = "",
        top_k: int = 10,
        vocal_mode: VocalMode = "all",
        filter_config: MusicFilterConfig | None = None,
        ranking_config: RankingConfig | None = None,
    ) -> RecommendationResult:
        """Preporučuje glazbu za proizvoljan novi tekstualni opis i žanr knjige (izvan baze)."""
        f_cfg = filter_config or MusicFilterConfig(vocal_mode=vocal_mode)
        formatted = format_single_book_text(title=title, genres=genres, description=description)
        model = self._get_embedding_model()
        book_emb = encode_texts([formatted], model=model, show_progress_bar=False)[0]

        mood_emb, pred_vad, top_seeds, _ = project_embeddings_to_mood_seeds(
            query_embeddings=book_emb[None, :],
            seed_embeddings=self.seed_embeddings,
            seed_profiles=self.seed_profiles_df,
            top_k=8,
            temperature=0.04,
            seed_sim_mean=self.mapper.seed_sim_mean,
            seed_sim_std=self.mapper.seed_sim_std,
        )
        target_audio_scaled = self.mapper.predict_scaled(mood_emb, pred_vad)[0]
        target_audio_raw_arr = self.mapper.predict_raw(mood_emb, pred_vad)[0]
        target_audio_raw = {
            f: round(float(target_audio_raw_arr[i]), 3) for i, f in enumerate(AUDIO_TARGET_FEATURES)
        }

        genres_display = ", ".join(genres) if isinstance(genres, list) else str(genres)
        book_info = {
            "source": "custom_text",
            "title": title or "(Vlastiti unos)",
            "author": "",
            "genres": genres_display,
            "top_moods": list(top_seeds[0][:5]),
            "target_audio": target_audio_raw,
        }
        return self._recommend_from_vectors(
            book_info=book_info,
            book_embedding=book_emb,
            mood_embedding=mood_emb[0],
            target_audio_scaled=target_audio_scaled,
            target_audio_raw=target_audio_raw,
            top_k=top_k,
            filter_config=f_cfg,
            ranking_config=ranking_config,
        )
