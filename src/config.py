"""Centralizirana konfiguracija putanja, shema datasetova i osnovnih parametara projekta."""

from pathlib import Path

# Korijenska mapa projekta
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Mape za podatke i izlazne artefakte
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# Ostale mape projekta
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
APP_DIR: Path = PROJECT_ROOT / "app"

# Izvorne datoteke (data/raw/)
GOODREADS_RAW_PATH: Path = RAW_DATA_DIR / "goodreads_best_books_ever.csv"
SPOTIFY_RAW_PATH: Path = RAW_DATA_DIR / "spotify_tracks.csv"
MUSE_RAW_PATH: Path = RAW_DATA_DIR / "muse_dataset.csv"

# Očišćene datoteke (data/processed/)
GOODREADS_CLEAN_PATH: Path = PROCESSED_DATA_DIR / "goodreads_clean.parquet"
SPOTIFY_CLEAN_PATH: Path = PROCESSED_DATA_DIR / "spotify_clean.parquet"
MUSE_CLEAN_PATH: Path = PROCESSED_DATA_DIR / "muse_clean.parquet"
SPOTIFY_MUSE_BRIDGE_PATH: Path = PROCESSED_DATA_DIR / "spotify_muse_bridge.parquet"

# Artefakti značajki i embeddinga (Korak 3, data/embeddings/)
BOOK_EMBEDDINGS_PATH: Path = EMBEDDINGS_DIR / "book_embeddings.npy"
SPOTIFY_TEXT_EMBEDDINGS_PATH: Path = EMBEDDINGS_DIR / "spotify_text_embeddings.npy"
SPOTIFY_AUDIO_SCALED_PATH: Path = EMBEDDINGS_DIR / "spotify_audio_scaled.npy"
MUSE_SEED_EMBEDDINGS_PATH: Path = EMBEDDINGS_DIR / "muse_seed_embeddings.npy"
MUSE_SEED_PROFILES_PATH: Path = EMBEDDINGS_DIR / "mood_seed_profiles.parquet"
CROSSMODAL_MAPPER_PATH: Path = EMBEDDINGS_DIR / "crossmodal_mapper.joblib"
BOOK_TARGET_PROFILES_PATH: Path = EMBEDDINGS_DIR / "book_target_profiles.parquet"

# Ciljne audio značajke za međumodalno mapiranje (bez instrumentalness/speechiness koji su filtri u Koraku 4)
AUDIO_TARGET_FEATURES: list[str] = [
    "valence",
    "energy",
    "acousticness",
    "danceability",
    "loudness",
    "tempo",
]

VAD_COLUMNS: list[str] = [
    "valence_tags",
    "arousal_tags",
    "dominance_tags",
]

# Provjereni stupci u izvornim skupovima podataka
GOODREADS_KEEP_COLUMNS: list[str] = [
    "bookId",
    "title",
    "series",
    "author",
    "rating",
    "description",
    "language",
    "genres",
    "pages",
    "numRatings",
    "likedPercent",
    "setting",
    "bbeScore",
    "bbeVotes",
]

SPOTIFY_AUDIO_FEATURES: list[str] = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
]

SPOTIFY_CORE_AUDIO_FEATURES: list[str] = [
    "valence",
    "energy",
    "acousticness",
    "instrumentalness",
    "danceability",
    "speechiness",
    "loudness",
    "tempo",
]

SPOTIFY_KEEP_COLUMNS: list[str] = [
    "track_id",
    "artists",
    "album_name",
    "track_name",
    "popularity",
    "duration_ms",
    "explicit",
    *SPOTIFY_AUDIO_FEATURES,
    "track_genre",
]

MUSE_KEEP_COLUMNS: list[str] = [
    "track",
    "artist",
    "seeds",
    "number_of_emotion_tags",
    "valence_tags",
    "arousal_tags",
    "dominance_tags",
    "spotify_id",
    "genre",
]

# Pragovi i postavke čišćenja (Korak 2)
MIN_BOOK_DESCRIPTION_CHARS: int = 50
ALLOWED_BOOK_LANGUAGES: tuple[str, ...] = ("English",)
MIN_TRACK_DURATION_MS: int = 30_000        # 30 sekundi (uklanja kratke zvučne efekte/skitove)
MAX_TRACK_DURATION_MS: int = 1_200_000     # 20 minuta (zadržava klasične stavke)
INSTRUMENTAL_THRESHOLD: float = 0.5        # Zadani prag za podjelu instrumentalna vs. vokalna

# Zadane postavke ponovljivosti i modela
RANDOM_STATE: int = 42
DEFAULT_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
