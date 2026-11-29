"""Centralized project paths, verified dataset schemas, and core hyperparameters."""

from pathlib import Path

# Project root directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data and report artifact directories
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# Other project directories
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
APP_DIR: Path = PROJECT_ROOT / "app"

# Raw datasets (data/raw/)
GOODREADS_RAW_PATH: Path = RAW_DATA_DIR / "goodreads_best_books_ever.csv"
SPOTIFY_RAW_PATH: Path = RAW_DATA_DIR / "spotify_tracks.csv"
SPOTIFY_EXTENDED_RAW_PATH: Path = RAW_DATA_DIR / "spotify_tracks_extended.csv"
MUSE_RAW_PATH: Path = RAW_DATA_DIR / "muse_dataset.csv"

# Cleaned datasets (data/processed/)
GOODREADS_CLEAN_PATH: Path = PROCESSED_DATA_DIR / "goodreads_clean.parquet"
GOODREADS_COVERS_PATH: Path = PROCESSED_DATA_DIR / "goodreads_covers.parquet"
SPOTIFY_CLEAN_PATH: Path = PROCESSED_DATA_DIR / "spotify_clean.parquet"
MUSE_CLEAN_PATH: Path = PROCESSED_DATA_DIR / "muse_clean.parquet"
SPOTIFY_MUSE_BRIDGE_PATH: Path = PROCESSED_DATA_DIR / "spotify_muse_bridge.parquet"

# Feature and embedding artifacts (Step 3, data/embeddings/)
BOOK_EMBEDDINGS_PATH: Path = EMBEDDINGS_DIR / "book_embeddings.npy"
SPOTIFY_TEXT_EMBEDDINGS_PATH: Path = EMBEDDINGS_DIR / "spotify_text_embeddings.npy"
SPOTIFY_AUDIO_SCALED_PATH: Path = EMBEDDINGS_DIR / "spotify_audio_scaled.npy"
SPOTIFY_PRED_MOOD_PATH: Path = EMBEDDINGS_DIR / "spotify_pred_mood_embeddings.npy"
MUSE_SEED_EMBEDDINGS_PATH: Path = EMBEDDINGS_DIR / "muse_seed_embeddings.npy"
MUSE_SEED_PROFILES_PATH: Path = EMBEDDINGS_DIR / "mood_seed_profiles.parquet"
CROSSMODAL_MAPPER_PATH: Path = EMBEDDINGS_DIR / "crossmodal_mapper.joblib"
BOOK_TARGET_PROFILES_PATH: Path = EMBEDDINGS_DIR / "book_target_profiles.parquet"

# v3 PyTorch Contrastive Dual-Encoder artifacts (data/embeddings/)
DUAL_ENCODER_MODEL_PATH: Path = EMBEDDINGS_DIR / "dual_encoder.pt"
DUAL_ENCODER_PREPROC_PATH: Path = EMBEDDINGS_DIR / "dual_encoder_preproc.joblib"
BOOK_JOINT_EMBEDDINGS_PATH: Path = EMBEDDINGS_DIR / "book_joint_embeddings.npy"
SPOTIFY_JOINT_EMBEDDINGS_PATH: Path = EMBEDDINGS_DIR / "spotify_joint_embeddings.npy"
JOINT_EMBEDDING_DIM: int = 256

# Target audio features for cross-modal mapping (instrumentalness/speechiness are filter axes in Step 4)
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

# Verified columns in raw datasets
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

# Cleaning thresholds and defaults (Step 2)
MIN_BOOK_DESCRIPTION_CHARS: int = 50
ALLOWED_BOOK_LANGUAGES: tuple[str, ...] = ("English",)
MIN_TRACK_DURATION_MS: int = 30_000        # 30 seconds (removes short skits/effects)
MAX_TRACK_DURATION_MS: int = 1_200_000     # 20 minutes (retains classical movements)
INSTRUMENTAL_THRESHOLD: float = 0.5        # Default threshold separating instrumental vs. vocal

# Reproducibility and default encoder settings
RANDOM_STATE: int = 42
DEFAULT_EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
EXTENDED_SPOTIFY_MIN_POPULARITY: int = 25  # Quality filter for the 2.17M extended catalog

# Non-emotional or lexical-trap MuSe seed tags excluded from book-to-mood projection
EXCLUDED_BOOK_MOOD_SEEDS: frozenset[str] = frozenset(
    {
        "athletic",
        "brassy",
        "circular",
        "clinical",
        "crunchy",
        "druggy",
        "erotic",
        "flashy",
        "freewheeling",
        "greasy",
        "halloween",
        "hungry",
        "knotty",
        "messy",
        "motoric",
        "narcotic",
        "ramshackle",
        "scary music",
        "sexual",
        "sexy",
        "sleazy",
        "slick",
        "spicy",
        "street-smart",
        "sugary",
        "technical",
        "thuggish",
        "trashy",
        "virile",
    }
)
