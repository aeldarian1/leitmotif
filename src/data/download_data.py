"""Download raw public datasets (Goodreads BBE, Spotify Tracks, MuSe) into data/raw/.

Usage:
    python -m src.data.download_data
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

from tqdm import tqdm

from src.config import (
    GOODREADS_RAW_PATH,
    MUSE_RAW_PATH,
    RAW_DATA_DIR,
    SPOTIFY_EXTENDED_RAW_PATH,
    SPOTIFY_RAW_PATH,
)

DATASET_URLS: dict[str, tuple[str, Path]] = {
    "Goodreads Best Books Ever (Zenodo 4265096)": (
        "https://zenodo.org/api/records/4265096/files/books_1.Best_Books_Ever.csv/content",
        GOODREADS_RAW_PATH,
    ),
    "Spotify Tracks Dataset 114k (Hugging Face)": (
        "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv",
        SPOTIFY_RAW_PATH,
    ),
    "Spotify Extended Tracks 2.17M (Hugging Face)": (
        "https://huggingface.co/datasets/ConquestAce/spotify-songs/resolve/main/cleaned_merged_df.csv",
        SPOTIFY_EXTENDED_RAW_PATH,
    ),
    "MuSe Musical Sentiment Dataset (Zenodo 8104629)": (
        "https://zenodo.org/api/records/8104629/files/muse_dataset.csv/content",
        MUSE_RAW_PATH,
    ),
}


def download_file(url: str, dest: Path, label: str, chunk_size: int = 1024 * 256) -> None:
    """Streams a remote file to disk with a progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Leitmotif-Dataset-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        with open(dest, "wb") as out_f, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=label,
        ) as pbar:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                pbar.update(len(chunk))


def download_all(overwrite: bool = False) -> None:
    """Downloads all three public datasets into data/raw/ if not already present."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for label, (url, dest) in DATASET_URLS.items():
        if dest.exists() and not overwrite:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[skip] {label} already exists ({dest.name}, {size_mb:.1f} MB)")
            continue
        print(f"[download] {label} -> {dest}")
        download_file(url, dest, label=dest.name)


if __name__ == "__main__":
    download_all()
