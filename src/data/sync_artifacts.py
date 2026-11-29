"""Sync precomputed PageTone runtime artifacts with Hugging Face Hub & deploy Docker Space.

Runtime auto-download (used automatically by app/api.py when HF_ARTIFACTS_REPO is set):
    from src.data.sync_artifacts import ensure_artifacts
    ensure_artifacts()

One-command deployment to Hugging Face Spaces (after `hf auth login`):
    python -m src.data.sync_artifacts --deploy --hf-user <YOUR_HF_USERNAME>
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.config import (
    BOOK_EMBEDDINGS_PATH,
    BOOK_TARGET_PROFILES_PATH,
    CROSSMODAL_MAPPER_PATH,
    GOODREADS_CLEAN_PATH,
    GOODREADS_COVERS_PATH,
    MUSE_SEED_EMBEDDINGS_PATH,
    MUSE_SEED_PROFILES_PATH,
    PROJECT_ROOT,
    SPOTIFY_AUDIO_SCALED_PATH,
    SPOTIFY_CLEAN_PATH,
    SPOTIFY_MUSE_BRIDGE_PATH,
    SPOTIFY_TEXT_EMBEDDINGS_PATH,
)

RUNTIME_ARTIFACTS: tuple[Path, ...] = (
    GOODREADS_CLEAN_PATH,
    GOODREADS_COVERS_PATH,
    SPOTIFY_CLEAN_PATH,
    SPOTIFY_MUSE_BRIDGE_PATH,
    BOOK_EMBEDDINGS_PATH,
    SPOTIFY_TEXT_EMBEDDINGS_PATH,
    SPOTIFY_AUDIO_SCALED_PATH,
    MUSE_SEED_EMBEDDINGS_PATH,
    MUSE_SEED_PROFILES_PATH,
    CROSSMODAL_MAPPER_PATH,
    BOOK_TARGET_PROFILES_PATH,
)

HF_SPACE_FRONTMATTER = """---
title: PageTone
emoji: 🎵
colorFrom: yellow
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Cross-modal literary soundtrack recommender
---

"""


def missing_runtime_artifacts() -> list[Path]:
    """Returns any required runtime artifact paths not currently present on disk."""
    return [p for p in RUNTIME_ARTIFACTS if not p.exists()]


def ensure_artifacts(repo_id: str | None = None) -> None:
    """Downloads missing precomputed artifacts from a Hugging Face Dataset repo when configured."""
    missing = missing_runtime_artifacts()
    if not missing:
        return

    target_repo = repo_id or os.environ.get("HF_ARTIFACTS_REPO", "").strip()
    if not target_repo:
        missing_str = ", ".join(p.relative_to(PROJECT_ROOT).as_posix() for p in missing)
        raise FileNotFoundError(
            f"Missing runtime artifacts ({missing_str}). Run Steps 2–3 locally or set HF_ARTIFACTS_REPO."
        )

    from huggingface_hub import snapshot_download

    print(f"[PageTone] Downloading {len(missing)} precomputed artifacts from HF Dataset '{target_repo}'...")
    snapshot_download(
        repo_id=target_repo,
        repo_type="dataset",
        local_dir=str(PROJECT_ROOT),
        allow_patterns=["data/processed/*.parquet", "data/embeddings/*.npy", "data/embeddings/*.parquet", "data/embeddings/*.joblib"],
    )


def upload_artifacts(dataset_repo_id: str) -> None:
    """Uploads the 11 compact runtime artifacts (~225 MB) to a public Hugging Face Dataset repo."""
    from huggingface_hub import HfApi

    missing = missing_runtime_artifacts()
    if missing:
        raise FileNotFoundError(f"Cannot upload — missing local artifacts: {missing}")

    api = HfApi()
    api.create_repo(repo_id=dataset_repo_id, repo_type="dataset", exist_ok=True, private=False)

    total_mb = sum(p.stat().st_size for p in RUNTIME_ARTIFACTS) / (1024 * 1024)
    print(f"Uploading {len(RUNTIME_ARTIFACTS)} runtime artifacts ({total_mb:.1f} MB) to '{dataset_repo_id}'...")
    for path in RUNTIME_ARTIFACTS:
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        print(f"  -> {rel} ({path.stat().st_size / (1024 * 1024):.2f} MB)")
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=rel,
            repo_id=dataset_repo_id,
            repo_type="dataset",
        )
    print(f"Dataset artifacts uploaded: https://huggingface.co/datasets/{dataset_repo_id}")


def deploy_hf_space(hf_user: str, space_name: str = "pagetone", dataset_name: str = "pagetone-artifacts") -> None:
    """Uploads runtime artifacts and deploys the PageTone Docker Space to Hugging Face Spaces."""
    from huggingface_hub import HfApi

    dataset_repo_id = f"{hf_user}/{dataset_name}"
    space_repo_id = f"{hf_user}/{space_name}"

    upload_artifacts(dataset_repo_id)

    api = HfApi()
    api.create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk="docker",
        exist_ok=True,
        private=False,
    )
    api.add_space_variable(repo_id=space_repo_id, key="HF_ARTIFACTS_REPO", value=dataset_repo_id)

    # Upload clean app/src/reports/Docker files (excluding data/ and .venv/)
    print(f"Uploading PageTone application code to HF Space '{space_repo_id}'...")
    api.upload_folder(
        folder_path=str(PROJECT_ROOT),
        repo_id=space_repo_id,
        repo_type="space",
        ignore_patterns=[
            ".git/**",
            ".venv/**",
            "venv/**",
            "__pycache__/**",
            "**/__pycache__/**",
            ".pytest_cache/**",
            ".github/**",
            "data/**",
            "notebooks/**",
            "tests/**",
            "README.md",
        ],
    )

    # Upload Space README.md with required Hugging Face Docker SDK frontmatter
    readme_body = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    space_readme = (HF_SPACE_FRONTMATTER + readme_body).encode("utf-8")
    api.upload_file(
        path_or_fileobj=space_readme,
        path_in_repo="README.md",
        repo_id=space_repo_id,
        repo_type="space",
    )
    print(f"\nLive Space deploying at: https://huggingface.co/spaces/{space_repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PageTone Hugging Face artifact sync & Spaces deployment.")
    parser.add_argument("--deploy", action="store_true", help="Upload artifacts and deploy Docker Space.")
    parser.add_argument("--hf-user", type=str, default="", help="Your Hugging Face username.")
    parser.add_argument("--space-name", type=str, default="pagetone", help="HF Space name (default: pagetone).")
    parser.add_argument("--dataset-name", type=str, default="pagetone-artifacts", help="HF Dataset name for artifacts.")
    args = parser.parse_args()

    if args.deploy:
        if not args.hf_user.strip():
            raise SystemExit("Error: pass --hf-user <YOUR_HF_USERNAME> with --deploy.")
        deploy_hf_space(hf_user=args.hf_user.strip(), space_name=args.space_name, dataset_name=args.dataset_name)
    else:
        ensure_artifacts()
        print("All runtime artifacts are present.")


if __name__ == "__main__":
    main()
