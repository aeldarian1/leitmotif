"""Unit tests for Leitmotif v3: blurb cleaning, rich song features, retrieval metrics, and PyTorch Dual-Encoder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.dual_encoder import (
    RICH_AUDIO_FEATURE_NAMES,
    build_rich_song_audio_matrix,
    compute_multipositive_clip_loss,
    create_dual_encoder_module,
    evaluate_crossmodal_retrieval,
)
from src.features.text_builders import clean_book_blurb, format_single_book_text, parse_setting_text


def test_clean_book_blurb_strips_marketing_fluff_and_preserves_plot():
    raw = (
        "#1 New York Times Bestseller! Over 10 million copies sold worldwide. "
        "Winner of the Pulitzer Prize for Fiction. "
        "A young detective investigates a series of eerie disappearances across foggy Victorian London."
    )
    cleaned = clean_book_blurb(raw)
    assert "New York Times" not in cleaned
    assert "million copies" not in cleaned
    assert "Pulitzer" not in cleaned
    assert "Victorian London" in cleaned


def test_parse_setting_text_deduplicates_and_formats():
    raw = "['London, England', 'Hogwarts (UK)', 'London, England', 'Scotland']"
    parsed = parse_setting_text(raw, max_items=3)
    assert parsed == "London, England; Hogwarts (UK); Scotland"
    assert parse_setting_text("[]") == ""
    formatted = format_single_book_text(
        title="Dracula",
        genres="Horror, Gothic",
        setting="['Transylvania', 'London']",
        description="Alternate cover edition for ISBN 12345. Jonathan Harker travels east to Castle Dracula in the Carpathians.",
    )
    assert "Setting: Transylvania; London." in formatted
    assert "ISBN" not in formatted


def test_build_rich_song_audio_matrix_shape_and_interactions():
    df = pd.DataFrame(
        [
            {
                "valence": 0.2,
                "energy": 0.8,
                "acousticness": 0.9,
                "danceability": 0.3,
                "loudness": -12.0,
                "tempo": 110.0,
                "instrumentalness": 0.8,
                "speechiness": 0.04,
                "liveness": 0.1,
                "mode": 0,  # minor
                "key": 3,
                "time_signature": 4,
                "duration_ms": 240_000,
            },
            {
                "valence": 0.9,
                "energy": 0.9,
                "acousticness": 0.1,
                "danceability": 0.8,
                "loudness": -4.0,
                "tempo": 128.0,
                "instrumentalness": 0.0,
                "speechiness": 0.08,
                "liveness": 0.2,
                "mode": 1,  # major
                "key": 0,
                "time_signature": 4,
                "duration_ms": 180_000,
            },
        ]
    )
    mat = build_rich_song_audio_matrix(df)
    assert mat.shape == (2, len(RICH_AUDIO_FEATURE_NAMES))
    assert np.all(np.isfinite(mat))
    # minor_darkness = (1 - valence) * (1 - mode)
    minor_idx = RICH_AUDIO_FEATURE_NAMES.index("minor_darkness")
    assert np.isclose(mat[0, minor_idx], 0.8, atol=1e-5)
    assert np.isclose(mat[1, minor_idx], 0.0, atol=1e-5)


def test_evaluate_crossmodal_retrieval_perfect_vs_noisy():
    rng = np.random.default_rng(42)
    n = 40
    # Two clear emotional clusters: dark (0..19) and bright (20..39)
    base_dark = np.zeros(16, dtype=np.float32)
    base_dark[0] = 1.0
    base_bright = np.zeros(16, dtype=np.float32)
    base_bright[1] = 1.0

    q = np.vstack(
        [
            base_dark + 0.05 * rng.standard_normal((n // 2, 16)),
            base_bright + 0.05 * rng.standard_normal((n // 2, 16)),
        ]
    ).astype(np.float32)
    c = q + 0.01 * rng.standard_normal((n, 16)).astype(np.float32)

    seeds = [["dark", "eerie"] for _ in range(n // 2)] + [["happy", "bright"] for _ in range(n // 2)]
    vad = np.vstack([np.full((n // 2, 3), 2.0), np.full((n // 2, 3), 7.0)]).astype(np.float32)

    perfect = evaluate_crossmodal_retrieval(q, c, seeds, vad, k_values=(1, 10))
    assert perfect["mood_precision@10"] == 1.0
    assert perfect["mood_ndcg@10"] == 1.0
    assert perfect["exact_recall@1"] >= 0.95
    assert perfect["cosine_lift"] > 0.3
    assert perfect["vad_retrieval_mae@10"] == 0.0


def test_pytorch_dual_encoder_forward_and_backward():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    model = create_dual_encoder_module(
        mood_input_dim=35,
        audio_genre_dim=25,
        song_text_dim=32,
        joint_dim=16,
        n_audio_targets=6,
    )
    bsz = 12
    mood_x = torch.randn(bsz, 35)
    raw_mood = torch.randn(bsz, 32)
    ag_x = torch.randn(bsz, 25)
    st_x = torch.randn(bsz, 32)
    y_audio = torch.randn(bsz, 6)
    y_mode = torch.randint(0, 2, (bsz,)).float()

    out = model(mood_x, ag_x, st_x)
    assert out["z_mood"].shape == (bsz, 16)
    assert out["z_music"].shape == (bsz, 16)
    assert out["logits"].shape == (bsz, bsz)
    assert out["pred_audio"].shape == (bsz, 6)
    assert out["pred_mode_logit"].shape == (bsz,)
    # Check unit L2 normalization
    assert torch.allclose(out["z_mood"].norm(dim=-1), torch.ones(bsz), atol=1e-4)
    assert torch.allclose(out["z_music"].norm(dim=-1), torch.ones(bsz), atol=1e-4)

    loss, parts = compute_multipositive_clip_loss(
        logits=out["logits"],
        raw_mood_emb=raw_mood,
        pred_audio=out["pred_audio"],
        target_audio=y_audio,
        pred_mode_logit=out["pred_mode_logit"],
        target_mode=y_mode,
    )
    assert np.isfinite(parts["total_loss"])
    loss.backward()
    assert model.logit_scale.grad is not None
