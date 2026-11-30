# Leitmotif — Cross-Modal Literary Soundtrack Recommender

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-1ed760?style=flat&logo=github)](https://aeldarian1.github.io/leitmotif/)
[![CI](https://github.com/aeldarian1/leitmotif/actions/workflows/ci.yml/badge.svg)](https://github.com/aeldarian1/leitmotif/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Contrastive%20Dual--Encoder-ee4c2c.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

> **[Try the Live Interactive Demo → https://aeldarian1.github.io/leitmotif/](https://aeldarian1.github.io/leitmotif/)**  
> Explore 100 iconic books & 3 custom-text scenarios from our **268,954-track v3 PyTorch Dual-Encoder engine** with live Instrumental/Vocal switching, SVG audio-profile radar charts, inline Spotify track previews, and full zero-leakage evaluation analytics — zero installation required.

[![Leitmotif Web Studio Preview](reports/figures/00_leitmotif_studio_preview.png)](https://aeldarian1.github.io/leitmotif/)

**Leitmotif** is an end-to-end cross-modal machine learning recommendation system that maps the semantic content, literary setting, genre profile, and emotional atmosphere of a book (from a 39.4k Goodreads catalog or arbitrary user text) to a ranked, diverse Spotify soundtrack across **268,954 curated tracks** with instrumental/vocal filtering and transparent match explanations.

---

## System Architecture (v3)

```mermaid
flowchart LR
    A["Book Input<br/>(Cleaned Blurb + Genres + Setting)"] --> B["BGE-base-en-v1.5<br/>Semantic Encoder (768D)"]
    B --> C["Mean-Centered Projection<br/>onto 247 Clean MuSe Mood Anchors"]
    C --> D["Predicted VAD + Mood Vector"]
    D --> E["Forward Audio Ensemble<br/>0.5 RidgeCV + 0.2 MLP + 0.3 Cosine k-NN"]
    D --> P1["PyTorch Mood Tower<br/>Residual MLP → 256D Joint Space"]
    H["Spotify Catalog (268,954 Tracks)<br/>17D Acoustics (incl. Major/Minor Mode & Key) + 115D Genre + Metadata"] --> P2["PyTorch Music Tower<br/>Modality-Dropout Fusion → 256D Joint Space"]
    P1 --> G["Hybrid Z-Score Scorer<br/>Audio RBF + 256D Dual-Encoder Joint Sim + BGE Text"]
    P2 --> G
    E --> G
    B --> G
    G --> I["MMR Diversification & Artist Cap"]
    I --> J["Ranked Soundtrack + Explanations<br/>(FastAPI Web Studio, CLI & Live Demo)"]
```

### Key Modeling Innovations in v3
- **Custom PyTorch Cross-Modal Contrastive Dual-Encoder** ([src/features/dual_encoder.py](src/features/dual_encoder.py)): Two residual MLP towers trained on GPU with **symmetric soft multi-positive InfoNCE (CLIP-style) loss** + auxiliary audio regression & major/minor `mode` classification across **17,748 Spotify–MuSe bridged tracks**, projecting literary mood and 17D musical acoustics (`mode`, cyclical `key`, `valence × energy`, minor-key darkness, `acousticness × instrumentalness`, genres, and track metadata) into an isotropic **256D L2-normalized joint latent space**.
- **Modality Dropout (`p = 0.25`)**: Forces the Music Tower to learn genuine musical-acoustic alignment rather than over-relying on track/album titles.
- **Why MuSe Instead of Song Lyrics?** Reading soundtracks are frequently **instrumental** (classical, ambient, piano, film scores), which have **no lyrics**. Bridging **MuSe** emotional mood seeds + continuous *Valence–Arousal–Dominance* (VAD) scores directly to **17,748 Spotify tracks** enables a shared text ↔ audio space that works uniformly for both vocal and instrumental music.
- **Clean Literary Representation:** Strips Goodreads marketing boilerplate (*"New York Times Bestseller"*, ISBN notices, movie tie-ins) and injects parsed `setting` metadata ahead of the synopsis.

---

## Key Results (v3)

### 1. Zero-Leakage Held-Out Cross-Modal Retrieval (5-Fold OOF, $n = 17{,}748$)
Evaluated strictly on **unseen validation tracks** in each fold (~3,550 unseen candidates per fold), comparing our v3 PyTorch Contrastive Dual-Encoder against v1/v2 baselines:

| Retrieval Model | Mood Precision@10 ↑ | Mood NDCG@10 ↑ | Exact Recall@50 ↑ | Exact Recall@100 ↑ | Median Rank % ↓ | Cosine Lift ↑ | VAD Retrieval MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Random Baseline` | 0.0190 | 0.0104 | 0.0145 | 0.0296 | 50.2% | +0.0006 | 1.415 |
| `v1/v2 BGE Text-Only` | 0.0617 | 0.0425 | 0.0344 | 0.0584 | 42.2% | +0.0073 | 1.362 |
| `v2 Reverse Ridge (Audio+Genre → 768D)` | 0.1121 | 0.0822 | 0.0628 | 0.1068 | 23.3% | +0.0048 | 1.230 |
| **`v3 PyTorch Dual-Encoder (256D InfoNCE)`** | **0.1517** | **0.1097** | **0.1051** | **0.1718** | **16.1%** | **+0.0657** | **1.139** |

- **+35% Mood Precision@10**, **+61% Exact Recall@100**, and **13.7× stronger positive-pair cosine separation** over v2 Reverse Ridge, while predicting major vs. minor musical `mode` at **66.7% OOF accuracy**.
- Forward 5-fold CV ensemble (`0.50 RidgeCV + 0.20 MLP + 0.30 k-NN`): **macro Pearson $r = 0.4199$**, **macro $R^2 = 0.1947$** (`energy r = 0.552`, `acousticness r = 0.486`, `valence r = 0.480`, `loudness r = 0.478`).

![Cross-Modal CV and Zero-Leakage Retrieval](reports/figures/05_step3_crossmodal_validation.png)

### 2. Ablation Benchmark (100 Stratified Books Across 10 Genres, Top-10)

| Strategy | Audio Cosine ↑ | Joint Sim (v3) ↑ | Semantic Sim ↑ | Valence MAE ↓ | Energy MAE ↓ | Unique Genres ↑ | Unique Artists ↑ | Personalization ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Random (baseline)` | -0.087 | 0.294 | 0.780 | 0.234 | 0.228 | 7.78 | 10.00 | 1.000 |
| `Popularity (baseline)` | -0.330 | 0.213 | 0.771 | 0.184 | 0.182 | 6.00 | 7.00 | 0.000 |
| `Audio-only` | 0.931 | 0.331 | 0.784 | 0.027 | 0.027 | 7.59 | 9.98 | 0.915 |
| `Semantic-only` | 0.357 | 0.418 | 0.837 | 0.185 | 0.230 | 5.89 | 9.24 | 0.997 |
| `Hybrid v2 (no Dual-Enc)` | 0.659 | 0.361 | 0.827 | 0.074 | 0.065 | 6.28 | 10.00 | 0.984 |
| `Hybrid (no MMR)` | 0.816 | 0.396 | 0.813 | 0.052 | 0.047 | 6.97 | 9.82 | 0.971 |
| **`Hybrid + MMR (Leitmotif v3)`** | **0.793** | **0.396** | **0.814** | **0.052** | **0.048** | **7.09** | **10.00** | **0.972** |

- **100.0% filter compliance** across `all`, `instrumental` (47,779 tracks; `audio_cosine = 0.731`), and `vocal` (221,175 tracks; `audio_cosine = 0.806`).
- **v1 → v2 → v3 progression:** `audio_cosine` improved **`0.558 → 0.651 → 0.793`**, `MAE Valence` dropped **`0.089 → 0.074 → 0.052`** (-42% error), `MAE Energy` dropped **`0.087 → 0.065 → 0.048`** (-45% error), and Top-10 genre diversity rose **`6.10 → 6.38 → 7.09`** while preserving **10/10 unique artists** and **~65 ms** query latency over 268,954 tracks.
- Detailed Top-5 instrumental & vocal case studies for 8 iconic titles are available in [reports/step5_qualitative_cases.md](reports/step5_qualitative_cases.md).

![Pareto Trade-off and Iconic Book Profiles](reports/figures/07_step5_pareto_and_cases.png)

---

## Datasets

| Dataset | Open Source | Raw Rows | Cleaned Rows | Role |
|---|---|---:|---:|---|
| **Goodreads Best Books Ever** | [Zenodo 4265096](https://doi.org/10.5281/zenodo.4265096) | 52,478 | **39,371** | Book titles, authors, cleaned synopses, genres, settings, covers |
| **Spotify Tracks (Base + Extended)** | [114k HF](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) + [2.17M HF](https://huggingface.co/datasets/ConquestAce/spotify-songs) | 378,953 selected | **268,954** | 115 genres, 17D audio/mode/key features (47,779 instrumental / 221,175 vocal) |
| **MuSe: Musical Sentiment** | [Zenodo 8104629](https://zenodo.org/records/8104629) | 90,001 | **88,562** | 276 mood seeds (247 clean book anchors) + VAD; **17,748** tracks bridged to Spotify |

---

## Project Structure

```text
.
├── app/
│   ├── api.py                      # FastAPI backend (search, recommendations, evaluation API)
│   ├── static/                     # Custom editorial frontend (SVG radar, Spotify Embed player)
│   └── cli.py                      # Lightweight terminal CLI
├── data/
│   ├── raw/                        # Downloaded via `python -m src.data.download_data` (gitignored)
│   ├── processed/                  # Cleaned Parquet tables + Spotify–MuSe bridge (gitignored)
│   └── embeddings/                 # Cached BGE-base, PyTorch Dual-Encoder .pt & 256D vectors (gitignored)
├── docs/                           # Static GitHub Pages live demo (100 iconic books + analytics)
├── notebooks/
│   └── 01_eda_and_cleaning.ipynb   # Interactive EDA notebook
├── reports/
│   ├── figures/                    # 7 EDA, CV, zero-leakage retrieval, and ablation charts (PNG)
│   ├── step2_eda_summary.json
│   ├── step3_crossmodal_metrics.json
│   ├── step5_evaluation_metrics.json
│   └── step5_qualitative_cases.md
├── src/
│   ├── config.py                   # Paths, schemas, mood-anchor curation, hyperparameters
│   ├── data/                       # Download, loading, cleaning, bridge building, EDA, demo export
│   ├── features/                   # Blurb cleaning, BGE-base encoding, PyTorch Dual-Encoder, CV mappers
│   ├── models/                     # Contextual filtering, zero-copy hybrid MMR ranking, explainer
│   └── evaluation/                 # Metrics, 100-book ablation benchmark, plots
├── tests/                          # Unit tests (pytest) covering data, Dual-Encoder, ranking, metrics
├── .github/workflows/ci.yml        # GitHub Actions CI workflow
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Clone and create Python 3.11 virtual environment
git clone https://github.com/aeldarian1/leitmotif.git
cd leitmotif
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

# 2. Download public datasets into data/raw/
python -m src.data.download_data

# 3. Run the ML pipeline (cleaning, BGE-base + PyTorch Dual-Encoder 5-fold CV, 100-book ablation)
python -m src.data.run_step2
python -m src.features.run_step3
python -m src.evaluation.run_step5

# 4. Launch the Leitmotif web application -> http://127.0.0.1:8000
uvicorn app.api:app --host 127.0.0.1 --port 8000

# 5. Or query directly from the CLI
python -m app.cli --title "Dracula" --mode instrumental --top-k 5
```

---

## Limitations & Future Work

- **Genre label noise in public Spotify mirrors:** Large merged Spotify dumps occasionally carry noisy primary genre labels on soundtrack tracks (e.g., film scores tagged under broad pop/rock buckets); enriching tracks with artist-level genre consensus would further sharpen genre display.
- **Online user feedback:** While v3 introduces zero-leakage held-out retrieval metrics (`Mood P@10`, `NDCG@10`, `Exact Recall@100`) alongside the 100-book ablation benchmark, collecting real reader listening preferences (online A/B testing) is the natural next step.

## License

MIT — see [LICENSE](LICENSE).
