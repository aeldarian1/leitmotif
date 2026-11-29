# Leitmotif — Cross-Modal Literary Soundtrack Recommender

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-1ed760?style=flat&logo=github)](https://aeldarian1.github.io/leitmotif/)
[![CI](https://github.com/aeldarian1/leitmotif/actions/workflows/ci.yml/badge.svg)](https://github.com/aeldarian1/leitmotif/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

> **[Try the Live Interactive Demo → https://aeldarian1.github.io/leitmotif/](https://aeldarian1.github.io/leitmotif/)**  
> Explore 100 iconic books & 3 custom-text scenarios from our **268,954-track v2 engine** with live Instrumental/Vocal switching, SVG audio-profile radar charts, inline Spotify track previews, and full evaluation analytics — zero installation required.

**Leitmotif** is an end-to-end cross-modal machine learning recommendation system that maps the semantic content, genre profile, and emotional atmosphere of a book (from a 39.4k Goodreads catalog or arbitrary user text) to a ranked, diverse Spotify soundtrack across **268,954 curated tracks** with instrumental/vocal filtering and transparent match explanations.

---

## System Architecture (v2)

```mermaid
flowchart LR
    A["Book Input<br/>(Goodreads Catalog or Custom Text)"] --> B["BGE-base-en-v1.5<br/>Semantic Encoder (768D)"]
    B --> C["Mean-Centered Projection<br/>onto 247 Clean MuSe Mood Anchors"]
    C --> D["Predicted VAD + Mood Vector"]
    D --> E["Forward Cross-Modal Ensemble<br/>0.5 RidgeCV + 0.2 MLP + 0.3 Cosine k-NN"]
    E --> F["Target Spotify Audio Profile<br/>(Valence, Energy, Acousticness, ...)"]
    H["Spotify Catalog (268,954 Tracks)<br/>Instrumental / Vocal / Contextual Hygiene Filter"] --> R["Reverse Mapper (Audio+Genre → Mood)<br/>Trained on 17,748 Bridged Tracks"]
    B --> G["Hybrid Z-Score Scorer<br/>CV-Weighted Audio RBF + Bidirectional Mood + Text"]
    F --> G
    R --> G
    G --> I["MMR Diversification & Artist Cap"]
    I --> J["Ranked Soundtrack + Explanations<br/>(FastAPI Web Studio, CLI & Live Demo)"]
```

### Why MuSe Instead of Song Lyrics?
Reading soundtracks are frequently **instrumental** (classical, ambient, piano, film scores), which have **no lyrics**. Using **MuSe**'s emotional mood seeds (*eerie*, *apocalyptic*, *romantic*, *nostalgic*...) and continuous *Valence–Arousal–Dominance* (VAD) scores bridged directly to **17,748 Spotify tracks** enables a bidirectional text ↔ audio emotional space that works seamlessly for both vocal and instrumental music.

---

## Key Results (v2)

### 1. Cross-Modal Text + VAD → Spotify Audio Mapping (5-Fold CV, $n = 17{,}748$)
A 3-model ensemble (`0.50 × RidgeCV + 0.20 × MLP (256-64) + 0.30 × cosine k-NN`) trained on the expanded Spotify–MuSe bridge outperforms every individual model across targets (**macro Pearson $r = 0.4199$**, **macro $R^2 = 0.1947$**):

| Audio Feature | Pearson $r$ ↑ | $R^2$ ↑ | Raw MAE ↓ |
|---|---:|---:|---:|
| `energy` | **0.5519** | 0.3038 | 0.182 |
| `acousticness` | **0.4858** | 0.2353 | 0.256 |
| `valence` | **0.4804** | 0.2303 | 0.186 |
| `loudness` | **0.4778** | 0.2269 | 3.43 dB |
| `danceability` | **0.4021** | 0.1611 | 0.130 |
| `tempo` | 0.1216 | 0.0110 | 23.97 BPM |

*Design takeaway:* Ranking weights each audio feature proportionally to its 5-fold CV Pearson $r$, automatically prioritizing high-signal affective axes (`energy`, `acousticness`, `valence`, `loudness`) over weakly predictable `tempo`.

![Cross-Modal CV Validation](reports/figures/05_step3_crossmodal_validation.png)

### 2. Ablation Benchmark (100 Stratified Books Across 10 Genres, Top-10)

| Strategy | Audio Cosine ↑ | Semantic Sim ↑ | Valence MAE ↓ | Energy MAE ↓ | Unique Genres ↑ | Unique Artists ↑ | Personalization ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Random (baseline)` | -0.083 | 0.778 | 0.234 | 0.227 | 7.78 | 10.00 | 1.000 |
| `Popularity (baseline)` | -0.327 | 0.769 | 0.184 | 0.181 | 6.00 | 7.00 | 0.000 |
| `Audio-only` | 0.927 | 0.781 | 0.028 | 0.027 | 7.54 | 9.98 | 0.918 |
| `Semantic-only` | 0.275 | 0.840 | 0.188 | 0.251 | 5.62 | 9.15 | 0.997 |
| `Hybrid (no MMR)` | 0.687 | 0.824 | 0.072 | 0.065 | 6.23 | 9.69 | 0.987 |
| **`Hybrid + MMR (Leitmotif)`** | **0.651** | **0.824** | **0.073** | **0.065** | **6.38** | **10.00** | **0.986** |

- **100.0% filter compliance** across `all`, `instrumental` (47,779 tracks), and `vocal` (221,175 tracks) modes.
- **v1 → v2 empirical gains:** expanding the catalog from 78.2k → **269.0k tracks** and bridge from 1.9k → **17.7k tracks**, upgrading to `BAAI/bge-base-en-v1.5` (768D) + curated mood anchors + bidirectional track mood mapping boosted **audio cosine alignment from `0.558 → 0.651` (`+0.093`)**, instrumental alignment from **`0.526 → 0.643` (`+0.117`)**, CV macro $r$ from **`0.402 → 0.420`**, and cross-book personalization from **`0.975 → 0.986`**.
- Detailed Top-5 instrumental & vocal case studies for 8 iconic titles are available in [reports/step5_qualitative_cases.md](reports/step5_qualitative_cases.md).

![Pareto Trade-off and Iconic Book Profiles](reports/figures/07_step5_pareto_and_cases.png)

---

## Datasets

| Dataset | Open Source | Raw Rows | Cleaned Rows | Role |
|---|---|---:|---:|---|
| **Goodreads Best Books Ever** | [Zenodo 4265096](https://doi.org/10.5281/zenodo.4265096) | 52,478 | **39,371** | Book titles, authors, synopses, genres, ratings, covers |
| **Spotify Tracks (Base + Extended)** | [114k HF](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) + [2.17M HF](https://huggingface.co/datasets/ConquestAce/spotify-songs) | 378,953 selected | **268,954** | 114 genres, full audio features (47,779 instrumental / 221,175 vocal) |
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
│   └── embeddings/                 # Cached BGE-base matrices & trained mappers (gitignored)
├── docs/                           # Static GitHub Pages live demo (100 iconic books + analytics)
├── notebooks/
│   └── 01_eda_and_cleaning.ipynb   # Interactive EDA notebook
├── reports/
│   ├── figures/                    # 7 EDA, CV, and evaluation charts (PNG)
│   ├── step2_eda_summary.json
│   ├── step3_crossmodal_metrics.json
│   ├── step5_evaluation_metrics.json
│   └── step5_qualitative_cases.md
├── src/
│   ├── config.py                   # Paths, schemas, mood-anchor curation, hyperparameters
│   ├── data/                       # Download, loading, cleaning, bridge building, EDA, demo export
│   ├── features/                   # Text formatting, BGE-base encoding, forward & reverse mappers
│   ├── models/                     # Contextual filtering, zero-copy hybrid MMR ranking, explainer
│   └── evaluation/                 # Metrics, 100-book ablation benchmark, plots
├── tests/                          # Unit tests (pytest) covering data, ranking, metrics, projection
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

# 3. Run the ML pipeline (cleaning, BGE-base embeddings + 5-fold CV mappers, 100-book evaluation)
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
- **Offline proxy evaluation:** Current metrics measure audio alignment, semantic similarity, diversity, and filter compliance; collecting human listening ratings (online A/B testing) is the natural next step.

## License

MIT — see [LICENSE](LICENSE).
