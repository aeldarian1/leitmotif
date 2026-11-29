# PageTone — Cross-Modal Literary Soundtrack Recommender

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-1ed760?style=flat&logo=github)](https://aeldarian1.github.io/pagetone/)
[![CI](https://github.com/aeldarian1/pagetone/actions/workflows/ci.yml/badge.svg)](https://github.com/aeldarian1/pagetone/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

> **[Try the Live Interactive Demo → https://aeldarian1.github.io/pagetone/](https://aeldarian1.github.io/pagetone/)**  
> Explore 100 iconic books & 3 custom-text scenarios with live Instrumental/Vocal switching, SVG audio-profile radar charts, inline Spotify track previews, and full evaluation analytics — zero installation required.

**PageTone** is an end-to-end cross-modal machine learning recommendation system that maps the semantic content, genre profile, and emotional atmosphere of a book (from a 39k Goodreads catalog or arbitrary user text) to a ranked, diverse Spotify soundtrack with instrumental/vocal filtering and transparent match explanations.

---

## System Architecture

```mermaid
flowchart LR
    A["Book Input<br/>(Goodreads Catalog or Custom Text)"] --> B["Sentence-BERT<br/>all-MiniLM-L6-v2 (384D)"]
    B --> C["Mean-Centered Projection<br/>onto 276 MuSe Mood Seeds"]
    C --> D["Predicted VAD + Mood Vector"]
    D --> E["Cross-Modal Audio Mapper<br/>0.85 RidgeCV + 0.15 Cosine k-NN"]
    E --> F["Target Spotify Audio Profile<br/>(Valence, Energy, Acousticness, ...)"]
    B --> G["Hybrid Scorer (Z-Score Fusion)<br/>CV-Weighted Audio RBF + Semantic Sim"]
    F --> G
    H["Spotify Catalog (78,162 Tracks)<br/>Instrumental / Vocal / Speechiness Filter"] --> G
    G --> I["MMR Diversification & Artist Cap"]
    I --> J["Ranked Soundtrack + Explanations<br/>(FastAPI Web UI & CLI)"]
```

### Why MuSe Instead of Song Lyrics?
Reading soundtracks are frequently **instrumental** (classical, ambient, piano, film scores), which have **no lyrics**. Using **MuSe**'s 276 human-annotated emotional mood seeds (*eerie*, *apocalyptic*, *ethereal*, *nostalgic*...) and continuous *Valence–Arousal–Dominance* (VAD) scores bridged directly to Spotify audio features enables an empirical text-to-audio mapping that works seamlessly for both vocal and instrumental tracks.

---

## Key Results

### 1. Cross-Modal Text + VAD → Spotify Audio Mapping (5-Fold CV, $n = 1{,}947$)
A hybrid model (`0.85 × RidgeCV + 0.15 × cosine k-NN`) trained on the Spotify–MuSe bridge outperforms either model alone across all 6 audio targets (macro Pearson $r = 0.4024$, $R^2 = 0.1862$):

| Audio Feature | Pearson $r$ ↑ | $R^2$ ↑ | Raw MAE ↓ |
|---|---:|---:|---:|
| `energy` | **0.5625** | 0.3158 | 0.171 |
| `valence` | **0.4935** | 0.2426 | 0.179 |
| `acousticness` | **0.4854** | 0.2350 | 0.239 |
| `loudness` | **0.4451** | 0.1980 | 3.10 dB |
| `danceability` | **0.3638** | 0.1323 | 0.121 |
| `tempo` | 0.0644 | -0.0068 | 23.94 BPM |

*Design takeaway:* Because `tempo` is weakly predictable from mood text alone ($r = 0.06$), ranking weights audio features proportionally to their 5-fold CV reliability.

![Cross-Modal CV Validation](reports/figures/05_step3_crossmodal_validation.png)

### 2. Ablation Benchmark (100 Stratified Books Across 10 Genres, Top-10)

| Strategy | Audio Cosine ↑ | Semantic Sim ↑ | Valence MAE ↓ | Energy MAE ↓ | Unique Genres ↑ | Unique Artists ↑ | Personalization ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Random (baseline)` | -0.022 | 0.184 | 0.231 | 0.230 | 9.56 | 9.99 | 1.000 |
| `Popularity (baseline)` | -0.053 | 0.161 | 0.192 | 0.134 | 5.00 | 7.00 | 0.000 |
| `Audio-only` | 0.862 | 0.188 | 0.031 | 0.029 | 9.37 | 9.93 | 0.941 |
| `Semantic-only` | 0.142 | 0.381 | 0.217 | 0.249 | 6.17 | 9.01 | 0.997 |
| `Hybrid (no MMR)` | 0.610 | 0.335 | 0.072 | 0.063 | 7.03 | 9.49 | 0.979 |
| **`Hybrid + MMR (PageTone)`** | **0.558** | **0.334** | **0.073** | **0.065** | **7.67** | **10.00** | **0.975** |

- **100.0% filter compliance** across `all`, `instrumental`, and `vocal` modes.
- **~26 ms median recommendation latency** per book query.
- Detailed Top-5 instrumental & vocal case studies for 8 iconic titles are available in [reports/step5_qualitative_cases.md](reports/step5_qualitative_cases.md).

![Pareto Trade-off and Iconic Book Profiles](reports/figures/07_step5_pareto_and_cases.png)

---

## Datasets

| Dataset | Open Source | Raw Rows | Cleaned Rows | Role |
|---|---|---:|---:|---|
| **Goodreads Best Books Ever** | [Zenodo 4265096](https://doi.org/10.5281/zenodo.4265096) | 52,478 | **39,371** | Book titles, authors, synopses, genres, ratings, covers |
| **Spotify Tracks Dataset** | [Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) | 114,000 | **78,162** | 114 genres, full audio features (15,858 instrumental / 62,304 vocal) |
| **MuSe: Musical Sentiment** | [Zenodo 8104629](https://zenodo.org/records/8104629) | 90,001 | **88,562** | 276 mood seeds + VAD scores; **1,947** tracks bridged to Spotify |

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
│   └── embeddings/                 # Cached Sentence-BERT matrices & trained mapper (gitignored)
├── notebooks/
│   └── 01_eda_and_cleaning.ipynb   # Interactive EDA notebook
├── reports/
│   ├── figures/                    # 7 EDA, CV, and evaluation charts (PNG)
│   ├── step2_eda_summary.json
│   ├── step3_crossmodal_metrics.json
│   ├── step5_evaluation_metrics.json
│   └── step5_qualitative_cases.md
├── src/
│   ├── config.py                   # Paths, schemas, and hyperparameters
│   ├── data/                       # Download, loading, cleaning, bridge building, EDA
│   ├── features/                   # Text formatting, Sentence-BERT encoding, audio mapper
│   ├── models/                     # Filtering, hybrid MMR ranking, explainer, recommender facade
│   └── evaluation/                 # Metrics, 100-book ablation benchmark, plots
├── tests/                          # Unit tests (pytest) covering data, ranking, metrics, projection
├── .github/workflows/ci.yml        # GitHub Actions CI workflow
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Quickstart

### Fastest Local Run (Skip Training via Precomputed HF Artifacts)

Precomputed cleaned tables, embeddings, and trained mapper (~221 MB) are publicly hosted at [`Damjanus/pagetone-artifacts`](https://huggingface.co/datasets/Damjanus/pagetone-artifacts):

```bash
git clone https://github.com/aeldarian1/pagetone.git
cd pagetone
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

# Auto-download precomputed artifacts & launch full 39k-book / custom-text server
# PowerShell: $env:HF_ARTIFACTS_REPO="Damjanus/pagetone-artifacts"; uvicorn app.api:app --port 8000
HF_ARTIFACTS_REPO=Damjanus/pagetone-artifacts uvicorn app.api:app --host 127.0.0.1 --port 8000
```

### Full End-to-End Pipeline from Scratch

```bash
# 1. Download raw public datasets into data/raw/
python -m src.data.download_data

# 2. Run the full ML pipeline (cleaning, embeddings + 5-fold CV mapper, 100-book evaluation)
python -m src.data.run_step2
python -m src.features.run_step3
python -m src.evaluation.run_step5

# 3. Launch the PageTone web application -> http://127.0.0.1:8000
uvicorn app.api:app --host 127.0.0.1 --port 8000

# 4. Or query directly from the CLI
python -m app.cli --title "Dracula" --mode instrumental --top-k 5
```

---

## Deploy Live Demo (Hugging Face Spaces — Free Tier)

PageTone ships with a production `Dockerfile` (CPU-only PyTorch, pre-cached Sentence-BERT, port `7860`) and a one-command deployment script that uploads the compact precomputed runtime artifacts (~225 MB) to a Hugging Face Dataset and launches a public Docker Space:

```bash
# 1. Authenticate with Hugging Face (create a Write token at https://huggingface.co/settings/tokens)
hf auth login

# 2. Upload precomputed artifacts & deploy public Docker Space
python -m src.data.sync_artifacts --deploy --hf-user <YOUR_HF_USERNAME>
```

---

## Limitations & Future Work

- **Bi-encoder lexical overlap:** Pretrained dense encoders occasionally latch onto literal keywords (e.g., *spicy* for *Dune* due to *spice*), which could be mitigated with an emotion-focused classifier or cross-encoder reranker.
- **Bridge size:** The exact Spotify–MuSe overlap covers 1,947 tracks; expanding this bridge with additional public audio-tag corpora would strengthen regression accuracy further.
- **Offline proxy evaluation:** Metrics measure audio alignment, semantic similarity, diversity, and filter compliance; collecting human listening ratings (online A/B testing) is the natural next step.

## License

MIT — see [LICENSE](LICENSE).
