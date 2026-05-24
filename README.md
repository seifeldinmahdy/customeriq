# CustomerIQ

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> CustomerIQ is an end-to-end customer intelligence platform built on 100K+ real e-commerce transactions. It combines SQL analytics in DuckDB, RFM-based customer profiling, K-Means segmentation, LightGBM churn prediction, and LLM-generated business narratives into a single interactive Plotly Dash dashboard. Built to demonstrate the full data analyst and data scientist workflow on a single real-world dataset.

## Features

| Capability | Description |
|------------|-------------|
| **SQL analytics** | Revenue, categories, geography, sellers, delivery, payments, reviews — all via DuckDB |
| **RFM profiling** | Quintile-scored segments from Champions to Lost |
| **Cohort retention** | Monthly cohort matrix with M1 / M3 / M6 metrics |
| **K-Means segmentation** | Automatic optimal *k* (silhouette score) on RFM features |
| **Churn prediction** | LightGBM classifier with ROC, PR, and feature importance |
| **LLM narratives** | Segment descriptions and recommendations via **Ollama Cloud** (`gpt-oss:120b`) |
| **Dash dashboard** | Four interactive tabs at `http://localhost:8050` |

## Architecture

```
┌─────────────┐     ┌──────────────────────────────────────────┐
│ 9 CSV files │────▶│ DuckDB (in-memory → customeriq.duckdb)   │
└─────────────┘     └──────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
 ┌─────────────┐      ┌─────────────┐      ┌─────────────┐
 │ SQL         │      │ RFM +       │      │ LightGBM    │
 │ Analytics   │      │ K-Means     │      │ Churn Model │
 └─────────────┘      └─────────────┘      └─────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              ▼
                    ┌─────────────────┐
                    │ outputs/        │
                    │ plots, models,  │
                    │ segments.json   │
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ Plotly Dash     │
                    │ Dashboard :8050 │
                    └─────────────────┘
```

## Tech stack

- **Python 3.11+** · **DuckDB** · **pandas** · **NumPy**
- **scikit-learn** (K-Means) · **LightGBM** (churn)
- **Plotly Dash** · **Matplotlib** / **Seaborn**
- **OpenAI SDK** → [Ollama Cloud](https://ollama.com) (`gpt-oss:120b`)
- **uv** or **pip** for dependencies

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/seifeldinmahdy/customeriq.git
cd customeriq

# Option A — uv (recommended)
uv sync

# Option B — pip
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**macOS:** LightGBM may require OpenMP: `brew install libomp`

### 2. Dataset

**Automatic (Kaggle API):**

```bash
# Place credentials at ~/.kaggle/kaggle.json
python -m data.download
```

**Manual:** Download the [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) dataset and place all 9 CSV files in `data/raw/`.

### 3. Environment (optional — LLM narratives)

```bash
cp .env.example .env
```

| Variable | Description |
|----------|-------------|
| `OLLAMA_API_KEY` | API key from [Ollama Cloud](https://ollama.com) |
| `OLLAMA_BASE_URL` | `https://ollama.com/v1` (default) |
| `OLLAMA_MODEL` | `gpt-oss:120b` (default) |

Narratives use **Ollama Cloud only** — not a local Ollama daemon. If no API key is set, placeholder text is used.

### 4. Run

```bash
# Full pipeline + launch dashboard
python main.py

# Pipeline only (no dashboard)
python main.py --pipeline-only
```

Open **http://localhost:8050** after the pipeline completes (~1–5 minutes on a laptop).

## Project structure

```
customeriq/
├── main.py                    # Entrypoint
├── data/
│   └── download.py            # Kaggle / local dataset setup
├── pipeline/
│   ├── loader.py              # DuckDB load + master_orders view
│   ├── sql_analytics.py       # DuckDB SQL queries
│   ├── rfm.py                 # RFM analysis
│   ├── cohort.py              # Cohort retention
│   ├── segmentation.py        # K-Means clustering
│   ├── churn.py               # LightGBM churn model
│   └── narratives.py          # Ollama Cloud LLM narratives
├── dashboard/
│   ├── app.py                 # Dash application
│   └── layouts/               # Overview, Segments, Churn, Cohorts
├── outputs/                   # Generated at runtime (gitignored)
├── .env.example
├── pyproject.toml
└── README.md
```

## Dashboard tabs

| Tab | What you see |
|-----|----------------|
| **Business Overview** | KPIs, monthly revenue, top categories, revenue by state, payment mix |
| **Customer Segments** | Segment sizes, RFM radar, recency vs monetary scatter, LLM profile card |
| **Churn Intelligence** | Churn rate, revenue at risk, feature importance, top 100 at-risk customers |
| **Retention Cohorts** | Interactive retention heatmap and average retention curve |

## Pipeline stages

1. Download / verify data  
2. Load 9 CSVs into DuckDB + data quality report  
3. SQL analytics  
4. RFM scoring and plots  
5. Cohort retention heatmap  
6. K-Means segmentation (k = 2–8, best silhouette)  
7. LightGBM churn model + evaluation plots  
8. LLM segment narratives → `outputs/segments.json`  
9. Persist `outputs/customeriq.duckdb` and launch Dash  

## Key findings (Olist dataset)

- **GMV concentration:** São Paulo, Rio, and Minas Gerais account for the bulk of revenue; health/beauty and home categories lead product mix.
- **RFM split:** Many one-time buyers vs a smaller high-frequency Champions cohort.
- **Cohort decay:** Sharp drop after month 0; month-1 retention ~5% reflects mostly one-time purchasers in this marketplace.
- **Churn:** ~87% inactive (>90 days before snapshot); frequency and monetary value are the strongest predictors (recency used for labeling only).
- **Action:** High-value **At Risk** clusters are the main win-back opportunity.

## Sample output

After running the pipeline:

- `outputs/plots/` — RFM heatmaps, cohort heatmap, cluster scatter, ROC/PR curves  
- `outputs/models/churn_model.pkl` — trained LightGBM bundle  
- `outputs/segments.json` — cluster profiles + LLM narratives  
- `outputs/customeriq.duckdb` — persisted tables for the dashboard  

## Development

```bash
# Regenerate narratives only
python -c "
import duckdb, json
from pipeline import SEGMENTS_JSON
from pipeline.narratives import run_narratives
with SEGMENTS_JSON.open() as f:
    profiles = json.load(f)
conn = duckdb.connect('outputs/customeriq.duckdb', read_only=True)
run_narratives(conn, profiles)
"
```

## License

MIT — see [LICENSE](LICENSE). The Olist dataset is subject to [Kaggle terms](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
