#  ⚖️ Intelligent Legal Case Similarity & Explainable Retrieval System



---

## Overview

An AI-powered tool that retrieves the **Top 5 most similar legal cases** for any given legal case text using a **Hybrid NLP approach** (TF-IDF + Sentence Transformers + Cross-Encoder Re-Ranking) with full **explainability** and **confidence scoring**.

---

## Features

| Feature | Details |
|---------|---------|
| Semantic Search | `all-mpnet-base-v2` SBERT embeddings via FAISS |
| Keyword Matching | TF-IDF vectorization (scikit-learn) |
| Entity Matching | spaCy NER — laws, courts, persons |
| Re-Ranking | Cross-Encoder `ms-marco-MiniLM-L-6-v2` |
| Explainability | Common terms, matching entities, similar sentences |
| Confidence Filter | HIGH / MEDIUM / LOW badges with warnings |
| Analytics | Year chart, word cloud, term frequency, method comparison |

---

## Project Structure

```
NLP_Project/
├── app.py                   # Streamlit web app (main entry point)
├── requirements.txt
├── README.md
│
├── config/
│   ├── settings.py          # All constants, paths, thresholds
│   └── legal_stopwords.py   # Domain-specific stopwords
│
├── data/
│   ├── raw/                 # Place your dataset CSV here
│   ├── processed/           # Auto-generated cleaned CSV
│   └── embeddings/          # Auto-generated FAISS index & caches
│
├── modules/
│   ├── preprocessor.py      # Text cleaning & normalization
│   ├── feature_extractor.py # TF-IDF + SBERT + NER
│   ├── similarity_engine.py # FAISS + Cross-Encoder + Hybrid scoring
│   ├── explainability.py    # Why-is-this-similar generator
│   ├── analytics.py         # Charts & visualizations
│   └── evaluator.py         # Precision@K, Recall@K, MRR
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_comparison.ipynb
│   └── 04_evaluation.ipynb
│
└── tests/
    ├── test_preprocessor.py
    ├── test_similarity.py
    └── test_edge_cases.py
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Add Your Dataset

Place your dataset CSV in `data/raw/`. The CSV must have these columns:

| Column | Type | Description |
|--------|------|-------------|
| `case_id` | str/int | Unique identifier |
| `case_title` | str | Case name |
| `judgment_text` | str | Full case text |
| `year` | int | Year of judgment |
| `court_name` | str | Court name |
| `case_type` | str | Criminal / Civil / Constitutional |
| `laws_cited` | str | Comma-separated laws |
| `judgment_result` | str | Convicted / Acquitted / etc. |

### 3. Index the Dataset (First Time Only)

```bash
python -c "from modules.feature_extractor import build_index; build_index()"
```

This will preprocess the data and build the FAISS index (~2–5 minutes depending on dataset size).

### 4. Run the App

```bash
streamlit run app.py
```

---

## Hybrid Scoring Formula

```
Final Score = 0.70 × Semantic (SBERT + Cross-Encoder)
            + 0.20 × Keyword (TF-IDF cosine)
            + 0.10 × Entity Match (NER Jaccard)
```

## Confidence Levels

| Badge | Threshold | Meaning |
|-------|-----------|---------|
| ✅ HIGH | ≥ 0.85 | Strong match — rely on result |
| 🟡 MEDIUM | 0.75–0.84 | Good match — use with care |
| ⚠️ LOW | 0.60–0.74 | Weak match — verify manually |
| ❌ REJECTED | < 0.60 | Not shown to user |

---

## Evaluation Targets

| Metric | Target |
|--------|--------|
| Precision@5 | ≥ 0.80 |
| Recall@5 | ≥ 0.60 |
| MRR | ≥ 0.70 |

---

## Tech Stack

- **Python 3.10+**
- **Streamlit** — Web interface
- **sentence-transformers** — SBERT embeddings & Cross-Encoder
- **FAISS** — Vector similarity search
- **spaCy** — NLP pipeline & NER
- **scikit-learn** — TF-IDF
- **Plotly / Matplotlib / WordCloud** — Visualization



## NOTE: Not uploaded dataset as it is very large and crosses the GITHUB's limit....SORRYYYYY :(
## LINK DATASET: https://www.kaggle.com/datasets/adarshsingh0903/legal-dataset-sc-judgments-india-19502024

