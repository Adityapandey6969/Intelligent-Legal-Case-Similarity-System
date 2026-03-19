# ─────────────────────────────────────────────────────────────
# config/settings.py  –  Global configuration for the system
# ─────────────────────────────────────────────────────────────

import os

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(BASE_DIR, "data")
RAW_DIR         = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR   = os.path.join(DATA_DIR, "processed")
EMBEDDINGS_DIR  = os.path.join(DATA_DIR, "embeddings")

PROCESSED_CSV   = os.path.join(PROCESSED_DIR, "cases_processed.csv")
FAISS_INDEX     = os.path.join(EMBEDDINGS_DIR, "faiss_index.bin")
SBERT_CACHE     = os.path.join(EMBEDDINGS_DIR, "embeddings.npy")
TFIDF_CACHE     = os.path.join(EMBEDDINGS_DIR, "tfidf_vectorizer.pkl")
TFIDF_MAT_CACHE = os.path.join(EMBEDDINGS_DIR, "tfidf_matrix.pkl")

# ── Models ─────────────────────────────────────────────────────
SBERT_MODEL        = "all-mpnet-base-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SPACY_MODEL        = "en_core_web_sm"

# ── Retrieval Settings ─────────────────────────────────────────
FAISS_TOP_K     = 20      # Candidates from FAISS before re-ranking
FINAL_TOP_K     = 5       # Results shown to user
SBERT_DIM       = 768

# ── Hybrid Score Weights ───────────────────────────────────────
W_SEMANTIC  = 0.70
W_TFIDF     = 0.20
W_ENTITY    = 0.10

# ── Confidence Thresholds ──────────────────────────────────────
CONF_HIGH   = 0.85
CONF_MEDIUM = 0.75
CONF_LOW    = 0.60   # Below this → reject entirely

# ── TF-IDF Vectorizer Params ───────────────────────────────────
TFIDF_MAX_FEATURES = 10_000
TFIDF_NGRAM_RANGE  = (1, 2)
TFIDF_MIN_DF       = 2
TFIDF_MAX_DF       = 0.95

# ── Input Validation ───────────────────────────────────────────
MIN_QUERY_CHARS  = 50
MAX_INPUT_WORDS  = 5_000   # Truncate at this many words

# ── Dataset Column Names (matches the CSV you will provide) ────
COL_CASE_ID   = "case_id"
COL_TITLE     = "case_title"
COL_TEXT      = "judgment_text"
COL_YEAR      = "year"
COL_COURT     = "court_name"
COL_TYPE      = "case_type"
COL_LAWS      = "laws_cited"
COL_RESULT    = "judgment_result"
