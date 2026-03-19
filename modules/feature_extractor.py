# ─────────────────────────────────────────────────────────────
# modules/feature_extractor.py  –  TF-IDF + SBERT + NER + FAISS
# ─────────────────────────────────────────────────────────────

import os
import re
import pickle
import numpy as np
import pandas as pd
import spacy
import faiss

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config.settings import (
    PROCESSED_CSV, FAISS_INDEX, SBERT_CACHE,
    TFIDF_CACHE, TFIDF_MAT_CACHE,
    SBERT_MODEL, SPACY_MODEL, SBERT_DIM,
    TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE,
    TFIDF_MIN_DF, TFIDF_MAX_DF,
    COL_CASE_ID, COL_TITLE, COL_TEXT, COL_YEAR,
    COL_COURT, COL_TYPE, COL_LAWS, COL_RESULT,
    EMBEDDINGS_DIR,
)
from modules.preprocessor import preprocess, preprocess_corpus


# ── Lazy globals (loaded once) ─────────────────────────────────
_sbert_model       = None
_tfidf_vectorizer  = None
_tfidf_matrix      = None
_faiss_index       = None
_corpus_df         = None
_corpus_embeddings = None
_nlp               = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load(SPACY_MODEL)
    return _nlp


def _get_sbert():
    global _sbert_model
    if _sbert_model is None:
        _sbert_model = SentenceTransformer(SBERT_MODEL)
    return _sbert_model


# ═══════════════════════════════════════════════════════════════
# 1. BUILD / LOAD INDEX  (Called once before first use)
# ═══════════════════════════════════════════════════════════════

def build_index(csv_path: str = None) -> None:
    """
    Read the dataset CSV, preprocess texts, compute TF-IDF + SBERT
    embeddings, and save the FAISS index to disk.

    Call this once after placing your dataset in data/raw/.
    """
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

    if csv_path is None:
        # Auto-detect first CSV in data/raw/
        raw_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
        csvs = [f for f in os.listdir(raw_dir) if f.endswith(".csv")]
        if not csvs:
            raise FileNotFoundError(
                "No CSV found in data/raw/. Please place your dataset there first."
            )
        csv_path = os.path.join(raw_dir, csvs[0])

    print(f"[Index] Reading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    required_cols = [COL_CASE_ID, COL_TITLE, COL_TEXT]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Missing required column '{c}' in dataset CSV.")

    # Ensure optional columns exist (fill blanks)
    for col, default in [(COL_YEAR, 0), (COL_COURT, "Unknown"),
                          (COL_TYPE, "Unknown"), (COL_LAWS, ""),
                          (COL_RESULT, "Unknown")]:
        if col not in df.columns:
            df[col] = default

    df = df.dropna(subset=[COL_TEXT]).reset_index(drop=True)
    print(f"[Index] {len(df)} cases loaded.")

    # ── Preprocess ───────────────────────────────────────────
    print("[Index] Preprocessing texts…")
    df["clean_text"] = preprocess_corpus(df[COL_TEXT].tolist())

    df.to_csv(PROCESSED_CSV, index=False)
    print(f"[Index] Processed CSV saved → {PROCESSED_CSV}")

    # ── TF-IDF ───────────────────────────────────────────────
    print("[Index] Building TF-IDF vectors…")
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        sublinear_tf=True,
        analyzer="word",
    )
    tfidf_mat = vectorizer.fit_transform(df["clean_text"])

    with open(TFIDF_CACHE, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(TFIDF_MAT_CACHE, "wb") as f:
        pickle.dump(tfidf_mat, f)
    print("[Index] TF-IDF done.")

    # ── SBERT ────────────────────────────────────────────────
    print("[Index] Encoding with SBERT (this may take a few minutes)…")
    model = _get_sbert()
    embeddings = model.encode(
        df["clean_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    np.save(SBERT_CACHE, embeddings)
    print("[Index] SBERT embeddings saved.")

    # ── FAISS ────────────────────────────────────────────────
    print("[Index] Building FAISS index…")
    embs_f32 = embeddings.astype("float32")
    faiss.normalize_L2(embs_f32)

    index = faiss.IndexFlatIP(SBERT_DIM)
    index.add(embs_f32)
    faiss.write_index(index, FAISS_INDEX)
    print(f"[Index] FAISS index saved → {FAISS_INDEX}")
    print("[Index] ✅ Index build complete!")


def load_index() -> bool:
    """
    Load all pre-built artefacts into memory.
    Returns True if successful, False if index not built yet.
    """
    global _tfidf_vectorizer, _tfidf_matrix, _faiss_index
    global _corpus_df, _corpus_embeddings

    if not all(os.path.exists(p) for p in [PROCESSED_CSV, FAISS_INDEX,
                                            SBERT_CACHE, TFIDF_CACHE, TFIDF_MAT_CACHE]):
        return False

    _corpus_df = pd.read_csv(PROCESSED_CSV)
    _faiss_index = faiss.read_index(FAISS_INDEX)
    _corpus_embeddings = np.load(SBERT_CACHE)

    with open(TFIDF_CACHE, "rb") as f:
        _tfidf_vectorizer = pickle.load(f)
    with open(TFIDF_MAT_CACHE, "rb") as f:
        _tfidf_matrix = pickle.load(f)

    return True


def is_index_ready() -> bool:
    return all(os.path.exists(p) for p in [PROCESSED_CSV, FAISS_INDEX,
                                            SBERT_CACHE, TFIDF_CACHE, TFIDF_MAT_CACHE])


# ═══════════════════════════════════════════════════════════════
# 2. ENCODE QUERY
# ═══════════════════════════════════════════════════════════════

def encode_query_sbert(clean_query: str) -> np.ndarray:
    """Return normalized 768-d SBERT embedding for the query."""
    model = _get_sbert()
    emb = model.encode([clean_query], normalize_embeddings=True, convert_to_numpy=True)
    return emb.astype("float32")


def encode_query_tfidf(clean_query: str):
    """Return sparse TF-IDF vector for the query."""
    return _tfidf_vectorizer.transform([clean_query])


# ═══════════════════════════════════════════════════════════════
# 3. FAISS CANDIDATE SEARCH
# ═══════════════════════════════════════════════════════════════

def faiss_search(query_vec: np.ndarray, top_k: int = 20):
    """
    Search FAISS index.
    Returns (distances, indices) arrays of shape (1, top_k).
    """
    q = query_vec.copy()
    faiss.normalize_L2(q)
    distances, indices = _faiss_index.search(q, top_k)
    return distances, indices


# ═══════════════════════════════════════════════════════════════
# 4. TF-IDF COSINE SIMILARITY (for individual case)
# ═══════════════════════════════════════════════════════════════

def tfidf_similarity(query_tfidf, case_idx: int) -> float:
    """Cosine similarity between query TF-IDF vector and one corpus case."""
    sim = cosine_similarity(query_tfidf, _tfidf_matrix[case_idx])
    return float(sim.flatten()[0])


# ═══════════════════════════════════════════════════════════════
# 5. NAMED ENTITY RECOGNITION
# ═══════════════════════════════════════════════════════════════

def extract_legal_entities(text: str) -> dict:
    """
    Extract named legal entities from raw (not preprocessed) text.

    Returns
    -------
    dict with keys: laws, organizations, dates, persons, locations
    """
    nlp = _get_nlp()
    doc = nlp(text[:100_000])  # cap for speed

    entities = {
        "laws": [],
        "organizations": [],
        "dates": [],
        "persons": [],
        "locations": [],
    }

    for ent in doc.ents:
        label = ent.label_
        val   = ent.text.strip()
        if label == "LAW":
            entities["laws"].append(val)
        elif label == "ORG":
            entities["organizations"].append(val)
        elif label == "DATE":
            entities["dates"].append(val)
        elif label == "PERSON":
            entities["persons"].append(val)
        elif label in ("GPE", "LOC"):
            entities["locations"].append(val)

    # Custom regex for Indian legal sections
    ipc_matches = re.findall(
        r"(?:section|sec\.?)\s*\d+\s*[A-Za-z]?\s*(?:of\s*)?(?:IPC|CrPC|CPC|IT\s*Act|Hindu\s*Marriage\s*Act|Contract\s*Act)",
        text, re.IGNORECASE,
    )
    entities["laws"].extend(ipc_matches)

    return entities


def entity_match_score(e_query: dict, e_case: dict) -> float:
    """Jaccard similarity between query and case entity sets."""
    q_set = set()
    c_set = set()
    for key in e_query:
        q_set.update(v.lower() for v in e_query[key])
    for key in e_case:
        c_set.update(v.lower() for v in e_case[key])

    if not q_set and not c_set:
        return 0.5  # Neutral — both have no entities
    union = q_set | c_set
    if not union:
        return 0.0
    return len(q_set & c_set) / len(union)


# ═══════════════════════════════════════════════════════════════
# 6. ACCESSOR HELPERS  (used by other modules)
# ═══════════════════════════════════════════════════════════════

def get_corpus_df() -> pd.DataFrame:
    return _corpus_df

def get_tfidf_vectorizer():
    return _tfidf_vectorizer

def get_tfidf_matrix():
    return _tfidf_matrix

def get_corpus_embeddings() -> np.ndarray:
    return _corpus_embeddings
