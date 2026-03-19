# ─────────────────────────────────────────────────────────────
# modules/similarity_engine.py  –  FAISS + Cross-Encoder + Hybrid
# ─────────────────────────────────────────────────────────────

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sentence_transformers import CrossEncoder

from config.settings import (
    CROSS_ENCODER_MODEL, FAISS_TOP_K, FINAL_TOP_K,
    W_SEMANTIC, W_TFIDF, W_ENTITY,
    CONF_HIGH, CONF_MEDIUM, CONF_LOW,
    COL_CASE_ID, COL_TITLE, COL_YEAR, COL_COURT,
    COL_TYPE, COL_LAWS, COL_RESULT,
)
from modules.preprocessor import preprocess
from modules.feature_extractor import (
    encode_query_sbert, encode_query_tfidf, faiss_search,
    tfidf_similarity, extract_legal_entities, entity_match_score,
    get_corpus_df,
)

# ── Cross-encoder (lazy load) ──────────────────────────────────
_cross_encoder = None

def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    return _cross_encoder


# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════

def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]."""
    if scores.max() == scores.min():
        return np.ones_like(scores) * 0.5
    scaler = MinMaxScaler()
    return scaler.fit_transform(scores.reshape(-1, 1)).flatten()


def compute_hybrid_score(
    semantic_score: float,
    tfidf_score:    float,
    entity_score:   float,
) -> float:
    """Weighted hybrid score: 0.70 × semantic + 0.20 × TF-IDF + 0.10 × entity."""
    return round(
        W_SEMANTIC * semantic_score
        + W_TFIDF  * tfidf_score
        + W_ENTITY * entity_score,
        4,
    )


def get_confidence(score: float) -> str:
    if score >= CONF_HIGH:
        return "HIGH"
    elif score >= CONF_MEDIUM:
        return "MEDIUM"
    return "LOW"


# ═══════════════════════════════════════════════════════════════
# MAIN RETRIEVAL PIPELINE
# ═══════════════════════════════════════════════════════════════

def retrieve_similar_cases(query_text: str, top_k: int = FINAL_TOP_K) -> list[dict]:
    """
    Full retrieval pipeline:
      1. Preprocess query
      2. FAISS candidate retrieval (top 20)
      3. Cross-Encoder re-ranking
      4. Hybrid score computation (semantic + TF-IDF + entity)
      5. Sort, filter, return top_k results

    Parameters
    ----------
    query_text : str   Raw legal case text
    top_k      : int   Number of results to return

    Returns
    -------
    list of result dicts (unsorted confidence filtering is in filter_results)
    """
    corpus_df = get_corpus_df()
    if corpus_df is None or corpus_df.empty:
        return []

    # ── Step 1: Preprocess ────────────────────────────────────
    clean_query = preprocess(query_text)

    # ── Step 2: Encode query ─────────────────────────────────
    query_sbert = encode_query_sbert(clean_query)
    query_tfidf = encode_query_tfidf(clean_query)
    query_ents  = extract_legal_entities(query_text)

    # ── Step 3: FAISS retrieval ───────────────────────────────
    distances, indices = faiss_search(query_sbert, top_k=FAISS_TOP_K)
    candidate_indices = indices[0]  # shape (FAISS_TOP_K,)

    # ── Step 4: Cross-Encoder re-ranking ─────────────────────
    ce  = _get_cross_encoder()
    candidate_texts = corpus_df.iloc[candidate_indices]["clean_text"].tolist()
    pairs = [[clean_query, t] for t in candidate_texts]
    ce_scores_raw = ce.predict(pairs)
    ce_scores_norm = _normalize_scores(np.array(ce_scores_raw))

    # ── Step 5: Compute hybrid scores ─────────────────────────
    results = []

    for rank_pos, (idx, ce_score) in enumerate(zip(candidate_indices, ce_scores_norm)):
        row = corpus_df.iloc[idx]

        tfidf_sim  = tfidf_similarity(query_tfidf, idx)
        case_ents  = extract_legal_entities(str(row.get(COL_TITLE, "")) + " " + str(row.get("judgment_text", row.get("clean_text", "")))[:2000])
        ent_score  = entity_match_score(query_ents, case_ents)
        hybrid     = compute_hybrid_score(float(ce_score), tfidf_sim, ent_score)
        confidence = get_confidence(hybrid)

        results.append({
            "rank":           None,
            "corpus_idx":     int(idx),
            "case_id":        str(row.get(COL_CASE_ID, idx)),
            "case_title":     str(row.get(COL_TITLE, "Unknown")),
            "year":           int(row.get(COL_YEAR,  0)) if str(row.get(COL_YEAR, "")).isdigit() else 0,
            "court":          str(row.get(COL_COURT, "Unknown")),
            "case_type":      str(row.get(COL_TYPE,  "Unknown")),
            "laws_cited":     str(row.get(COL_LAWS,  "")),
            "judgment_result":str(row.get(COL_RESULT,"Unknown")),
            "hybrid_score":   hybrid,
            "semantic_score": float(ce_score),
            "tfidf_score":    round(tfidf_sim, 4),
            "entity_score":   round(ent_score, 4),
            "confidence":     confidence,
            "explanation":    None,   # filled by explainability module
        })

    # Sort by hybrid score (desc) and assign ranks
    results.sort(key=lambda x: x["hybrid_score"], reverse=True)
    for i, r in enumerate(results[:top_k], 1):
        r["rank"] = i

    return results[:top_k]


# ═══════════════════════════════════════════════════════════════
# CONFIDENCE FILTER
# ═══════════════════════════════════════════════════════════════

def filter_results(results: list[dict]) -> list[dict]:
    """
    Apply confidence badges and reject results below CONF_LOW threshold.
    Returns filtered list (may contain a 'message' dict if nothing passes).
    """
    filtered = []
    for r in results:
        score = r["hybrid_score"]

        if score >= CONF_HIGH:
            r["display_badge"]   = "✅ HIGH CONFIDENCE"
            r["show_warning"]    = False
            r["warning_message"] = ""
            filtered.append(r)

        elif score >= CONF_MEDIUM:
            r["display_badge"]   = "🟡 MODERATE CONFIDENCE"
            r["show_warning"]    = False
            r["warning_message"] = ""
            filtered.append(r)

        elif score >= CONF_LOW:
            r["display_badge"]   = "⚠️ LOW CONFIDENCE"
            r["show_warning"]    = True
            r["warning_message"] = (
                "This result has a low similarity score. "
                "Please verify manually before relying on it."
            )
            filtered.append(r)
        # else: reject silently

    if not filtered:
        return [{
            "message": (
                "No sufficiently similar cases found in the database. "
                "Try providing more detailed case text or rephrase the description."
            ),
            "is_empty": True,
        }]

    return filtered


# ═══════════════════════════════════════════════════════════════
# SINGLE-METHOD RETRIEVERS  (for A/B comparison in evaluator)
# ═══════════════════════════════════════════════════════════════

def retrieve_tfidf_only(query_text: str, top_k: int = FINAL_TOP_K) -> list[dict]:
    """Retrieve using TF-IDF cosine similarity only."""
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    from modules.feature_extractor import get_tfidf_matrix

    clean_query = preprocess(query_text)
    query_vec   = encode_query_tfidf(clean_query)
    tfidf_mat   = get_tfidf_matrix()
    corpus_df   = get_corpus_df()

    sims = cos_sim(query_vec, tfidf_mat).flatten()
    top_indices = sims.argsort()[::-1][:top_k]

    results = []
    for rank, idx in enumerate(top_indices, 1):
        row = corpus_df.iloc[idx]
        results.append({
            "rank":         rank,
            "corpus_idx":   int(idx),
            "case_id":      str(row.get(COL_CASE_ID, idx)),
            "case_title":   str(row.get(COL_TITLE, "Unknown")),
            "hybrid_score": round(float(sims[idx]), 4),
            "confidence":   get_confidence(float(sims[idx])),
        })
    return results


def retrieve_sbert_only(query_text: str, top_k: int = FINAL_TOP_K) -> list[dict]:
    """Retrieve using SBERT cosine similarity (FAISS) only."""
    clean_query = preprocess(query_text)
    query_sbert = encode_query_sbert(clean_query)
    distances, indices = faiss_search(query_sbert, top_k=top_k)
    corpus_df = get_corpus_df()

    results = []
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), 1):
        row = corpus_df.iloc[idx]
        score = float(dist)
        results.append({
            "rank":         rank,
            "corpus_idx":   int(idx),
            "case_id":      str(row.get(COL_CASE_ID, idx)),
            "case_title":   str(row.get(COL_TITLE, "Unknown")),
            "hybrid_score": round(score, 4),
            "confidence":   get_confidence(score),
        })
    return results
