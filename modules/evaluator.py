# ─────────────────────────────────────────────────────────────
# modules/evaluator.py  –  Precision@K, Recall@K, MRR + A/B
# ─────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from tqdm import tqdm

from modules.similarity_engine import (
    retrieve_similar_cases,
    retrieve_tfidf_only,
    retrieve_sbert_only,
)


# ═══════════════════════════════════════════════════════════════
# CORE METRICS
# ═══════════════════════════════════════════════════════════════

def precision_at_k(retrieved_ids: list, relevant_ids: list, k: int = 5) -> float:
    """Fraction of top-k retrieved cases that are relevant."""
    retrieved_k = set(retrieved_ids[:k])
    relevant    = set(relevant_ids)
    if k == 0:
        return 0.0
    return len(retrieved_k & relevant) / k


def recall_at_k(retrieved_ids: list, relevant_ids: list, k: int = 5) -> float:
    """Fraction of all relevant cases that appear in top-k."""
    retrieved_k = set(retrieved_ids[:k])
    relevant    = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(retrieved_k & relevant) / len(relevant)


def reciprocal_rank(retrieved_ids: list, relevant_ids: list) -> float:
    """1 / rank of first relevant result (0.0 if none found)."""
    relevant = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids, 1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


# ═══════════════════════════════════════════════════════════════
# SYSTEM EVALUATOR
# ═══════════════════════════════════════════════════════════════

def evaluate_system(
    test_queries:  list[str],
    ground_truth:  dict,          # {query_index (int): [relevant_case_ids]}
    retrieve_fn=None,
    top_k: int = 5,
    show_progress: bool = True,
) -> dict:
    """
    Evaluate a retrieval function on a test set.

    Parameters
    ----------
    test_queries : list of query strings
    ground_truth : dict mapping query index → list of relevant case IDs
    retrieve_fn  : callable(query_text, top_k) → list[dict]
                   Defaults to retrieve_similar_cases (hybrid).
    top_k        : number of results to evaluate

    Returns
    -------
    dict with Precision@K, Recall@K, MRR, and per-query detail.
    """
    if retrieve_fn is None:
        retrieve_fn = retrieve_similar_cases

    precision_scores = []
    recall_scores    = []
    mrr_scores       = []
    per_query        = []

    iterator = tqdm(enumerate(test_queries), total=len(test_queries),
                    desc="Evaluating") if show_progress else enumerate(test_queries)

    for i, query in iterator:
        relevant_ids = ground_truth.get(i, [])

        try:
            results = retrieve_fn(query, top_k=top_k)
            retrieved_ids = [r.get("case_id", str(r.get("corpus_idx", ""))) for r in results]
        except Exception as e:
            retrieved_ids = []
            print(f"[Evaluator] Error on query {i}: {e}")

        p_k = precision_at_k(retrieved_ids, relevant_ids, top_k)
        r_k = recall_at_k(retrieved_ids, relevant_ids, top_k)
        rr  = reciprocal_rank(retrieved_ids, relevant_ids)

        precision_scores.append(p_k)
        recall_scores.append(r_k)
        mrr_scores.append(rr)

        per_query.append({
            "query_idx":     i,
            "query_preview": query[:80] + "…",
            "precision":     round(p_k, 4),
            "recall":        round(r_k, 4),
            "rr":            round(rr, 4),
            "retrieved":     retrieved_ids,
            "relevant":      relevant_ids,
        })

    return {
        "Precision@K": round(float(np.mean(precision_scores)), 4),
        "Recall@K":    round(float(np.mean(recall_scores)), 4),
        "MRR":         round(float(np.mean(mrr_scores)), 4),
        "Num Queries": len(test_queries),
        "K":           top_k,
        "per_query":   per_query,
    }


# ═══════════════════════════════════════════════════════════════
# A/B METHOD COMPARISON
# ═══════════════════════════════════════════════════════════════

def compare_methods(
    test_queries: list[str],
    ground_truth: dict,
    top_k: int = 5,
) -> pd.DataFrame:
    """
    Run evaluation for all four retrieval methods and return a comparison table.
    """
    methods = {
        "TF-IDF Only":          retrieve_tfidf_only,
        "SBERT Only":           retrieve_sbert_only,
        "Hybrid (Full)":        retrieve_similar_cases,
    }

    rows = []
    for name, fn in methods.items():
        print(f"\n[Evaluator] Running: {name}")
        scores = evaluate_system(test_queries, ground_truth, retrieve_fn=fn, top_k=top_k)
        rows.append({
            "Method":       name,
            "Precision@K":  scores["Precision@K"],
            "Recall@K":     scores["Recall@K"],
            "MRR":          scores["MRR"],
        })

    df = pd.DataFrame(rows).set_index("Method")
    return df
