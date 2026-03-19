# ─────────────────────────────────────────────────────────────
# modules/explainability.py  –  "Why is this case similar?"
# ─────────────────────────────────────────────────────────────

from sentence_transformers import util
from modules.preprocessor  import preprocess
from modules.feature_extractor import (
    extract_legal_entities, get_tfidf_vectorizer, _get_sbert
)


# ═══════════════════════════════════════════════════════════════
# MAIN EXPLANATION GENERATOR
# ═══════════════════════════════════════════════════════════════

def generate_explanation(
    query_text: str,
    case_text:  str,
    result:     dict,
) -> dict:
    """
    Generate human-readable explanation for one retrieved case.

    Returns
    -------
    dict with keys:
        common_terms        : list[str]
        matching_entities   : list[str]
        similar_sentences   : list[dict]  (query_sentence, case_sentence, score)
        summary             : str
    """
    explanation = {
        "common_terms":      [],
        "matching_entities": [],
        "similar_sentences": [],
        "summary":           "",
    }

    try:
        vectorizer = get_tfidf_vectorizer()

        # ── 1. Common meaningful legal terms ──────────────────
        q_tokens = set(preprocess(query_text).split())
        c_tokens = set(preprocess(case_text).split())
        common   = q_tokens & c_tokens

        if vectorizer is not None:
            vocab = vectorizer.vocabulary_
            # Keep only terms in the TF-IDF vocabulary (meaningful terms)
            legal_common = [t for t in common if t in vocab]
            # Sort by IDF weight (higher index ≈ rarer ≈ more meaningful)
            legal_common.sort(key=lambda x: vocab.get(x, 0), reverse=True)
            explanation["common_terms"] = legal_common[:10]
        else:
            explanation["common_terms"] = sorted(common)[:10]

        # ── 2. Matching named entities ─────────────────────────
        q_ents = extract_legal_entities(query_text)
        c_ents = extract_legal_entities(case_text)

        for key in q_ents:
            q_set = {e.lower() for e in q_ents[key]}
            c_set = {e.lower() for e in c_ents[key]}
            matches = q_set & c_set
            if matches:
                for m in matches:
                    explanation["matching_entities"].append(f"{key.capitalize()}: {m}")

        # ── 3. Most similar sentences ──────────────────────────
        q_sents = [s.strip() for s in query_text.split(".") if len(s.strip()) > 30][:20]
        c_sents = [s.strip() for s in case_text.split(".")  if len(s.strip()) > 30][:50]

        if q_sents and c_sents:
            model  = _get_sbert()
            q_embs = model.encode(q_sents, convert_to_tensor=True)
            c_embs = model.encode(c_sents, convert_to_tensor=True)
            sim_mat = util.cos_sim(q_embs, c_embs)

            pairs = []
            for qi in range(len(q_sents)):
                for ci in range(len(c_sents)):
                    pairs.append((float(sim_mat[qi][ci]), qi, ci))

            pairs.sort(reverse=True)
            seen_q = set()
            for score, qi, ci in pairs:
                if qi not in seen_q and len(explanation["similar_sentences"]) < 3:
                    explanation["similar_sentences"].append({
                        "query_sentence": q_sents[qi][:250] + "…",
                        "case_sentence":  c_sents[ci][:250] + "…",
                        "sentence_similarity": round(score, 3),
                    })
                    seen_q.add(qi)

        # ── 4. Summary sentence ────────────────────────────────
        parts = [
            f"Similarity Score: {result['hybrid_score']:.2f} ({result['confidence']} confidence)",
        ]
        if explanation["common_terms"]:
            parts.append("Common terms: " + ", ".join(explanation["common_terms"][:5]))
        if explanation["matching_entities"]:
            parts.append("Shared entities: " + ", ".join(explanation["matching_entities"][:3]))

        explanation["summary"] = " | ".join(parts)

    except Exception as e:
        explanation["summary"] = f"(Explanation unavailable: {e})"

    return explanation


def attach_explanations(
    query_text: str,
    results:    list[dict],
    corpus_df,
) -> list[dict]:
    """
    Given a list of result dicts (from similarity_engine), attach an
    'explanation' field to each one.
    """
    text_col = "judgment_text" if "judgment_text" in corpus_df.columns else "clean_text"

    for r in results:
        if r.get("is_empty"):
            continue
        case_text = str(corpus_df.iloc[r["corpus_idx"]].get(text_col, ""))[:10_000]
        r["explanation"] = generate_explanation(query_text, case_text, r)

    return results
