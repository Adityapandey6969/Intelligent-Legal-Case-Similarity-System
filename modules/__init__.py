# modules/__init__.py
# Public API for the legal case similarity system

from modules.preprocessor import (
    clean_text,
    preprocess,
    validate_input,
    preprocess_corpus,
    ValidationError,
)

from modules.feature_extractor import (
    build_index,
    load_index,
    is_index_ready,
    encode_query_sbert,
    encode_query_tfidf,
    faiss_search,
    tfidf_similarity,
    extract_legal_entities,
    entity_match_score,
    get_corpus_df,
    get_tfidf_vectorizer,
    get_tfidf_matrix,
    get_corpus_embeddings,
)

from modules.similarity_engine import (
    compute_hybrid_score,
    get_confidence,
    retrieve_similar_cases,
    filter_results,
    retrieve_tfidf_only,
    retrieve_sbert_only,
)

from modules.explainability import (
    generate_explanation,
    attach_explanations,
)

from modules.analytics import AnalyticsEngine

from modules.evaluator import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    evaluate_system,
    compare_methods,
)

__all__ = [
    # Preprocessor
    'clean_text',
    'preprocess',
    'validate_input',
    'preprocess_corpus',
    'ValidationError',
    # Feature extractor
    'build_index',
    'load_index',
    'is_index_ready',
    'encode_query_sbert',
    'encode_query_tfidf',
    'faiss_search',
    'tfidf_similarity',
    'extract_legal_entities',
    'entity_match_score',
    'get_corpus_df',
    'get_tfidf_vectorizer',
    'get_tfidf_matrix',
    'get_corpus_embeddings',
    # Similarity engine
    'compute_hybrid_score',
    'get_confidence',
    'retrieve_similar_cases',
    'filter_results',
    'retrieve_tfidf_only',
    'retrieve_sbert_only',
    # Explainability
    'generate_explanation',
    'attach_explanations',
    # Analytics
    'AnalyticsEngine',
    # Evaluator
    'precision_at_k',
    'recall_at_k',
    'reciprocal_rank',
    'evaluate_system',
    'compare_methods',
]
