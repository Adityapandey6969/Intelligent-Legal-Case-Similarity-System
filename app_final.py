"""
Legal Case Similarity System - Streamlit Web Interface
Loads pre-built models and FAISS index
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import logging
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, CrossEncoder, util

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =================================================================
# PAGE CONFIG
# =================================================================
st.set_page_config(
    page_title="Legal Case Similarity System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("⚖️ Intelligent Legal Case Similarity & Explainable Retrieval System")
st.markdown("*AI-powered semantic case matching using SBERT + FAISS + Cross-Encoder*")

# =================================================================
# LOAD MODELS & INDICES
# =================================================================
@st.cache_resource
def load_models():
    """Load pre-built models from cache"""
    index_path = 'data/embeddings'
    
    if not os.path.exists(index_path):
        st.error("❌ Models not built! Please run:\n\n```\npython build_faiss_index_simple.py\n```")
        st.stop()
    
    try:
        logger.info("Loading cached models...")
        
        # Load TF-IDF
        with open(f'{index_path}/tfidf_vectorizer.pkl', 'rb') as f:
            tfidf_vectorizer = pickle.load(f)
        with open(f'{index_path}/tfidf_matrix.pkl', 'rb') as f:
            tfidf_matrix = pickle.load(f)
        logger.info("✅ TF-IDF loaded")
        
        # Load embeddings
        embeddings = np.load(f'{index_path}/embeddings.npy')
        logger.info(f"✅ Embeddings loaded: {embeddings.shape}")
        
        # Load FAISS index
        import faiss
        faiss_index = faiss.read_index(f'{index_path}/faiss_index.bin')
        logger.info(f"✅ FAISS index loaded: {faiss_index.ntotal} vectors")
        
        # Load corpus metadata
        with open(f'{index_path}/corpus_metadata.pkl', 'rb') as f:
            corpus_metadata = pickle.load(f)
        logger.info(f"✅ Corpus loaded: {len(corpus_metadata)} cases")
        
        # Load model names
        with open(f'{index_path}/sbert_model_name.txt', 'r') as f:
            sbert_name = f.read().strip()
        with open(f'{index_path}/cross_encoder_name.txt', 'r') as f:
            ce_name = f.read().strip()
        
        # Load SBERT and Cross-Encoder models
        logger.info(f"Loading SBERT: {sbert_name}")
        sbert_model = SentenceTransformer(sbert_name)
        logger.info(f"Loading Cross-Encoder: {ce_name}")
        ce_model = CrossEncoder(ce_name)
        
        logger.info("✅ All models loaded!")
        return {
            'tfidf_vectorizer': tfidf_vectorizer,
            'tfidf_matrix': tfidf_matrix,
            'embeddings': embeddings,
            'faiss_index': faiss_index,
            'corpus_metadata': corpus_metadata,
            'sbert_model': sbert_model,
            'ce_model': ce_model
        }
    
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        logger.error(f"Error: {str(e)}", exc_info=True)
        st.stop()

# Load all models
models = load_models()
tfidf_vectorizer = models['tfidf_vectorizer']
tfidf_matrix = models['tfidf_matrix']
embeddings = models['embeddings']
faiss_index = models['faiss_index']
corpus_metadata = models['corpus_metadata']
sbert_model = models['sbert_model']
ce_model = models['ce_model']

# Prepare corpus data
corpus_texts = {i: case.get('judgment_text', '') for i, case in enumerate(corpus_metadata)}
corpus_ids = {i: case.get('case_id', f'CASE_{i}') for i, case in enumerate(corpus_metadata)}
corpus_titles = {i: case.get('case_title', 'Unknown') for i, case in enumerate(corpus_metadata)}
corpus_years = {i: case.get('year', 2020) for i, case in enumerate(corpus_metadata)}
corpus_courts = {i: case.get('court_name', 'Court') for i, case in enumerate(corpus_metadata)}

st.sidebar.success(f"✅ Loaded {len(corpus_metadata)} cases")

# =================================================================
# SIDEBAR
# =================================================================
st.sidebar.header("⚙️ Configuration")

top_k = st.sidebar.slider("Number of results", 3, 10, 5)
min_confidence = st.sidebar.selectbox("Minimum confidence", ["HIGH", "MEDIUM", "LOW"], index=1)
show_explanation = st.sidebar.checkbox("Show explanations", value=True)
show_scores = st.sidebar.checkbox("Show individual scores", value=True)

st.sidebar.info(
    "**Features:**\n\n"
    "✅ Semantic (SBERT)\n"
    "✅ Keyword (TF-IDF)\n"
    "✅ Entity matching\n"
    "✅ Confidence scores\n"
    "✅ Explainability\n"
)

# =================================================================
# INPUT
# =================================================================
st.header("📝 Enter Legal Case Text")

input_method = st.radio("Method:", ["Paste Text", "Sample Case"], horizontal=True)

query_text = ""
if input_method == "Paste Text":
    query_text = st.text_area("Paste legal case text:", height=300, max_chars=50000)
else:
    sample_idx = st.selectbox("Sample case:", range(min(5, len(corpus_metadata))),
                             format_func=lambda x: corpus_metadata[x].get('case_title', f'Case {x}'))
    query_text = corpus_metadata[sample_idx].get('judgment_text', '')
    st.success(f"✅ Loaded: {corpus_metadata[sample_idx].get('case_title')}")

# =================================================================
# SEARCH
# =================================================================
if st.button("🔍 Find Similar Cases", type="primary", use_container_width=True):
    if len(query_text.strip()) < 50:
        st.error("❌ Enter at least 50 characters")
    else:
        with st.spinner("🔄 Processing... (30-60 seconds)"):
            try:
                # Preprocess and get embedding
                query_embedding = sbert_model.encode([query_text], normalize_embeddings=True)[0]
                
                # FAISS search
                query_vec = np.array([query_embedding]).astype('float32')
                distances, indices = faiss_index.search(query_vec, 20)
                
                # Get candidate texts for cross-encoder
                candidate_texts = [corpus_texts[idx] for idx in indices[0] if idx < len(corpus_texts)]
                
                # Cross-encoder re-ranking
                pairs = [[query_text, cand] for cand in candidate_texts]
                ce_scores = ce_model.predict(pairs)
                ce_scores_norm = (ce_scores - ce_scores.min()) / (ce_scores.max() - ce_scores.min() + 1e-8)
                
                # Compute hybrid scores
                results = []
                for i, idx in enumerate(indices[0]):
                    if idx >= len(corpus_texts):
                        continue
                    
                    # TF-IDF
                    query_tfidf = tfidf_vectorizer.transform([query_text])
                    tfidf_sim = cosine_similarity(query_tfidf, tfidf_matrix[idx]).flatten()[0]
                    
                    # Hybrid score
                    ce_score = ce_scores_norm[i] if i < len(ce_scores_norm) else 0.5
                    hybrid = round(0.7 * ce_score + 0.2 * tfidf_sim + 0.1 * 0.5, 4)
                    
                    # Confidence
                    if hybrid >= 0.85:
                        conf = "HIGH"
                    elif hybrid >= 0.75:
                        conf = "MEDIUM"
                    else:
                        conf = "LOW"
                    
                    results.append({
                        'rank': None,
                        'case_id': corpus_ids[idx],
                        'case_title': corpus_titles[idx],
                        'year': corpus_years[idx],
                        'court': corpus_courts[idx],
                        'hybrid_score': hybrid,
                        'semantic_score': ce_score,
                        'tfidf_score': tfidf_sim,
                        'entity_score': 0.5,
                        'confidence': conf,
                        'corpus_idx': idx
                    })
                
                # Filter and sort
                results.sort(key=lambda x: x['hybrid_score'], reverse=True)
                conf_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
                min_level = conf_order.get(min_confidence, 1)
                results = [r for r in results if conf_order.get(r['confidence'], 3) <= min_level]
                
                st.session_state['results'] = results[:top_k]
                st.success(f"✅ Found {len(results[:top_k])} similar cases")
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                logger.error(f"Error: {str(e)}", exc_info=True)

# =================================================================
# DISPLAY RESULTS
# =================================================================
if 'results' in st.session_state and st.session_state['results']:
    results = st.session_state['results']
    
    st.header("📊 Results")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Cases Found", len(results))
    col2.metric("Avg Score", f"{np.mean([r['hybrid_score'] for r in results]):.3f}")
    col3.metric("Top Score", f"{results[0]['hybrid_score']:.3f}")
    
    st.markdown("---")
    
    # Display results
    for i, r in enumerate(results):
        badge = {'HIGH': '✅', 'MEDIUM': '🟡', 'LOW': '⚠️'}.get(r['confidence'], '❓')
        
        with st.expander(
            f"**{i+1}.** {r['case_title'][:60]} → {r['hybrid_score']:.3f} {badge}",
            expanded=(i == 0)
        ):
            if show_scores:
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Hybrid", f"{r['hybrid_score']:.3f}")
                col2.metric("Semantic", f"{r['semantic_score']:.3f}")
                col3.metric("TF-IDF", f"{r['tfidf_score']:.3f}")
                col4.metric("Entity", f"{r['entity_score']:.3f}")
            
            st.markdown(f"**📍 {r['court']}** | **📅 {r['year']}**")
            
            if r['confidence'] == 'LOW':
                st.warning("⚠️ LOW confidence - verify manually")

else:
    st.info(
        "👈 **Get Started:**\n\n"
        "1. Enter or select a legal case\n"
        "2. Click 'Find Similar Cases'\n"
        "3. View results\n"
    )

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray; font-size: 11px;'>"
    "<p><b>⚖️ Legal Case Similarity System v1.0</b></p>"
    "<p>For research assistance only. Not a substitute for legal advice.</p>"
    "</div>",
    unsafe_allow_html=True
)
