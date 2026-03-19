# ─────────────────────────────────────────────────────────────
# app.py  –  Streamlit Web Application
# Intelligent Legal Case Similarity & Explainable Retrieval System
# ─────────────────────────────────────────────────────────────

import os
import sys

import streamlit as st

# ── Page config (MUST be first Streamlit call) ─────────────────
st.set_page_config(
    page_title="Legal Case Similarity System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Ensure modules are importable from project root ────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.preprocessor      import validate_input, ValidationError
from modules.feature_extractor import load_index, is_index_ready, build_index, get_corpus_df
from modules.similarity_engine import retrieve_similar_cases, filter_results
from modules.explainability    import attach_explanations
from modules.analytics         import AnalyticsEngine
from config.settings           import FINAL_TOP_K


# ═══════════════════════════════════════════════════════════════
# GLOBAL CSS STYLING
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Main header ── */
.main-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 40%, #0f3460 100%);
    color: white;
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(15, 52, 96, 0.35);
}
.main-header h1 { margin: 0; font-size: 2rem; font-weight: 700; }
.main-header p  { margin: 0.3rem 0 0; opacity: 0.8; font-size: 0.95rem; }

/* ── Metric cards ── */
.metric-row { display: flex; gap: 1rem; margin: 1rem 0; }
.metric-card {
    flex: 1;
    background: #f8faff;
    border: 1px solid #e0e7ff;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-card .label { font-size: 0.75rem; color: #64748b; font-weight: 500; }
.metric-card .value { font-size: 1.6rem; font-weight: 700; color: #1e3a8a; }

/* ── Result cards ── */
.result-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    transition: box-shadow 0.2s ease;
}
.result-card:hover { box-shadow: 0 6px 20px rgba(0,0,0,0.1); }
.result-card .rank-badge {
    display: inline-block;
    background: #1e3a8a;
    color: white;
    border-radius: 8px;
    padding: 0.2rem 0.7rem;
    font-weight: 700;
    font-size: 0.85rem;
    margin-right: 0.5rem;
}

/* ── Confidence badges ── */
.badge-high   { background:#d1fae5; color:#065f46; border-radius:8px; padding:0.15rem 0.6rem; font-size:0.82rem; font-weight:600; }
.badge-medium { background:#fef9c3; color:#92400e; border-radius:8px; padding:0.15rem 0.6rem; font-size:0.82rem; font-weight:600; }
.badge-low    { background:#fee2e2; color:#991b1b; border-radius:8px; padding:0.15rem 0.6rem; font-size:0.82rem; font-weight:600; }

/* ── Score bar ── */
.score-bar-bg { background:#e2e8f0; border-radius:999px; height:8px; width:100%; margin-top:4px; }
.score-bar    { background: linear-gradient(90deg, #3b82f6, #1e40af); border-radius:999px; height:8px; }

/* ── Section header ── */
.section-header {
    font-size: 1.2rem;
    font-weight: 600;
    color: #1e3a8a;
    border-left: 4px solid #3b82f6;
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem;
}

/* ── Explanation block ── */
.explanation-box {
    background: #f0f9ff;
    border-left: 3px solid #38bdf8;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin-top: 0.5rem;
    font-size: 0.88rem;
}
.explanation-box .exp-title { font-weight: 600; color: #0369a1; margin-bottom: 0.3rem; }

/* ── Tag chip ── */
.tag {
    display: inline-block;
    background: #dbeafe;
    color: #1d4ed8;
    border-radius: 999px;
    padding: 0.15rem 0.6rem;
    font-size: 0.78rem;
    margin: 2px;
    font-weight: 500;
}

/* ── Info bar ── */
.info-bar {
    background: #f1f5f9;
    border-radius: 10px;
    padding: 0.6rem 1rem;
    font-size: 0.85rem;
    color: #475569;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def confidence_badge_html(conf: str) -> str:
    mapping = {
        "HIGH":   ("badge-high",   "✅ HIGH CONFIDENCE"),
        "MEDIUM": ("badge-medium", "🟡 MODERATE CONFIDENCE"),
        "LOW":    ("badge-low",    "⚠️ LOW CONFIDENCE"),
    }
    cls, label = mapping.get(conf, ("badge-low", conf))
    return f'<span class="{cls}">{label}</span>'


def score_bar_html(score: float) -> str:
    pct = int(score * 100)
    return (
        f'<div class="score-bar-bg">'
        f'<div class="score-bar" style="width:{pct}%"></div>'
        f'</div>'
    )


def tags_html(terms: list) -> str:
    return " ".join(f'<span class="tag">{t}</span>' for t in terms)


# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    top_k = st.slider("🔢 Number of results", min_value=3, max_value=10, value=5)

    min_confidence = st.selectbox(
        "🎯 Minimum confidence to show",
        options=["HIGH", "MEDIUM", "LOW"],
        index=1,
        help="Results below this confidence level will be hidden.",
    )

    show_explanation = st.checkbox("💡 Show Explanations", value=True)
    show_analytics   = st.checkbox("📈 Show Analytics Dashboard", value=True)

    st.markdown("---")
    st.markdown("### 📁 Index Management")

    if is_index_ready():
        df = get_corpus_df() if load_index() else None
        n  = len(df) if df is not None else "?"
        st.success(f"✅ Index ready ({n} cases)")
    else:
        st.warning("⚠️ Index not built yet")
        st.info("Place your CSV in `data/raw/` then click Build.")

    if st.button("🔨 Build / Rebuild Index", use_container_width=True):
        with st.spinner("Building index… This may take a few minutes."):
            try:
                build_index()
                load_index()
                st.success("✅ Index built successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.78rem;color:#94a3b8;'>"
        "Group: Aditya · Chhavi · Hemakshi · Himanshu<br>"
        "NLP Lab Project · 2025–26"
        "</div>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>⚖️ Intelligent Legal Case Similarity System</h1>
    <p>AI-powered legal case retrieval with Hybrid NLP · Explainability · Confidence Scoring</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# INDEX GUARD
# ═══════════════════════════════════════════════════════════════

if not is_index_ready():
    st.error(
        "**Index not found.** Please place your dataset CSV in `data/raw/` "
        "and click **Build Index** in the sidebar to get started."
    )
    st.stop()

# Load index into memory (fast if already loaded)
if not load_index():
    st.error("Failed to load index. Please rebuild it from the sidebar.")
    st.stop()

corpus_df = get_corpus_df()


# ═══════════════════════════════════════════════════════════════
# INPUT SECTION
# ═══════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">📝 Enter Legal Case Text</div>', unsafe_allow_html=True)

query_method = st.radio(
    "Input method",
    options=["✏️ Type / Paste Text", "📄 Upload .txt File"],
    horizontal=True,
    label_visibility="collapsed",
)

query_text = ""

if query_method == "✏️ Type / Paste Text":
    query_text = st.text_area(
        "Paste your legal case text below:",
        height=220,
        placeholder=(
            "Example: The accused was charged under Section 302 of IPC for "
            "committing murder. The sessions court convicted him based on "
            "eyewitness testimony and forensic evidence…"
        ),
    )
else:
    uploaded = st.file_uploader(
        "Upload a .txt file containing the case text",
        type=["txt"],
        accept_multiple_files=False,
    )
    if uploaded is not None:
        try:
            query_text = uploaded.read().decode("utf-8", errors="replace")
            st.success(f"✅ File loaded: `{uploaded.name}` ({len(query_text):,} characters)")
        except Exception as e:
            st.error(f"Could not read file: {e}")

# Character counter
if query_text:
    col_a, col_b = st.columns([3, 1])
    with col_b:
        char_count = len(query_text)
        st.caption(f"{char_count:,} characters · ~{len(query_text.split()):,} words")

# Search button
search_clicked = st.button(
    "🔍 Find Similar Cases",
    type="primary",
    use_container_width=True,
    disabled=(not query_text.strip()),
)


# ═══════════════════════════════════════════════════════════════
# SEARCH & RESULTS
# ═══════════════════════════════════════════════════════════════

if search_clicked and query_text.strip():

    # ── Input validation ──────────────────────────────────────
    try:
        query_text = validate_input(query_text)
    except ValidationError as ve:
        st.error(str(ve))
        st.stop()

    # ── Retrieval ─────────────────────────────────────────────
    with st.spinner("🔄 Analyzing case and finding similar cases…"):
        try:
            raw_results = retrieve_similar_cases(query_text, top_k=top_k)
        except Exception as e:
            st.error(f"Retrieval error: {e}")
            st.stop()

    # Attach explanations
    if show_explanation:
        with st.spinner("💡 Generating explanations…"):
            raw_results = attach_explanations(query_text, raw_results, corpus_df)

    # Apply confidence filter
    all_results = filter_results(raw_results)

    # Apply minimum confidence filter from sidebar
    conf_order = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
    min_order  = conf_order.get(min_confidence, 1)
    results = [
        r for r in all_results
        if r.get("is_empty") or conf_order.get(r.get("confidence", "LOW"), 0) >= min_order
    ] or [{"message": "No results match the selected confidence threshold.", "is_empty": True}]

    # ──────────────────────────────────────────────────────────
    # RESULTS DISPLAY
    # ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Retrieved Cases</div>', unsafe_allow_html=True)

    if results and results[0].get("is_empty"):
        st.warning(results[0].get("message", "No results found."))
    else:
        valid = [r for r in results if not r.get("is_empty")]

        for r in valid:
            conf  = r.get("confidence", "LOW")
            score = r.get("hybrid_score", 0)
            exp   = r.get("explanation", {}) or {}

            with st.container():
                st.markdown(f"""
                <div class="result-card">
                    <div>
                        <span class="rank-badge">#{r['rank']}</span>
                        <strong style="font-size:1.05rem">{r['case_title']}</strong>
                        &nbsp;&nbsp;{confidence_badge_html(conf)}
                    </div>
                    <div class="info-bar" style="margin-top:0.6rem">
                        🏛️ {r.get('court','–')} &nbsp;|&nbsp;
                        📅 {r.get('year','–')} &nbsp;|&nbsp;
                        📂 {r.get('case_type','–')} &nbsp;|&nbsp;
                        ⚖️ {r.get('judgment_result','–')}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if r.get("show_warning"):
                    st.warning(f"⚠️ {r.get('warning_message','')}")

                # Score metrics
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Hybrid Score",   f"{score:.3f}")
                c2.metric("Semantic Score", f"{r.get('semantic_score',0):.3f}")
                c3.metric("TF-IDF Score",   f"{r.get('tfidf_score',0):.3f}")
                c4.metric("Entity Score",   f"{r.get('entity_score',0):.3f}")

                # Score bar
                st.markdown(score_bar_html(score), unsafe_allow_html=True)
                st.caption(f"Hybrid similarity: {int(score*100)}%")

                # Explanation
                if show_explanation and exp:
                    with st.expander("💡 Why is this case similar?", expanded=False):
                        if exp.get("summary"):
                            st.info(exp["summary"])

                        if exp.get("common_terms"):
                            st.markdown("**Common Legal Terms:**")
                            st.markdown(tags_html(exp["common_terms"]), unsafe_allow_html=True)

                        if exp.get("matching_entities"):
                            st.markdown("**Matching Entities:**")
                            st.markdown(tags_html(exp["matching_entities"]), unsafe_allow_html=True)

                        if exp.get("similar_sentences"):
                            st.markdown("**Most Similar Sentences:**")
                            for sp in exp["similar_sentences"]:
                                with st.container():
                                    col_l, col_r = st.columns(2)
                                    with col_l:
                                        st.markdown(
                                            f'<div class="explanation-box">'
                                            f'<div class="exp-title">Your Query</div>'
                                            f'<i>"{sp["query_sentence"]}"</i>'
                                            f'</div>',
                                            unsafe_allow_html=True,
                                        )
                                    with col_r:
                                        st.markdown(
                                            f'<div class="explanation-box">'
                                            f'<div class="exp-title">Retrieved Case '
                                            f'<small>(sim: {sp["sentence_similarity"]})</small></div>'
                                            f'<i>"{sp["case_sentence"]}"</i>'
                                            f'</div>',
                                            unsafe_allow_html=True,
                                        )

                if exp.get("similar_sentences") or show_explanation:
                    st.markdown("")   # spacer

        # ──────────────────────────────────────────────────────
        # ANALYTICS SECTION
        # ──────────────────────────────────────────────────────
        if show_analytics:
            st.markdown("---")
            st.markdown('<div class="section-header">📈 Analytics Dashboard</div>', unsafe_allow_html=True)

            analytics = AnalyticsEngine(valid, corpus_df)

            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📅 Year Distribution",
                "🔤 Frequent Terms",
                "☁️ Word Cloud",
                "📊 Score Distribution",
                "📋 Method Comparison",
            ])

            with tab1:
                fig = analytics.year_distribution()
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Year data not available for these cases.")

            with tab2:
                fig = analytics.frequent_terms(top_n=20)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No frequent terms to display.")

            with tab3:
                fig = analytics.word_cloud()
                if fig:
                    st.pyplot(fig)
                else:
                    st.info("Not enough text for word cloud.")

            with tab4:
                fig = analytics.score_distribution()
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

            with tab5:
                df_comp = analytics.method_comparison_table()
                if not df_comp.empty:
                    st.dataframe(
                        df_comp.style.format({
                            "Hybrid Score":   "{:.4f}",
                            "Semantic Score": "{:.4f}",
                            "TF-IDF Score":   "{:.4f}",
                            "Entity Score":   "{:.4f}",
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )


# ═══════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#94a3b8;font-size:0.8rem;'>"
    "⚖️ Intelligent Legal Case Similarity System &nbsp;·&nbsp; "
    "NLP Lab Project 2025–26 &nbsp;·&nbsp; "
    "For educational purposes only — not legal advice."
    "</div>",
    unsafe_allow_html=True,
)
