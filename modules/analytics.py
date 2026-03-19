# ─────────────────────────────────────────────────────────────
# modules/analytics.py  –  Charts & visualizations
# ─────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
from wordcloud import WordCloud

from modules.preprocessor      import preprocess
from modules.feature_extractor import get_corpus_df

# Apply a clean, consistent style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 120})


class AnalyticsEngine:
    """
    Generates all visualization charts for the analytics dashboard.

    Parameters
    ----------
    results   : list[dict]  Filtered results from similarity_engine
    corpus_df : pd.DataFrame  Full corpus (from feature_extractor)
    """

    def __init__(self, results: list, corpus_df: pd.DataFrame = None):
        self.results   = [r for r in results if not r.get("is_empty")]
        self.corpus_df = corpus_df if corpus_df is not None else get_corpus_df()

    # ── helpers ───────────────────────────────────────────────
    def _get_full_texts(self) -> list[str]:
        col = "judgment_text" if "judgment_text" in self.corpus_df.columns else "clean_text"
        return [
            str(self.corpus_df.iloc[r["corpus_idx"]].get(col, ""))[:5_000]
            for r in self.results
        ]

    # ─────────────────────────────────────────────────────────
    # 1. YEAR-WISE DISTRIBUTION (Plotly bar chart)
    # ─────────────────────────────────────────────────────────
    def year_distribution(self):
        years = [r["year"] for r in self.results if r.get("year") and int(r["year"]) > 1900]
        if not years:
            return None

        year_counts = Counter(years)
        df = pd.DataFrame(sorted(year_counts.items()), columns=["Year", "Count"])

        fig = px.bar(
            df, x="Year", y="Count",
            title="📅 Year-wise Distribution of Similar Cases",
            color="Count",
            color_continuous_scale="Blues",
            labels={"Count": "Number of Cases"},
        )
        fig.update_layout(
            plot_bgcolor="white",
            coloraxis_showscale=False,
            title_font_size=16,
        )
        return fig

    # ─────────────────────────────────────────────────────────
    # 2. TOP FREQUENT LEGAL TERMS (Plotly horizontal bar)
    # ─────────────────────────────────────────────────────────
    def frequent_terms(self, top_n: int = 20):
        texts = self._get_full_texts()
        if not texts:
            return None

        all_tokens = []
        for text in texts:
            all_tokens.extend(preprocess(text).split())

        freq = Counter(all_tokens).most_common(top_n)
        if not freq:
            return None

        terms, counts = zip(*freq)
        df = pd.DataFrame({"Term": list(terms)[::-1], "Frequency": list(counts)[::-1]})

        fig = px.bar(
            df, x="Frequency", y="Term",
            orientation="h",
            title=f"🔤 Top {top_n} Frequent Legal Terms in Similar Cases",
            color="Frequency",
            color_continuous_scale="Oranges",
        )
        fig.update_layout(
            plot_bgcolor="white",
            coloraxis_showscale=False,
            yaxis_title="",
            title_font_size=16,
            height=500,
        )
        return fig

    # ─────────────────────────────────────────────────────────
    # 3. WORD CLOUD (matplotlib figure)
    # ─────────────────────────────────────────────────────────
    def word_cloud(self):
        texts = self._get_full_texts()
        combined = " ".join(preprocess(t) for t in texts)
        if len(combined.strip()) < 20:
            return None

        wc = WordCloud(
            width=900, height=450,
            background_color="white",
            colormap="viridis",
            max_words=120,
            collocations=False,
        ).generate(combined)

        fig, ax = plt.subplots(figsize=(11, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("☁️ Word Cloud of Similar Cases", fontsize=15, pad=12)
        plt.tight_layout()
        return fig

    # ─────────────────────────────────────────────────────────
    # 4. SCORE DISTRIBUTION (Plotly box plot)
    # ─────────────────────────────────────────────────────────
    def score_distribution(self):
        if not self.results:
            return None

        data = []
        for method, key in [
            ("Hybrid", "hybrid_score"),
            ("Semantic", "semantic_score"),
            ("TF-IDF", "tfidf_score"),
            ("Entity", "entity_score"),
        ]:
            for r in self.results:
                data.append({"Method": method, "Score": r.get(key, 0)})

        df = pd.DataFrame(data)
        fig = px.box(
            df, x="Method", y="Score",
            title="📊 Similarity Score Distribution by Method",
            color="Method",
            points="all",
        )
        fig.update_layout(
            plot_bgcolor="white",
            showlegend=False,
            title_font_size=16,
            yaxis_range=[0, 1],
        )
        return fig

    # ─────────────────────────────────────────────────────────
    # 5. METHOD COMPARISON TABLE
    # ─────────────────────────────────────────────────────────
    def method_comparison_table(self) -> pd.DataFrame:
        if not self.results:
            return pd.DataFrame()

        rows = []
        for r in self.results:
            rows.append({
                "Rank":               r.get("rank", "–"),
                "Case Title":         (r.get("case_title", "Unknown") or "")[:45],
                "Hybrid Score":       r.get("hybrid_score", 0),
                "Semantic Score":     r.get("semantic_score", 0),
                "TF-IDF Score":       r.get("tfidf_score", 0),
                "Entity Score":       r.get("entity_score", 0),
                "Confidence":         r.get("confidence", "–"),
            })
        return pd.DataFrame(rows)

    # ─────────────────────────────────────────────────────────
    # 6. CASE TYPE PIE CHART (Plotly)
    # ─────────────────────────────────────────────────────────
    def case_type_pie(self):
        types = [r.get("case_type", "Unknown") for r in self.results if r.get("case_type")]
        if not types:
            return None

        type_counts = Counter(types)
        fig = px.pie(
            values=list(type_counts.values()),
            names=list(type_counts.keys()),
            title="⚖️ Case Type Distribution in Results",
            color_discrete_sequence=px.colors.sequential.Blues_r,
            hole=0.3,
        )
        fig.update_layout(title_font_size=16)
        return fig
