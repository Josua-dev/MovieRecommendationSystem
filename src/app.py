"""
app.py  —  Streamlit UI for the Movie Recommendation System
============================================================

Run with:
    streamlit run src/app.py

Features
--------
  • Movie search box with live filtering
  • Adjustable minimum-ratings threshold slider
  • Recommend button → top-10 similar movies table
  • Interactive Plotly correlation bar chart
  • EDA tab with 6 pre-generated charts
  • About tab with algorithm explanation

Author  : MovieRec Project
Course  : Machine Learning / Data Science
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from preprocessing  import full_pipeline
from recommender    import recommend_movies, search_movies, print_recommendations
from visualization  import (
    generate_all_charts,
    plot_recommendations,
    plot_ratings_distribution,
    plot_top_rated_movies,
    plot_most_rated_movies,
    plot_ratings_per_user,
    plot_correlation_heatmap,
    plot_genre_ratings,
)

# ─── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title  = "🎬 MovieRec — Correlation-Based Recommender",
    page_icon   = "🎬",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #0d1117; }
  [data-testid="stSidebar"]          { background: #161b22; border-right: 1px solid #21262d; }
  h1, h2, h3, h4 { color: #f0a500 !important; }
  .stDataFrame thead th { background-color: #161b22 !important; color: #f0a500 !important; }
  .metric-card {
      background: #161b22;
      border: 1px solid #21262d;
      border-radius: 10px;
      padding: 1rem 1.5rem;
      text-align: center;
  }
  .metric-value { font-size: 2rem; font-weight: 700; color: #f0a500; }
  .metric-label { font-size: 0.85rem; color: #8b949e; margin-top: 0.2rem; }
  .rec-badge {
      display: inline-block;
      background: #f0a500;
      color: #0d1117;
      font-weight: 700;
      border-radius: 4px;
      padding: 2px 8px;
      font-size: 0.8rem;
  }
</style>
""", unsafe_allow_html=True)


# ─── Load data (cached) ───────────────────────────────────────────────────────

@st.cache_resource(show_spinner="⚙️  Loading and preprocessing data …")
def load_all():
    movie_matrix, merged, stats = full_pipeline(verbose=False)
    return movie_matrix, merged, stats


movie_matrix, merged, stats = load_all()
all_titles = sorted(movie_matrix.columns.tolist())


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/clapperboard.png",
        width=70,
    )
    st.markdown("## 🎬 MovieRec")
    st.markdown(
        "<small style='color:#8b949e'>Correlation-Based Collaborative Filtering</small>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("### ⚙️ Settings")
    min_ratings = st.slider(
        "Min. Ratings Threshold",
        min_value=5,
        max_value=80,
        value=20,
        step=5,
        help=(
            "Only recommend movies that have been rated by at least this many "
            "users.  A higher threshold means more reliable correlations but "
            "fewer results."
        ),
    )
    top_n = st.slider(
        "Number of Recommendations",
        min_value=3,
        max_value=20,
        value=10,
        step=1,
    )

    st.divider()
    st.markdown(
        "<small style='color:#8b949e'>"
        "**Dataset:**<br>"
        f"• {len(all_titles)} movies<br>"
        f"• {merged['userId'].nunique()} users<br>"
        f"• {len(merged):,} ratings<br>"
        f"• Avg rating: {merged['rating'].mean():.2f}★"
        "</small>",
        unsafe_allow_html=True,
    )


# ─── Header ──────────────────────────────────────────────────────────────────

st.markdown(
    "<h1 style='text-align:center;font-size:2.4rem;letter-spacing:2px'>"
    "🎬 MOVIEREC</h1>"
    "<p style='text-align:center;color:#8b949e;margin-top:-10px'>"
    "Pearson Correlation · Item-Based Collaborative Filtering</p>",
    unsafe_allow_html=True,
)
st.divider()

# ─── Dataset metrics row ─────────────────────────────────────────────────────

m1, m2, m3, m4 = st.columns(4)
def metric_card(col, label, value):
    col.markdown(
        f"<div class='metric-card'>"
        f"<div class='metric-value'>{value}</div>"
        f"<div class='metric-label'>{label}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

metric_card(m1, "Movies",          len(all_titles))
metric_card(m2, "Users",           merged["userId"].nunique())
metric_card(m3, "Total Ratings",   f"{len(merged):,}")
metric_card(m4, "Avg Rating",      f"{merged['rating'].mean():.2f}★")

st.markdown("<br>", unsafe_allow_html=True)

# ─── Main tabs ───────────────────────────────────────────────────────────────

tab_rec, tab_eda, tab_about = st.tabs([
    "🔍 Recommendations",
    "📊 Explore Data",
    "📖 About",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Recommendations
# ══════════════════════════════════════════════════════════════════════════════
with tab_rec:
    st.markdown("### 🔍 Find Similar Movies")

    col_search, col_btn = st.columns([4, 1])

    with col_search:
        selected_movie = st.selectbox(
            "Choose or type a movie title:",
            options=[""] + all_titles,
            index=0,
            placeholder="Search movies …",
        )

    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        go_btn = st.button("✨ Recommend", use_container_width=True, type="primary")

    # ── Results ───────────────────────────────────────────────────────────────
    if go_btn or selected_movie:
        if not selected_movie:
            st.warning("Please select a movie first.")
        else:
            with st.spinner(f"Computing correlations for **{selected_movie}** …"):
                try:
                    recs = recommend_movies(
                        selected_movie, movie_matrix, merged,
                        min_ratings=min_ratings, top_n=top_n
                    )
                except ValueError as e:
                    st.error(str(e))
                    recs = pd.DataFrame()

            if not recs.empty:
                st.success(
                    f"Found **{len(recs)}** movies similar to **{selected_movie}** "
                    f"(min. {min_ratings} ratings filter applied)"
                )

                # ── Plotly bar chart ─────────────────────────────────────────
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=recs["correlation"],
                    y=recs["title"],
                    orientation="h",
                    marker=dict(
                        color=recs["correlation"],
                        colorscale=[[0, "#e05c5c"], [0.5, "#f0a500"], [1, "#3fb950"]],
                        showscale=True,
                        colorbar=dict(title="Pearson r", tickfont=dict(color="#e6edf3")),
                    ),
                    text=recs["correlation"].apply(lambda x: f"{x:.4f}"),
                    textposition="outside",
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Correlation: %{x:.4f}<br>"
                        "<extra></extra>"
                    ),
                ))
                fig.update_layout(
                    paper_bgcolor="#0d1117",
                    plot_bgcolor="#161b22",
                    font=dict(color="#e6edf3"),
                    xaxis=dict(
                        title="Pearson Correlation (r)",
                        gridcolor="#21262d",
                        range=[0, min(1.05, recs["correlation"].max() + 0.08)],
                    ),
                    yaxis=dict(
                        categoryorder="total ascending",
                        tickfont=dict(size=12),
                    ),
                    title=dict(
                        text=f"Movies Most Similar to: {selected_movie}",
                        font=dict(size=16, color="#f0a500"),
                        x=0.5,
                    ),
                    height=max(380, len(recs) * 42 + 120),
                    margin=dict(l=10, r=10, t=60, b=40),
                )
                st.plotly_chart(fig, use_container_width=True)

                # ── Table ────────────────────────────────────────────────────
                st.markdown("#### 📋 Detailed Results")
                display_df = recs[["title", "correlation", "num_ratings", "avg_rating"]].copy()
                display_df.index = range(1, len(display_df) + 1)
                display_df.columns = ["Movie Title", "Correlation (r)", "# Ratings", "Avg ★"]
                st.dataframe(
                    display_df.style
                        .format({"Correlation (r)": "{:.4f}", "Avg ★": "{:.2f}"})
                        .background_gradient(
                            subset=["Correlation (r)"],
                            cmap="YlOrRd",
                        ),
                    use_container_width=True,
                    height=min(460, len(display_df) * 40 + 50),
                )

                # ── Seed movie stats ─────────────────────────────────────────
                with st.expander("ℹ️ Seed Movie Statistics"):
                    seed_stats = merged[merged["title"] == selected_movie]["rating"]
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric("Ratings Count",    len(seed_stats))
                    s2.metric("Average Rating",   f"{seed_stats.mean():.2f}★")
                    s3.metric("Rating Std Dev",   f"{seed_stats.std():.2f}")
                    s4.metric("Median Rating",    f"{seed_stats.median():.1f}★")

                    genre_row = merged[merged["title"] == selected_movie]["genres"].iloc[0]
                    st.markdown(f"**Genres:** `{genre_row}`")

            else:
                st.warning(
                    f"No recommendations found for **{selected_movie}** with the current "
                    f"min. ratings threshold of {min_ratings}.  "
                    f"Try lowering the threshold in the sidebar."
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — EDA
# ══════════════════════════════════════════════════════════════════════════════
with tab_eda:
    st.markdown("### 📊 Exploratory Data Analysis")

    eda_option = st.selectbox(
        "Choose a chart:",
        [
            "Ratings Distribution",
            "Top-Rated Movies",
            "Most-Rated Movies",
            "Ratings per User",
            "Correlation Heatmap",
            "Genre Rating Trends",
        ],
    )

    with st.spinner("Generating chart …"):
        if eda_option == "Ratings Distribution":
            path = plot_ratings_distribution(merged)
            st.image(path, use_column_width=True)
            st.caption(
                "The distribution of all ratings in the dataset.  The amber "
                "bars show how many users gave each star value; the coral line "
                "is a kernel density estimate (KDE).  The dashed line marks the "
                "mean rating."
            )

        elif eda_option == "Top-Rated Movies":
            path = plot_top_rated_movies(merged, min_ratings=min_ratings)
            st.image(path, use_column_width=True)
            st.caption(
                f"The 10 movies with the highest average star rating "
                f"(filtered to ≥ {min_ratings} ratings to avoid small-sample bias)."
            )

        elif eda_option == "Most-Rated Movies":
            path = plot_most_rated_movies(merged)
            st.image(path, use_column_width=True)
            st.caption(
                "The 10 movies with the highest number of ratings in the "
                "dataset.  Popular movies naturally appear here and also tend to "
                "produce the most reliable correlation estimates."
            )

        elif eda_option == "Ratings per User":
            path = plot_ratings_per_user(merged)
            st.image(path, use_column_width=True)
            st.caption(
                "How many movies each user in the dataset has rated.  "
                "Users who rate many movies contribute more to the correlation "
                "matrix — they are the 'connective tissue' of the system."
            )

        elif eda_option == "Correlation Heatmap":
            path = plot_correlation_heatmap(movie_matrix, n_movies=20)
            st.image(path, use_column_width=True)
            st.caption(
                "Pearson correlation matrix for the 20 most-rated movies.  "
                "Red cells indicate strong positive correlation (users who "
                "liked movie A tend to like movie B); blue cells indicate "
                "negative correlation; white/pale cells indicate no relationship."
            )

        elif eda_option == "Genre Rating Trends":
            path = plot_genre_ratings(merged)
            st.image(path, use_column_width=True)
            st.caption(
                "Violin plots showing the distribution of ratings for each "
                "primary genre.  The white dotted lines inside each violin "
                "show the 25th, 50th (median), and 75th percentiles."
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — About
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("### 📖 About This System")

    st.markdown("""
**MovieRec** is a teaching-focused implementation of *item-based collaborative
filtering* using the **Pearson Correlation Coefficient** to measure similarity
between movies.

---
#### 🔬 Algorithm

| Step | Description |
|------|-------------|
| 1 | Build a **User × Movie** matrix where each cell contains a user's rating (NaN if not rated) |
| 2 | Compute **Pearson r** between the seed movie's rating vector and every other movie's vector |
| 3 | Filter results to movies with ≥ *k* ratings (reduces noise from small samples) |
| 4 | Sort by correlation and return the top-N results |

#### 📐 Pearson Correlation Formula

$$
r = \\frac{\\sum_{i}(x_i - \\bar{x})(y_i - \\bar{y})}
         {\\sqrt{\\sum_i(x_i-\\bar{x})^2}\\cdot\\sqrt{\\sum_i(y_i-\\bar{y})^2}}
$$

Where $x_i$ and $y_i$ are the ratings user $i$ gave to movies X and Y respectively,
computed only over users who rated **both** movies.

---
#### ✅ Strengths

- Simple to implement and interpret
- No content (genre/metadata) required — purely from user behaviour
- Automatically discovers non-obvious similarities

#### ⚠️ Weaknesses

| Issue | Description |
|-------|-------------|
| **Cold-start problem** | New movies or new users have no ratings → no correlations possible |
| **Sparsity** | Most users rate a tiny fraction of all movies; many pairs share very few common raters |
| **Popularity bias** | Obscure films rarely meet the min-ratings threshold |
| **Scalability** | O(m² · n) computation grows quadratically with catalogue size |
| **Static model** | Must recompute when new ratings arrive |

---
#### 📦 Dataset

Synthetic MovieLens-style dataset generated for teaching purposes:

- **50 movies** across Action, Drama, Animation, Crime, Sci-Fi, and more
- **300 simulated users** with genre preference profiles
- **~5,600 ratings** (1–5 stars)

---
#### 🛠️ Tech Stack

`Python 3.12` · `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `plotly` · `streamlit`
    """)
