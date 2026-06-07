"""
visualization.py
================
All data visualizations for the Movie Recommendation System.

Generates the following professional charts using Matplotlib and Seaborn:

  1. Ratings Distribution       – histogram + KDE of all ratings
  2. Top-Rated Movies           – horizontal bar chart (avg rating)
  3. Most-Rated Movies          – horizontal bar chart (rating count)
  4. Ratings per User           – distribution of how many films each user rated
  5. Correlation Heatmap        – sample Movie × Movie correlation matrix
  6. Rating Trends by Genre     – average rating broken down by genre tag

Design principles
-----------------
  • Dark background (#0d1117) for a cinematic feel
  • Amber / gold accent palette for bars and lines
  • Tight layouts, minimal spines, high-dpi output
  • All charts saved to outputs/ and also returned for inline display

Author  : MovieRec Project
Course  : Machine Learning / Data Science
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend — safe for all environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ─── Style constants ──────────────────────────────────────────────────────────
BG       = "#0d1117"       # chart background
SURFACE  = "#161b22"       # axes background
ACCENT   = "#f0a500"       # primary accent (amber)
ACCENT2  = "#e05c5c"       # secondary accent (coral-red)
TEXT     = "#e6edf3"       # main text
SUBTEXT  = "#8b949e"       # secondary text
GRID     = "#21262d"       # grid lines
PALETTE  = ["#f0a500", "#e05c5c", "#58a6ff", "#3fb950",
            "#bc8cff", "#ff7b72", "#79c0ff", "#56d364",
            "#d2a8ff", "#ffa657"]

_OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"
)
os.makedirs(_OUTPUT_DIR, exist_ok=True)


def _apply_base_style(fig: plt.Figure, ax: plt.Axes) -> None:
    """Apply the dark cinematic base style to a figure/axes pair."""
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT, labelsize=10)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(color=GRID, linewidth=0.6, linestyle="--", alpha=0.7)


def _save(filename: str, fig: plt.Figure) -> str:
    """Save figure to outputs/ and return the full path."""
    path = os.path.join(_OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"[viz] Saved → {path}")
    return path


# ─── 1. Ratings Distribution ─────────────────────────────────────────────────

def plot_ratings_distribution(merged: pd.DataFrame) -> str:
    """
    Histogram + KDE of all ratings in the dataset.

    Shows the distribution shape (skewed left → users tend to give high
    ratings, a known bias in movie rating datasets).
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    _apply_base_style(fig, ax)

    # Histogram
    ax.hist(
        merged["rating"],
        bins=[0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75, 5.25],
        color=ACCENT, edgecolor=BG, linewidth=1.5, alpha=0.85,
        label="Count"
    )

    # Overlay KDE
    from scipy.stats import gaussian_kde
    kde_x = np.linspace(0.8, 5.2, 300)
    kde   = gaussian_kde(merged["rating"], bw_method=0.25)
    ax2   = ax.twinx()
    ax2.set_facecolor(SURFACE)
    ax2.plot(kde_x, kde(kde_x), color=ACCENT2, linewidth=2.5, label="Density")
    ax2.tick_params(colors=TEXT, labelsize=9)
    ax2.yaxis.label.set_color(SUBTEXT)
    ax2.set_ylabel("Density", color=SUBTEXT, fontsize=10)
    for spine in ax2.spines.values():
        spine.set_edgecolor(GRID)

    # Annotations
    mean_r = merged["rating"].mean()
    ax.axvline(mean_r, color=ACCENT2, linestyle="--", linewidth=1.8, alpha=0.9)
    ax.text(mean_r + 0.08, ax.get_ylim()[1] * 0.88,
            f"Mean = {mean_r:.2f}", color=ACCENT2, fontsize=10, fontweight="bold")

    ax.set_xlabel("Star Rating", fontsize=12)
    ax.set_ylabel("Number of Ratings", fontsize=12)
    ax.set_title("⭐  Distribution of Movie Ratings", fontsize=14, fontweight="bold", pad=14)
    ax.set_xticks([1, 2, 3, 4, 5])

    # Legend
    handles = [
        matplotlib.patches.Patch(color=ACCENT, label="Count"),
        matplotlib.lines.Line2D([0], [0], color=ACCENT2, linewidth=2, label="Density"),
    ]
    ax.legend(handles=handles, facecolor=SURFACE, edgecolor=GRID,
              labelcolor=TEXT, fontsize=9)

    return _save("01_ratings_distribution.png", fig)


# ─── 2. Top-Rated Movies ─────────────────────────────────────────────────────

def plot_top_rated_movies(merged: pd.DataFrame, min_ratings: int = 20) -> str:
    """
    Horizontal bar chart of the 10 highest-average-rated movies
    (filtered to movies with ≥ min_ratings).
    """
    movie_stats = (
        merged.groupby("title")["rating"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "avg_rating", "count": "num_ratings"})
    )
    top = (
        movie_stats[movie_stats["num_ratings"] >= min_ratings]
        .sort_values("avg_rating", ascending=True)
        .tail(10)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    _apply_base_style(fig, ax)

    bars = ax.barh(top.index, top["avg_rating"],
                   color=PALETTE[:len(top)], edgecolor=BG, height=0.65)

    # Value labels
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{w:.2f}", va="center", ha="left",
                color=TEXT, fontsize=9, fontweight="bold")

    ax.set_xlim(0, 5.5)
    ax.set_xlabel("Average Rating (★)", fontsize=11)
    ax.set_title("🏆  Top-10 Highest-Rated Movies", fontsize=14, fontweight="bold", pad=14)
    ax.tick_params(axis="y", labelsize=9)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    return _save("02_top_rated_movies.png", fig)


# ─── 3. Most-Rated Movies ────────────────────────────────────────────────────

def plot_most_rated_movies(merged: pd.DataFrame) -> str:
    """
    Horizontal bar chart of the 10 most-frequently-rated movies.
    """
    rating_counts = (
        merged.groupby("title")["rating"]
        .count()
        .sort_values(ascending=True)
        .tail(10)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    _apply_base_style(fig, ax)

    bars = ax.barh(rating_counts.index, rating_counts.values,
                   color=ACCENT, edgecolor=BG, height=0.65, alpha=0.9)

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{int(w)}", va="center", ha="left",
                color=TEXT, fontsize=9, fontweight="bold")

    ax.set_xlabel("Number of Ratings", fontsize=11)
    ax.set_title("📊  Top-10 Most-Rated Movies", fontsize=14, fontweight="bold", pad=14)
    ax.tick_params(axis="y", labelsize=9)

    return _save("03_most_rated_movies.png", fig)


# ─── 4. Ratings per User ─────────────────────────────────────────────────────

def plot_ratings_per_user(merged: pd.DataFrame) -> str:
    """
    Histogram showing how many movies each user has rated.
    Reveals whether the dataset has power users or a flat distribution.
    """
    per_user = merged.groupby("userId")["rating"].count()

    fig, ax = plt.subplots(figsize=(9, 5))
    _apply_base_style(fig, ax)

    ax.hist(per_user, bins=20, color=ACCENT2, edgecolor=BG,
            linewidth=1.2, alpha=0.88)

    ax.axvline(per_user.mean(), color=ACCENT, linestyle="--",
               linewidth=1.8, label=f"Mean = {per_user.mean():.1f}")
    ax.axvline(per_user.median(), color="#58a6ff", linestyle=":",
               linewidth=1.8, label=f"Median = {per_user.median():.1f}")

    ax.set_xlabel("Number of Movies Rated", fontsize=11)
    ax.set_ylabel("Number of Users", fontsize=11)
    ax.set_title("👤  Ratings per User Distribution", fontsize=14,
                 fontweight="bold", pad=14)

    ax.legend(facecolor=SURFACE, edgecolor=GRID, labelcolor=TEXT, fontsize=10)

    return _save("04_ratings_per_user.png", fig)


# ─── 5. Correlation Heatmap ──────────────────────────────────────────────────

def plot_correlation_heatmap(movie_matrix: pd.DataFrame, n_movies: int = 20) -> str:
    """
    Heatmap of the Pearson correlation matrix for a sample of movies.

    Selecting the n_movies most-rated movies keeps the chart readable.

    Parameters
    ----------
    movie_matrix : User × Movie pivot table
    n_movies     : number of movies to include (default 20)
    """
    # Select the most-rated movies for readability
    rated_counts  = movie_matrix.notna().sum()
    top_movies    = rated_counts.nlargest(n_movies).index
    sub_matrix    = movie_matrix[top_movies]
    corr          = sub_matrix.corr(method="pearson", min_periods=5)

    fig, ax = plt.subplots(figsize=(13, 11))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(SURFACE)

    cmap = sns.diverging_palette(220, 20, as_cmap=True)   # blue → red
    sns.heatmap(
        corr,
        ax=ax,
        cmap=cmap,
        center=0,
        vmin=-1, vmax=1,
        annot=True, fmt=".2f",
        annot_kws={"size": 6, "color": TEXT},
        linewidths=0.4, linecolor=BG,
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
    )

    ax.set_title(
        f"🔗  Movie–Movie Correlation Matrix (top {n_movies} most-rated)",
        fontsize=13, fontweight="bold", color=TEXT, pad=16
    )
    ax.tick_params(axis="both", colors=TEXT, labelsize=7)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_color(TEXT)
    cbar.ax.tick_params(colors=TEXT)

    return _save("05_correlation_heatmap.png", fig)


# ─── 6. Rating Trends by Genre ───────────────────────────────────────────────

def plot_genre_ratings(merged: pd.DataFrame) -> str:
    """
    Box-plot (or violin) of rating distributions split by primary genre.

    Each movie's genre string (e.g. "Action|Sci-Fi") is split; the movie is
    assigned its first listed genre for simplicity.
    """
    # Explode genres → one row per movie-genre pair, then merge back
    movies_genres = merged[["title", "genres"]].drop_duplicates("title").copy()
    movies_genres["primary_genre"] = movies_genres["genres"].str.split("|").str[0]
    genre_merged  = merged.merge(movies_genres[["title", "primary_genre"]], on="title")

    genre_counts = genre_merged["primary_genre"].value_counts()
    top_genres   = genre_counts.head(8).index.tolist()
    plot_df      = genre_merged[genre_merged["primary_genre"].isin(top_genres)]

    order = (
        plot_df.groupby("primary_genre")["rating"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    _apply_base_style(fig, ax)

    sns.violinplot(
        data=plot_df,
        x="primary_genre",
        y="rating",
        order=order,
        palette=PALETTE,
        inner="quartile",
        ax=ax,
        linewidth=1.2,
    )

    ax.set_xlabel("Primary Genre", fontsize=11)
    ax.set_ylabel("Rating (★)", fontsize=11)
    ax.set_title("🎭  Rating Distributions by Genre", fontsize=14,
                 fontweight="bold", pad=14)
    ax.set_ylim(0.5, 5.5)
    ax.tick_params(axis="x", labelsize=9, colors=TEXT)

    return _save("06_genre_rating_trends.png", fig)


# ─── 7. Recommendation correlation bar chart ─────────────────────────────────

def plot_recommendations(movie_name: str, recs: pd.DataFrame) -> str:
    """
    Horizontal bar chart of correlation scores for a set of recommendations.

    Parameters
    ----------
    movie_name : the seed movie title
    recs       : DataFrame returned by recommender.recommend_movies()
    """
    if recs.empty:
        print("[viz] No recommendations to plot.")
        return ""

    df = recs.sort_values("correlation", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(5, len(df) * 0.55 + 1)))
    _apply_base_style(fig, ax)

    colors = [PALETTE[i % len(PALETTE)] for i in range(len(df))]
    bars   = ax.barh(df["title"], df["correlation"],
                     color=colors, edgecolor=BG, height=0.65)

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.004, bar.get_y() + bar.get_height() / 2,
                f"{w:.4f}", va="center", ha="left",
                color=TEXT, fontsize=9)

    ax.set_xlim(0, min(1.05, df["correlation"].max() + 0.1))
    ax.set_xlabel("Pearson Correlation (r)", fontsize=11)
    ax.set_title(
        f"Movies Most Similar to: {movie_name}",
        fontsize=13, fontweight="bold", pad=14
    )
    ax.tick_params(axis="y", labelsize=9)

    safe_name = movie_name.replace(" ", "_").replace(":", "").replace("/", "_")
    return _save(f"07_recommendations_{safe_name}.png", fig)


# ─── 8. Generate all static charts ───────────────────────────────────────────

def generate_all_charts(
    merged: pd.DataFrame,
    movie_matrix: pd.DataFrame,
) -> list[str]:
    """
    Convenience function: run all static visualizations and return a list
    of saved file paths.

    Parameters
    ----------
    merged       : merged movies + ratings DataFrame
    movie_matrix : User × Movie pivot table

    Returns
    -------
    paths : list of absolute file paths to saved PNG files
    """
    print("\n[viz] Generating all charts …")
    paths = [
        plot_ratings_distribution(merged),
        plot_top_rated_movies(merged),
        plot_most_rated_movies(merged),
        plot_ratings_per_user(merged),
        plot_correlation_heatmap(movie_matrix),
        plot_genre_ratings(merged),
    ]
    print(f"[viz] Done — {len(paths)} charts saved to outputs/\n")
    return paths


# ─── Standalone test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocessing import full_pipeline
    from recommender   import recommend_movies

    movie_matrix, merged, _ = full_pipeline(verbose=False)
    paths = generate_all_charts(merged, movie_matrix)

    # Also generate a recommendation chart
    recs = recommend_movies("Avatar", movie_matrix, merged, min_ratings=15)
    plot_recommendations("Avatar", recs)
