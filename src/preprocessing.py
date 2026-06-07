"""
preprocessing.py
================
Handles all data loading, cleaning, merging, and exploratory data analysis (EDA)
for the Movie Recommendation System.

Author  : MovieRec Project
Course  : Machine Learning / Data Science
Dataset : Synthetic MovieLens-style data (50 movies, 300 users, ~5600 ratings)
"""

import pandas as pd
import numpy as np
import os


# ─── Path helpers ─────────────────────────────────────────────────────────────

def _data_path(filename: str) -> str:
    """Return the absolute path to a file inside the /data directory."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "data", filename)


# ─── 1. Data Loading ──────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the raw movies and ratings CSV files.

    Returns
    -------
    movies  : DataFrame  [movieId, title, genres]
    ratings : DataFrame  [userId, movieId, rating, timestamp]
    """
    movies_path  = _data_path("movies.csv")
    ratings_path = _data_path("ratings.csv")

    if not os.path.exists(movies_path):
        raise FileNotFoundError(f"movies.csv not found at: {movies_path}")
    if not os.path.exists(ratings_path):
        raise FileNotFoundError(f"ratings.csv not found at: {ratings_path}")

    movies  = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    print(f"[load_data] Loaded {len(movies)} movies and {len(ratings)} ratings.")
    return movies, ratings


# ─── 2. Data Cleaning ─────────────────────────────────────────────────────────

def clean_data(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform basic data cleaning:
      - Drop duplicate rows
      - Drop rows with NaN in critical columns
      - Validate rating range [1–5]
      - Ensure correct data types

    Parameters
    ----------
    movies  : raw movies DataFrame
    ratings : raw ratings DataFrame

    Returns
    -------
    Cleaned (movies, ratings) DataFrames.
    """
    # --- Movies ---
    initial_movie_count = len(movies)
    movies = movies.drop_duplicates(subset=["movieId"])
    movies = movies.dropna(subset=["movieId", "title"])
    movies["title"]   = movies["title"].str.strip()
    movies["movieId"] = movies["movieId"].astype(int)

    # --- Ratings ---
    initial_rating_count = len(ratings)
    ratings = ratings.drop_duplicates()
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
    ratings["userId"]  = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"]  = ratings["rating"].astype(float)

    # Clip ratings to valid range
    out_of_range = ((ratings["rating"] < 1) | (ratings["rating"] > 5)).sum()
    ratings = ratings[ratings["rating"].between(1, 5)]

    print(
        f"[clean_data] Movies: {initial_movie_count} → {len(movies)} "
        f"(dropped {initial_movie_count - len(movies)})"
    )
    print(
        f"[clean_data] Ratings: {initial_rating_count} → {len(ratings)} "
        f"(dropped {initial_rating_count - len(ratings)}, out-of-range: {out_of_range})"
    )
    return movies, ratings


# ─── 3. Merging ───────────────────────────────────────────────────────────────

def merge_data(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge movies and ratings into a single DataFrame on movieId.

    Columns in result:
        userId, movieId, rating, timestamp, title, genres

    Parameters
    ----------
    movies  : cleaned movies DataFrame
    ratings : cleaned ratings DataFrame

    Returns
    -------
    merged : DataFrame with all columns combined.
    """
    merged = pd.merge(ratings, movies, on="movieId", how="inner")
    print(
        f"[merge_data] Merged dataset: {merged.shape[0]} rows × {merged.shape[1]} cols"
    )
    return merged


# ─── 4. Exploratory Data Analysis (EDA) ──────────────────────────────────────

def run_eda(merged: pd.DataFrame) -> dict:
    """
    Perform exploratory data analysis and print a summary report.

    Returns a dictionary of computed statistics for downstream use
    (e.g. visualizations, report generation).

    Parameters
    ----------
    merged : the merged movies + ratings DataFrame

    Returns
    -------
    stats : dict with keys:
        shape, dtypes, missing_values, rating_stats,
        top_rated_movies, most_rated_movies, ratings_per_user
    """
    print("\n" + "═" * 60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("═" * 60)

    # Shape
    print(f"\n📐 Dataset shape : {merged.shape[0]:,} rows × {merged.shape[1]} columns")

    # Data types
    print("\n📋 Data types:")
    for col, dtype in merged.dtypes.items():
        print(f"   {col:<15} {dtype}")

    # Missing values
    missing = merged.isnull().sum()
    missing_pct = (missing / len(merged) * 100).round(2)
    print("\n❓ Missing values:")
    for col in merged.columns:
        if missing[col] > 0:
            print(f"   {col:<15} {missing[col]:>5} ({missing_pct[col]}%)")
        else:
            print(f"   {col:<15}     0 (0.00%)")

    # Rating statistics
    rating_stats = merged["rating"].describe()
    print("\n⭐ Rating statistics:")
    print(f"   Count  : {rating_stats['count']:>8,.0f}")
    print(f"   Mean   : {rating_stats['mean']:>8.4f}")
    print(f"   Std    : {rating_stats['std']:>8.4f}")
    print(f"   Min    : {rating_stats['min']:>8.1f}")
    print(f"   25th % : {rating_stats['25%']:>8.1f}")
    print(f"   Median : {rating_stats['50%']:>8.1f}")
    print(f"   75th % : {rating_stats['75%']:>8.1f}")
    print(f"   Max    : {rating_stats['max']:>8.1f}")

    # Top-rated movies (min 10 ratings)
    movie_stats = (
        merged.groupby("title")["rating"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "avg_rating", "count": "num_ratings"})
    )
    top_rated = (
        movie_stats[movie_stats["num_ratings"] >= 10]
        .sort_values("avg_rating", ascending=False)
        .head(10)
    )
    print("\n🏆 Top-10 highest-rated movies (≥10 ratings):")
    for i, (title, row) in enumerate(top_rated.iterrows(), 1):
        print(f"   {i:>2}. {title:<35} avg={row['avg_rating']:.2f}  n={row['num_ratings']}")

    # Most-rated movies
    most_rated = movie_stats.sort_values("num_ratings", ascending=False).head(10)
    print("\n📊 Top-10 most-rated movies:")
    for i, (title, row) in enumerate(most_rated.iterrows(), 1):
        print(f"   {i:>2}. {title:<35} n={row['num_ratings']}  avg={row['avg_rating']:.2f}")

    # Ratings per user
    ratings_per_user = merged.groupby("userId")["rating"].count().describe()
    print("\n👤 Ratings per user:")
    print(f"   Mean   : {ratings_per_user['mean']:.1f}")
    print(f"   Median : {ratings_per_user['50%']:.1f}")
    print(f"   Min    : {ratings_per_user['min']:.0f}")
    print(f"   Max    : {ratings_per_user['max']:.0f}")

    print("═" * 60 + "\n")

    return {
        "shape":             merged.shape,
        "dtypes":            merged.dtypes,
        "missing_values":    missing,
        "rating_stats":      rating_stats,
        "top_rated_movies":  top_rated,
        "most_rated_movies": most_rated,
        "ratings_per_user":  merged.groupby("userId")["rating"].count(),
    }


# ─── 5. User-Movie Matrix ─────────────────────────────────────────────────────

def build_movie_matrix(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Build a User × Movie pivot table of ratings.

    Rows    → userId
    Columns → movie title
    Values  → rating (NaN where user has not rated that movie)

    Parameters
    ----------
    merged : the merged DataFrame

    Returns
    -------
    movie_matrix : DataFrame of shape (n_users, n_movies)
    """
    movie_matrix = merged.pivot_table(
        index="userId",
        columns="title",
        values="rating",
    )
    print(
        f"[build_movie_matrix] Matrix shape: "
        f"{movie_matrix.shape[0]} users × {movie_matrix.shape[1]} movies"
    )
    sparsity = movie_matrix.isnull().sum().sum() / movie_matrix.size * 100
    print(f"[build_movie_matrix] Matrix sparsity: {sparsity:.1f}% empty cells")
    return movie_matrix


# ─── 6. Convenience: full pipeline in one call ────────────────────────────────

def full_pipeline(verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Run the complete preprocessing pipeline and return:
        (movie_matrix, merged_df, eda_stats)

    Parameters
    ----------
    verbose : if True, print EDA report to stdout

    Returns
    -------
    movie_matrix : User × Movie pivot table
    merged       : merged ratings + movie info DataFrame
    stats        : dict of EDA statistics
    """
    movies, ratings   = load_data()
    movies, ratings   = clean_data(movies, ratings)
    merged            = merge_data(movies, ratings)
    stats             = run_eda(merged) if verbose else {}
    movie_matrix      = build_movie_matrix(merged)
    return movie_matrix, merged, stats


# ─── Standalone test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    movie_matrix, merged, stats = full_pipeline()
    print("\nSample of the User-Movie matrix (first 5 users, first 6 movies):")
    print(movie_matrix.iloc[:5, :6].to_string())
