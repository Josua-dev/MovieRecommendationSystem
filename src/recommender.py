"""
recommender.py
==============
Core Correlation Matrix-Based Collaborative Filtering engine.

Algorithm Overview
------------------
This module implements *item-based collaborative filtering* using the
Pearson Correlation Coefficient.  The key idea:

  1. Represent every movie as a vector of user ratings.
  2. Measure the similarity between two movie vectors using Pearson r.
     (r = 1 → users who liked A also liked B; r = −1 → opposite tastes)
  3. To recommend movies similar to movie X, correlate X's rating vector
     against every other movie's rating vector, rank by r, and return the
     top-N titles.
  4. Apply a minimum-ratings filter to suppress unreliable correlations
     computed on only a handful of data points.

Pearson Correlation Formula
---------------------------
         Σ[(xi − x̄)(yi − ȳ)]
r = ─────────────────────────────────
     √[Σ(xi − x̄)²] · √[Σ(yi − ȳ)²]

Where:
  xi = rating of movie X by user i
  yi = rating of movie Y by user i
  x̄, ȳ = mean ratings (only over users who rated BOTH movies)

Author  : MovieRec Project
Course  : Machine Learning / Data Science
"""

import pandas as pd
import numpy as np
from typing import Optional


# ─── 1. Build the correlation matrix (optional pre-computation) ───────────────

def build_correlation_matrix(movie_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the full Movie × Movie Pearson correlation matrix.

    This is an O(m²·n) computation where m = #movies and n = #users.
    For large datasets, prefer the lazy on-demand approach in
    `recommend_movies()` which only computes one column at a time.

    Parameters
    ----------
    movie_matrix : DataFrame (users × movies) from preprocessing.build_movie_matrix

    Returns
    -------
    corr_matrix : symmetric DataFrame of shape (m, m), values in [−1, 1]
    """
    corr_matrix = movie_matrix.corr(method="pearson", min_periods=10)
    print(f"[build_correlation_matrix] Shape: {corr_matrix.shape}")
    return corr_matrix


# ─── 2. Count ratings per movie ───────────────────────────────────────────────

def get_ratings_count(merged: pd.DataFrame) -> pd.Series:
    """
    Return the number of ratings each movie has received.

    Parameters
    ----------
    merged : the merged movies + ratings DataFrame

    Returns
    -------
    Series indexed by movie title, values = number of ratings
    """
    return merged.groupby("title")["rating"].count()


# ─── 3. Core recommendation function ─────────────────────────────────────────

def recommend_movies(
    movie_name: str,
    movie_matrix: pd.DataFrame,
    merged: pd.DataFrame,
    min_ratings: int = 20,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Recommend movies most similar to *movie_name* using Pearson correlation.

    Parameters
    ----------
    movie_name   : title of the seed movie (must exist in movie_matrix columns)
    movie_matrix : User × Movie pivot table (from preprocessing)
    merged       : merged DataFrame (used for ratings-count filtering)
    min_ratings  : minimum number of ratings a candidate movie must have
                   before it can appear in the recommendations.  Movies with
                   fewer ratings produce less-reliable correlations.
    top_n        : number of recommendations to return

    Returns
    -------
    DataFrame with columns:
        title             – movie title
        correlation       – Pearson r with the seed movie  (0–1 rounded to 4 dp)
        num_ratings       – how many users rated this movie
        avg_rating        – average rating for this movie

    Raises
    ------
    ValueError  if movie_name is not found in the matrix.
    """
    # ── Validate input ────────────────────────────────────────────────────────
    if movie_name not in movie_matrix.columns:
        available = sorted(movie_matrix.columns.tolist())
        raise ValueError(
            f"Movie '{movie_name}' not found in the dataset.\n"
            f"Available titles (sample): {available[:10]} …"
        )

    # ── Step 1: Retrieve ratings vector for the seed movie ───────────────────
    seed_ratings = movie_matrix[movie_name]

    # ── Step 2: Compute Pearson correlation with every other movie ────────────
    #    pandas corrwith aligns on the index (userId), so only users who rated
    #    BOTH the seed movie and the candidate contribute to each correlation.
    similar_movies = movie_matrix.corrwith(seed_ratings, method="pearson")

    # ── Step 3: Clean results ─────────────────────────────────────────────────
    similar_movies = similar_movies.dropna()
    similar_movies = similar_movies.drop(labels=[movie_name], errors="ignore")
    similar_movies = similar_movies.rename("correlation")

    # ── Step 4: Attach ratings count & average rating ────────────────────────
    ratings_count = get_ratings_count(merged)
    avg_ratings   = merged.groupby("title")["rating"].mean().round(2)

    results = pd.DataFrame(similar_movies).join(
        ratings_count.rename("num_ratings"), how="left"
    ).join(
        avg_ratings.rename("avg_rating"), how="left"
    )

    # ── Step 5: Apply popularity filter ──────────────────────────────────────
    #    Rationale: a movie rated by only 3 users might show r = 1.0 purely
    #    by chance (all three happened to rate both movies the same way).
    #    Requiring a minimum number of ratings makes correlations statistically
    #    more trustworthy.
    results = results[results["num_ratings"] >= min_ratings]

    # ── Step 6: Sort by correlation and take top-N ────────────────────────────
    results = results.sort_values("correlation", ascending=False).head(top_n)
    results["correlation"] = results["correlation"].round(4)
    results = results.reset_index().rename(columns={"title": "title"})

    return results


# ─── 4. Pretty-print helper ───────────────────────────────────────────────────

def print_recommendations(movie_name: str, results: pd.DataFrame) -> None:
    """
    Print a formatted recommendation list to stdout.

    Parameters
    ----------
    movie_name : the seed movie name
    results    : DataFrame returned by recommend_movies()
    """
    if results.empty:
        print(f"\n⚠  No recommendations found for '{movie_name}'.")
        print("   Try lowering the min_ratings threshold.\n")
        return

    print(f"\n{'═' * 58}")
    print(f"  🎬  Movies Similar to: {movie_name}")
    print(f"{'═' * 58}")
    print(f"  {'#':<4} {'Title':<35} {'Corr':>6}  {'Ratings':>7}  {'Avg ★':>6}")
    print(f"  {'─'*4} {'─'*35} {'─'*6}  {'─'*7}  {'─'*6}")
    for rank, row in enumerate(results.itertuples(index=False), 1):
        print(
            f"  {rank:<4} {row.title:<35} {row.correlation:>6.4f}  "
            f"{int(row.num_ratings):>7}  {row.avg_rating:>6.2f}"
        )
    print(f"{'═' * 58}\n")


# ─── 5. Search / fuzzy title lookup ───────────────────────────────────────────

def search_movies(query: str, movie_matrix: pd.DataFrame) -> list[str]:
    """
    Return all movie titles that contain *query* (case-insensitive).

    Useful for building a search box in the UI.

    Parameters
    ----------
    query        : search string
    movie_matrix : User × Movie matrix

    Returns
    -------
    List of matching movie titles.
    """
    q = query.strip().lower()
    return [t for t in movie_matrix.columns if q in t.lower()]


# ─── 6. Evaluation helpers ────────────────────────────────────────────────────

def evaluate_coverage(
    movie_matrix: pd.DataFrame,
    merged: pd.DataFrame,
    min_ratings: int = 20,
    top_n: int = 10,
) -> dict:
    """
    Compute catalogue coverage: the fraction of movies for which the system
    can produce at least one recommendation.

    Parameters
    ----------
    movie_matrix : User × Movie matrix
    merged       : merged DataFrame
    min_ratings  : filter threshold
    top_n        : recommendations per query

    Returns
    -------
    dict with keys: total_movies, movies_with_recs, coverage_pct
    """
    total = len(movie_matrix.columns)
    with_recs = 0
    for title in movie_matrix.columns:
        try:
            recs = recommend_movies(title, movie_matrix, merged, min_ratings, top_n)
            if not recs.empty:
                with_recs += 1
        except ValueError:
            pass
    coverage = with_recs / total * 100
    print(f"[evaluate_coverage] Coverage: {with_recs}/{total} = {coverage:.1f}%")
    return {
        "total_movies":     total,
        "movies_with_recs": with_recs,
        "coverage_pct":     round(coverage, 2),
    }


# ─── Standalone test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocessing import full_pipeline

    movie_matrix, merged, _ = full_pipeline(verbose=False)

    for seed in ["Avatar", "The Dark Knight", "Toy Story", "The Godfather"]:
        try:
            recs = recommend_movies(seed, movie_matrix, merged, min_ratings=15, top_n=10)
            print_recommendations(seed, recs)
        except ValueError as e:
            print(e)
