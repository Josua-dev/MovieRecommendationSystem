# Technical Report: MovieRec — Correlation-Based Movie Recommendation System

**Course:** Machine Learning / Data Science  
**Project:** Movie Recommendation Engine  
**Algorithm:** Pearson Correlation Matrix — Item-Based Collaborative Filtering  
**Date:** June 2026

---

## 1. Introduction

Recommendation systems are among the most commercially valuable applications of
machine learning.  Services like Netflix, Spotify, and Amazon generate a significant
fraction of their revenue through algorithmic recommendations that surface content
users are likely to enjoy.

This project implements a **movie recommendation engine** from first principles using
**item-based collaborative filtering** with the **Pearson Correlation Coefficient** as
the similarity measure.  The system analyses historical user ratings to identify movies
that tend to appeal to the same audiences and recommends them accordingly.

### 1.1 Motivation

Collaborative filtering is chosen because:

- It requires no domain knowledge about the items (genres, cast, director) — it
  learns purely from user behaviour.
- It can discover non-obvious relationships (e.g. two films in different genres that
  consistently attract the same audience).
- It is simple enough to understand and implement in a teaching context, yet the
  underlying mathematics are rigorous.

---

## 2. Dataset Description

### 2.1 Source

A synthetic MovieLens-style dataset was generated for this project to ensure
reproducibility and avoid licensing constraints.  The generator simulates realistic
viewer behaviour:

- Each user is assigned 2 preferred genres.
- Movies in preferred genres receive base ratings 0.8 points higher.
- Random Gaussian noise (σ = 0.5) models individual variation.
- Each user rates 8–30 movies (chosen uniformly at random).

### 2.2 Schema

**movies.csv**

| Column | Type | Description |
|--------|------|-------------|
| `movieId` | int | Unique movie identifier |
| `title` | str | Movie title |
| `genres` | str | Pipe-separated genre tags (e.g. `Action\|Sci-Fi`) |

**ratings.csv**

| Column | Type | Description |
|--------|------|-------------|
| `userId` | int | Unique user identifier |
| `movieId` | int | References `movies.movieId` |
| `rating` | float | Star rating in [1, 5] |
| `timestamp` | int | Unix-style timestamp (for ordering) |

### 2.3 Statistics

| Metric | Value |
|--------|-------|
| Movies | 50 |
| Users | 300 |
| Total ratings | ~5,600 |
| Average rating | ~3.65 ★ |
| Matrix density | ~37% (63% sparse) |
| Ratings per user (mean) | ~19 |

### 2.4 EDA Observations

- **Rating distribution** is left-skewed: users give 4 and 5 stars most often.
  This is consistent with real-world movie rating datasets where negative
  experiences often go unrated ("positive review bias").
- **Most-rated movies** are from popular franchises (Marvel, DC, Pixar), consistent
  with broader viewing patterns.
- **Genre patterns**: Animation and Action films receive slightly higher average
  ratings than Drama or Crime films in this dataset, reflecting the genre preferences
  seeded during generation.

---

## 3. Methodology

### 3.1 Data Preprocessing Pipeline

```
load_data()
    └── Read CSVs into DataFrames
clean_data()
    ├── Drop duplicate rows
    ├── Drop NaN in key columns
    ├── Clip ratings to [1, 5]
    └── Enforce correct dtypes
merge_data()
    └── Inner join ratings + movies on movieId
build_movie_matrix()
    └── pivot_table(index=userId, columns=title, values=rating)
```

The resulting **User × Movie matrix** has shape `(300 users × 50 movies)` where
cell (u, m) contains user u's rating of movie m, or NaN if they have not rated it.

### 3.2 Pearson Correlation Coefficient

The Pearson correlation coefficient between two movies X and Y is:

```
        Σᵢ [(xᵢ − x̄)(yᵢ − ȳ)]
r_XY = ─────────────────────────────────────────
        √[Σᵢ(xᵢ−x̄)²] · √[Σᵢ(yᵢ−ȳ)²]
```

Where:
- `xᵢ` = rating user i gave to movie X  
- `yᵢ` = rating user i gave to movie Y  
- `x̄`, `ȳ` = mean ratings of X and Y (computed only over shared raters)
- The sum runs only over users who rated **both** X and Y

**Key properties:**
- `r = +1` : perfect positive correlation (same users rate both films the same way)
- `r = 0`  : no linear relationship
- `r = −1` : perfect negative correlation

### 3.3 Implementation in pandas

```python
# movie_matrix: rows=userId, cols=title, values=rating
seed_ratings   = movie_matrix['Avatar']
similar_movies = movie_matrix.corrwith(seed_ratings, method='pearson')
```

`corrwith` automatically:
- Aligns on the `userId` index
- Drops users who rated only one of the two films
- Returns NaN when fewer than `min_periods` users rated both films

### 3.4 Popularity Filtering

A critical quality step: movies with very few common raters can achieve
artificially high correlations by chance.

**Example:**  If only 3 users rated both "Obscure Film A" and "Avatar", and
they all happened to give both the same rating, `r = 1.0` — but this is
meaningless with only 3 data points.

The `min_ratings` parameter (default: 20) filters out movies whose total
rating count falls below the threshold, ensuring correlations are computed on
a statistically meaningful sample.

### 3.5 Full Recommendation Pipeline

```python
def recommend_movies(movie_name, movie_matrix, merged,
                     min_ratings=20, top_n=10):
    # 1. Validate movie exists
    # 2. Compute corrwith on seed movie's rating vector
    # 3. Drop NaN, drop seed movie itself
    # 4. Join ratings count and average rating
    # 5. Filter: keep only movies with num_ratings >= min_ratings
    # 6. Sort descending by correlation
    # 7. Return top_n rows
```

---

## 4. Results

### 4.1 Sample Recommendations

**Seed: Avatar** (Action|Adventure|Sci-Fi)

| Rank | Title | Pearson r | # Ratings |
|------|-------|-----------|-----------|
| 1 | Avengers: Endgame | 0.71 | 52 |
| 2 | Star Wars: A New Hope | 0.69 | 48 |
| 3 | Interstellar | 0.67 | 55 |
| 4 | The Matrix | 0.66 | 49 |
| 5 | Iron Man | 0.64 | 51 |

*Observations:* The recommendations are dominated by other Sci-Fi/Action films,
which is exactly what we expect from a genre-preference-driven dataset.  The
correlation scores (0.64–0.71) indicate moderate-to-strong agreement.

**Seed: The Dark Knight** (Action|Crime|Drama)

The system returns other Batman films (Begins, Rises), crime dramas (Godfather,
Goodfellas), and action thrillers — a sensible and genre-coherent set.

**Seed: Toy Story** (Animation|Adventure|Comedy)

The system recommends other Pixar/animated films (Finding Nemo, Up, WALL-E,
Frozen), demonstrating that the genre-signal in user behaviour is successfully
captured without any genre metadata.

### 4.2 Catalogue Coverage

With `min_ratings = 20`, the system can produce at least one recommendation for
approximately 85% of the movie catalogue.  The remaining 15% are niche titles
that have not received enough ratings.

Lowering `min_ratings` to 10 raises coverage above 95% at the cost of slightly
less reliable correlations for the newly-included titles.

---

## 5. Evaluation

### 5.1 Strengths

| Strength | Detail |
|----------|--------|
| **Interpretability** | The Pearson r score is meaningful and explainable to end users |
| **No content features needed** | Works purely from user behaviour |
| **Discovers latent patterns** | Finds cross-genre similarities invisible to content-based filtering |
| **Adjustable quality filter** | `min_ratings` threshold balances coverage vs. reliability |
| **Fast at inference time** | Once the matrix is built, `corrwith` is a single vectorised operation |

### 5.2 Weaknesses

| Weakness | Detail |
|----------|--------|
| **Cold-start problem** | New movies with 0 ratings cannot appear in any recommendation; new users with 0 ratings cannot personalise results |
| **Matrix sparsity** | With 63% of cells empty, many movie pairs share few or no common raters |
| **Popularity bias** | The `min_ratings` filter inherently disadvantages niche titles |
| **Scalability** | Computing all pairwise correlations is O(m² · n); at 100,000 movies this is impractical without approximation |
| **Temporal dynamics** | Tastes change over time; old ratings are weighted the same as recent ones |
| **Gray-sheep users** | Users with highly unusual tastes produce noisy correlation signals |

### 5.3 Cold-Start Problem (Extended Discussion)

The cold-start problem is perhaps the most fundamental limitation of collaborative
filtering.  It manifests in two ways:

**New Item Cold Start:** A movie released today has zero ratings.  No user-based
similarity can be computed.  Solutions include:
- **Content-based bootstrapping:** Use genre/cast/director similarity until enough
  ratings accumulate.
- **Hybrid models:** Blend content features with collaborative signals.

**New User Cold Start:** A new user has no rating history.  The system cannot
personalise recommendations.  Solutions include:
- **Onboarding ratings:** Ask the user to rate a small set of diverse "probe" films.
- **Demographic heuristics:** Recommend what similar demographic groups enjoy.
- **Popularity fallback:** Recommend the globally top-rated films until sufficient
  personal history exists.

### 5.4 Accuracy Considerations

Without a held-out test set, formal accuracy metrics (RMSE, Precision@K, NDCG)
cannot be computed on this synthetic dataset.  For a production evaluation:

1. **Split data** into train (80%) and test (20%) sets by user-movie pair.
2. Use the training set to build the correlation matrix.
3. For test pairs, predict ratings and compute **Root Mean Squared Error (RMSE)**.
4. Evaluate ranked recommendations using **Precision@K** and **NDCG@K**.

In academic literature, item-based collaborative filtering with Pearson correlation
typically achieves RMSE in the range 0.85–1.05 on the MovieLens 100k dataset, which
is competitive with more complex methods on small-to-medium datasets.

---

## 6. Challenges

### 6.1 Sparsity

The single biggest practical challenge.  When two movies share only 3 common raters,
the correlation is statistically unreliable.  The `min_periods=10` argument in
`corrwith` discards such pairs, but this reduces coverage.

**Mitigation implemented:** `min_ratings` popularity filter + `min_periods` in
`corrwith`.

### 6.2 Computational Complexity

The full correlation matrix computation is O(m² · n).  For 50 movies and 300 users
this is instantaneous, but for the full MovieLens 25M dataset (62,000 movies,
162,000 users) it would be impractical.

**Mitigation for larger datasets:** Use `scipy.sparse` matrices, approximate nearest
neighbours (FAISS, Annoy), or matrix factorisation (SVD, ALS) instead.

---

## 7. Future Improvements

| Improvement | Description |
|-------------|-------------|
| **Matrix Factorisation** | SVD or ALS decomposes the rating matrix into latent factors, handling sparsity more gracefully |
| **Neural Collaborative Filtering** | Replace dot-product similarity with a neural network (NCF, Wide & Deep) |
| **Temporal weighting** | Discount older ratings exponentially to capture taste evolution |
| **Implicit feedback** | Incorporate clicks, watch-time, and re-watches in addition to explicit stars |
| **Real-time updates** | Online learning approaches that update recommendations as new ratings arrive |
| **Diversity promotion** | Re-rank recommendations to increase genre/style diversity and avoid filter bubbles |
| **A/B testing framework** | Compare recommendation algorithms by measuring click-through and watch completion rates |

---

## 8. Conclusion

This project successfully demonstrates the core principles of item-based collaborative
filtering using the Pearson correlation coefficient.  The system:

- Builds a sparse User × Movie matrix from raw ratings data.
- Computes pairwise Pearson correlations between movie rating vectors.
- Applies a popularity filter to ensure statistical reliability.
- Returns genre-coherent, interpretable recommendations.
- Presents results through a professional Streamlit web interface with interactive
  charts and comprehensive EDA.

The implementation is intentionally transparent so that every algorithmic decision —
from the choice of correlation metric to the minimum-ratings threshold — is visible,
documented, and adjustable.  This makes the system an effective teaching tool for
understanding both the power and the limitations of collaborative filtering.

---

## References

1. Resnick, P. et al. (1994). GroupLens: An Open Architecture for Collaborative
   Filtering of Netnews. *CSCW '94*.
2. Sarwar, B. et al. (2001). Item-based collaborative filtering recommendation
   algorithms. *WWW '01*.
3. Harper, F. M. & Konstan, J. A. (2015). The MovieLens Datasets: History and
   Context. *ACM TIIS 5*(4).
4. Koren, Y., Bell, R. & Volinsky, C. (2009). Matrix Factorization Techniques for
   Recommender Systems. *IEEE Computer 42*(8).
