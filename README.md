# 🎬 MovieRec — Correlation-Based Movie Recommendation System

> **A university-grade Machine Learning project implementing item-based collaborative
> filtering using the Pearson Correlation Coefficient.**

---

## 📌 Project Overview

MovieRec analyses historical user ratings to discover movies that tend to appeal to
the same audiences.  When you select a movie, the system:

1. Retrieves all user ratings for that movie.
2. Computes the Pearson correlation between that movie's rating vector and every other
   movie's rating vector.
3. Filters out movies with too few ratings (configurable threshold).
4. Returns the top-10 most correlated titles.

This is a classic example of **item-based collaborative filtering** — the same
technique used (in far more complex forms) by Netflix, Spotify, and Amazon.

---

## 📁 Project Structure

```
MovieRecommendationSystem/
│
├── data/
│   ├── movies.csv          ← Movie catalogue  [movieId, title, genres]
│   └── ratings.csv         ← User ratings     [userId, movieId, rating, timestamp]
│
├── src/
│   ├── preprocessing.py    ← Data loading, cleaning, merging, EDA, matrix building
│   ├── recommender.py      ← Correlation engine + recommendation function
│   ├── visualization.py    ← All Matplotlib/Seaborn charts
│   └── app.py              ← Streamlit web UI
│
├── outputs/                ← Auto-created; charts saved here
├── requirements.txt
├── README.md
└── report.md               ← Full technical report
```

---

## 🛠️ Installation

### Prerequisites

- Python 3.10 or higher
- pip

### Steps

```bash
# 1. Clone or download the project
cd MovieRecommendationSystem

# 2. (Optional but recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate          # macOS / Linux
venv\Scripts\activate             # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Option A — Streamlit Web Interface (recommended)

```bash
streamlit run src/app.py
```

Then open `http://localhost:8501` in your browser.

### Option B — Command-line scripts

```bash
# Run preprocessing only (prints EDA report)
python src/preprocessing.py

# Run recommendation engine (prints sample recommendations)
python src/recommender.py

# Generate all visualisation charts → saved to outputs/
python src/visualization.py
```

---

## 📊 Example Output

```
══════════════════════════════════════════════════════
  🎬  Movies Similar to: Avatar
══════════════════════════════════════════════════════
  #    Title                               Corr   Ratings  Avg ★
  ─    ─────────────────────────────────   ────   ───────  ─────
  1    Avengers: Endgame                  0.7123       52   3.88
  2    Star Wars: A New Hope              0.6891       48   3.76
  3    Interstellar                       0.6754       55   4.02
  4    The Matrix                         0.6612       49   3.91
  5    Iron Man                           0.6430       51   3.84
  ...
══════════════════════════════════════════════════════
```

---

## 📚 Required Libraries

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading, manipulation, pivot tables |
| `numpy` | Numerical operations |
| `matplotlib` | Static chart generation |
| `seaborn` | Statistical visualisations |
| `scipy` | KDE for distribution charts |
| `plotly` | Interactive charts in the web UI |
| `streamlit` | Web interface framework |
| `scikit-learn` | Utility functions |

---

## 🗂️ Dataset

The project uses a **synthetic MovieLens-style dataset** generated to mimic realistic
viewing patterns:

- **50 movies** across multiple genres (Action, Sci-Fi, Drama, Animation, Crime, …)
- **300 users** with realistic genre preferences
- **~5,600 ratings** from 1 ★ to 5 ★

To use the real MovieLens dataset instead:

1. Download from https://grouplens.org/datasets/movielens/
2. Replace `data/movies.csv` and `data/ratings.csv`
3. Ensure the column names match: `movieId`, `title`, `genres`, `userId`, `rating`

---

## 📖 Technical Report

See [`report.md`](report.md) for the full technical write-up including:

- Introduction and motivation
- Dataset description
- Methodology (Pearson correlation, collaborative filtering)
- Results and evaluation
- Challenges and future improvements

---

## 👤 Authors

MovieRec Project — Machine Learning / Data Science Assignment  
Namibia University of Science and Technology (NUST)

---

## 📜 License

For educational use only.
