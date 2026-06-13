"""
Content-Based Course Recommender.

Uses TF-IDF vectorization on combined_text + cosine similarity
to power two recommendation modes:
  1. recommend_by_query  — free-text interest/goal input
  2. recommend_similar   — courses similar to a given course title
"""

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class CourseRecommender:
    """TF-IDF + Cosine Similarity content-based recommender."""

    # Tuned TF-IDF hyperparameters
    TFIDF_PARAMS = dict(
        max_features=15_000,
        ngram_range=(1, 2),   # unigrams + bigrams
        stop_words="english",
        min_df=2,             # ignore ultra-rare terms
        sublinear_tf=True,    # log(1 + tf) → compresses high-freq tokens
        strip_accents="unicode",
    )

    def __init__(self, df: pd.DataFrame, models_dir: str = "models"):
        self.df = df.reset_index(drop=True)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None  # sparse (n_courses × n_features)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self) -> "CourseRecommender":
        """Fit TF-IDF on combined_text column."""
        logger.info("Fitting TF-IDF vectorizer …")
        self.vectorizer = TfidfVectorizer(**self.TFIDF_PARAMS)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["combined_text"])
        logger.info(
            "TF-IDF matrix: %d courses × %d features",
            *self.tfidf_matrix.shape,
        )
        return self

    # ------------------------------------------------------------------
    # Recommendation modes
    # ------------------------------------------------------------------

    def recommend_by_query(self, query: str, top_n: int = 20) -> pd.DataFrame:
        """
        Recommend courses for a free-text query.

        Args:
            query:  e.g. "machine learning python beginner"
            top_n:  how many results to return before ranking

        Returns:
            DataFrame slice with similarity_score column added.
        """
        self._check_fitted()
        query_vec = self.vectorizer.transform([query.lower()])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        results = self.df.copy()
        results["similarity_score"] = scores
        results = results[results["similarity_score"] > 0]
        results = results.nlargest(top_n, "similarity_score")
        return results.reset_index(drop=True)

    def recommend_similar(self, course_title: str, top_n: int = 20) -> pd.DataFrame:
        """
        Find courses similar to an existing course in the dataset.

        Falls back to recommend_by_query if the title isn't found.
        """
        self._check_fitted()

        matches = self.df[
            self.df["title"].str.contains(course_title.lower(), na=False)
        ]

        if matches.empty:
            logger.warning(
                "Title '%s' not found — falling back to query mode.", course_title
            )
            return self.recommend_by_query(course_title, top_n)

        idx = matches.index[0]
        course_vec = self.tfidf_matrix[idx]
        scores = cosine_similarity(course_vec, self.tfidf_matrix).flatten()

        results = self.df.copy()
        results["similarity_score"] = scores
        results = results.drop(index=idx)     # exclude the seed course itself
        results = results.nlargest(top_n, "similarity_score")
        return results.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self):
        """Persist vectorizer and TF-IDF matrix to disk."""
        with open(self.models_dir / "vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(self.models_dir / "tfidf_matrix.pkl", "wb") as f:
            pickle.dump(self.tfidf_matrix, f)
        self.df.to_parquet(self.models_dir / "courses.parquet", index=False)
        logger.info("Model artifacts saved to %s", self.models_dir)

    def load(self) -> "CourseRecommender":
        """Load persisted model from disk."""
        with open(self.models_dir / "vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(self.models_dir / "tfidf_matrix.pkl", "rb") as f:
            self.tfidf_matrix = pickle.load(f)
        self.df = pd.read_parquet(self.models_dir / "courses.parquet")
        logger.info("Model loaded from %s", self.models_dir)
        return self

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _check_fitted(self):
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise RuntimeError("Recommender not fitted. Call fit() first.")
