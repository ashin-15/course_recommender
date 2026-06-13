"""
Semantic Course Recommender.

Content-based recommender that replaces keyword-matching TF-IDF with
meaning-based dense vector search.

  - Model:       Sentence-Transformers `all-MiniLM-L6-v2` (384-dim dense vectors)
  - Input text:  `combined_text` (title x4 + skills x3 + category x2 +
                  description + institution + level + platform), produced by
                  DataPreprocessor.engineer_features()
  - Similarity:  cosine_similarity(query_embedding, course_embeddings)

Smart caching
-------------
Generating embeddings for the full catalog (~42k courses) on CPU takes
roughly 6-9 minutes. `fit()` checks for `models/embeddings.npy`; if it
exists and its shape matches the current dataset size, it is loaded
directly and re-encoding is skipped entirely.

Public API mirrors the legacy TF-IDF `CourseRecommender`
(src/recommender.py) so it is a drop-in replacement:

    rec = SemanticRecommender(df, models_dir="models")
    rec.fit()
    rec.recommend_by_query("machine learning python beginner", top_n=20)
    rec.recommend_similar("Introduction to Python", top_n=20)
    rec.save()
    rec.load()
"""

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
EMBEDDINGS_FILENAME = "embeddings.npy"


class SemanticRecommender:
    """Sentence-Transformer + cosine similarity content-based recommender."""

    def __init__(
        self,
        df: pd.DataFrame,
        models_dir: str = "models",
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = 64,
    ):
        self.df = df.reset_index(drop=True)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True, parents=True)
        self.model_name = model_name
        self.batch_size = batch_size

        self._model = None  # lazily loaded SentenceTransformer
        self.embeddings: np.ndarray | None = None  # (n_courses, EMBEDDING_DIM)

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    @property
    def model(self):
        """Lazily load the SentenceTransformer model (slow first call)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer model '%s' …", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self) -> "SemanticRecommender":
        """
        Compute (or load cached) embeddings for every course's combined_text.

        Cache rule: if `models/embeddings.npy` exists and its row count
        matches `len(self.df)`, it is loaded as-is. Otherwise embeddings
        are (re)computed and the cache is overwritten.
        """
        n_courses = len(self.df)
        cache_path = self.models_dir / EMBEDDINGS_FILENAME

        if cache_path.exists():
            try:
                cached = np.load(cache_path)
            except Exception as exc:  # pragma: no cover - corrupt cache
                logger.warning("Failed to load cached embeddings (%s); recomputing.", exc)
                cached = None

            if cached is not None and cached.ndim == 2 and cached.shape[0] == n_courses:
                logger.info(
                    "Loaded cached embeddings from %s: shape %s", cache_path, cached.shape
                )
                self.embeddings = cached.astype(np.float32)
                return self

            if cached is not None:
                logger.warning(
                    "Cached embeddings shape %s does not match dataset (%d rows). "
                    "Recomputing embeddings.",
                    cached.shape,
                    n_courses,
                )

        logger.info(
            "Encoding combined_text for %d courses with '%s' "
            "(this may take several minutes on CPU) …",
            n_courses,
            self.model_name,
        )
        texts = self.df["combined_text"].astype(str).tolist()
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self.embeddings = embeddings.astype(np.float32)

        np.save(cache_path, self.embeddings)
        logger.info(
            "Embeddings computed: shape %s -> cached to %s", self.embeddings.shape, cache_path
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
        query_emb = self.model.encode(
            [query.lower()], convert_to_numpy=True, normalize_embeddings=True
        )
        scores = cosine_similarity(query_emb, self.embeddings).flatten()

        results = self.df.copy()
        results["similarity_score"] = scores
        results = results[results["similarity_score"] > 0]
        results = results.nlargest(top_n, "similarity_score")
        return results.reset_index(drop=True)

    def recommend_similar(self, course_title: str, top_n: int = 20) -> pd.DataFrame:
        """
        Find courses semantically similar to an existing course in the dataset.

        Falls back to recommend_by_query if the title isn't found.
        """
        self._check_fitted()

        matches = self.df[self.df["title"].str.contains(course_title.lower(), na=False)]

        if matches.empty:
            logger.warning(
                "Title '%s' not found — falling back to query mode.", course_title
            )
            return self.recommend_by_query(course_title, top_n)

        idx = matches.index[0]
        course_emb = self.embeddings[idx].reshape(1, -1)
        scores = cosine_similarity(course_emb, self.embeddings).flatten()

        results = self.df.copy()
        results["similarity_score"] = scores
        results = results.drop(index=idx)  # exclude the seed course itself
        results = results.nlargest(top_n, "similarity_score")
        return results.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self):
        """Persist embeddings and the course catalog to disk."""
        np.save(self.models_dir / EMBEDDINGS_FILENAME, self.embeddings)
        self.df.to_parquet(self.models_dir / "courses.parquet", index=False)
        with open(self.models_dir / "semantic_meta.pkl", "wb") as f:
            pickle.dump({"model_name": self.model_name}, f)
        logger.info("Model artifacts saved to %s", self.models_dir)

    def load(self) -> "SemanticRecommender":
        """Load persisted embeddings and catalog from disk."""
        self.embeddings = np.load(self.models_dir / EMBEDDINGS_FILENAME).astype(np.float32)
        self.df = pd.read_parquet(self.models_dir / "courses.parquet")

        meta_path = self.models_dir / "semantic_meta.pkl"
        if meta_path.exists():
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            self.model_name = meta.get("model_name", self.model_name)

        logger.info("Model loaded from %s", self.models_dir)
        return self

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _check_fitted(self):
        if self.embeddings is None:
            raise RuntimeError("Recommender not fitted. Call fit() first.")