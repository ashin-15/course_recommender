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
        self._title_index: dict[str, int] = {}     # lowercase title -> row idx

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
                self._title_index = self._build_title_index()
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
        self._title_index = self._build_title_index()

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

        Two-path strategy to keep query vectors in the same 384-dim subspace
        as stored combined_text embeddings:

        Fast path  — query exactly matches a catalog title (case-insensitive):
                     look up the stored embedding directly. Zero encode cost,
                     same result as recommend_similar.

        Slow path  — free-text query:
                     replicate the combined_text weighting scheme before
                     encoding so the query vector lands near the right region:
                     title×4 + skills×3 + category×2 + description×1
                     (skills/category are inferred as the query itself because
                     we have no metadata — this still shifts the vector into the
                     boosted subspace that all catalog embeddings occupy).

        Args:
            query:  e.g. "machine learning python beginner"
            top_n:  how many results to return

        Returns:
            DataFrame with similarity_score column added, sorted descending.
        """
        self._check_fitted()

        # --- Fast path: exact title match -> use stored embedding ---------------
        match_idx = self._title_index.get(query.strip().lower())
        if match_idx is not None:
            logger.debug("recommend_by_query: exact title match at idx %d", match_idx)
            return self.recommend_similar(query, top_n=top_n)

        # --- Slow path: free-text query — enrich before encoding ---------------
        enriched = self._enrich_query(query)
        query_emb = self.model.encode(
            [enriched], convert_to_numpy=True, normalize_embeddings=True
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
    # Private helpers
    # ------------------------------------------------------------------

    def _build_title_index(self) -> dict[str, int]:
        """Build a lowercase-title -> row-index lookup for O(1) exact matches."""
        return {
            str(title).strip().lower(): idx
            for idx, title in enumerate(self.df["title"])
        }

    def _enrich_query(self, query: str) -> str:
        """
        Replicate the combined_text weighting scheme on a free-text query so
        the encoded query vector lands in the same subspace as stored embeddings.

        combined_text formula (from preprocess.py build_combined_text):
            title x4 + skills x3 + category x2 + description x1 +
            institution x1 + level x1 + platform x1

        For a raw user query we have no separate fields, so we treat the entire
        query as the title and repeat it with the same weights. This is the
        minimal correct approach: it shifts the query vector into the boosted
        region that all catalog embeddings occupy.
        """
        import re
        q = query.strip().lower()
        # title x4 | skills x3 | category x2 | description x1
        # (no institution/level/platform — user query rarely contains those)
        enriched = " ".join([
            q, q, q, q,   # title weight
            q, q, q,      # skills weight
            q, q,         # category weight
            q,            # description weight
        ])
        return re.sub(r"\s+", " ", enriched).strip()

    def _check_fitted(self):
        if self.embeddings is None:
            raise RuntimeError("Recommender not fitted. Call fit() first.")