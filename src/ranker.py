"""
Hybrid Ranking Layer.

Applies the formula from the PRD:
    final_score = w_sim × sim_norm + w_rating × rating_score + w_popularity × popularity_score

Similarity is locally min-max normalised within the result set so that
its range is always [0, 1], matching the other two pre-normalised scores.
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class HybridRanker:
    """
    Re-ranks a candidate set of courses with a weighted combination of:
      - Cosine similarity score  (relevance to the query / seed course)
      - Rating score             (normalised platform rating, 0–1)
      - Popularity score         (log-normalised review count, 0–1)

    Default weights follow the PRD specification (0.6 / 0.2 / 0.2).
    """

    DEFAULT_WEIGHTS = dict(w_similarity=0.6, w_rating=0.2, w_popularity=0.2)

    def __init__(
        self,
        w_similarity: float = 0.6,
        w_rating: float = 0.2,
        w_popularity: float = 0.2,
    ):
        total = w_similarity + w_rating + w_popularity
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Weights must sum to 1.0 — got {total:.4f}. "
                f"Adjust w_similarity / w_rating / w_popularity."
            )
        self.w_sim = w_similarity
        self.w_rating = w_rating
        self.w_popularity = w_popularity

    # ------------------------------------------------------------------
    # Core ranking
    # ------------------------------------------------------------------

    def rank(self, df: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
        """
        Compute final_score for every row and return descending-sorted slice.

        Args:
            df:     DataFrame produced by CourseRecommender (must contain
                    similarity_score; rating_score and popularity_score
                    should come from the preprocessed dataset).
            top_n:  If set, return only the top-N rows.

        Returns:
            DataFrame with final_score column added, sorted descending.
        """
        df = df.copy()

        sim        = df.get("similarity_score", pd.Series(0.0, index=df.index))
        rating     = df.get("rating_score",     pd.Series(0.0, index=df.index))
        popularity = df.get("popularity_score", pd.Series(0.0, index=df.index))

        # Min-max normalise similarity within this result set so all
        # three components live in [0, 1]
        sim_min, sim_max = sim.min(), sim.max()
        if sim_max > sim_min:
            sim_norm = (sim - sim_min) / (sim_max - sim_min)
        else:
            sim_norm = sim.clip(0, 1)

        df["final_score"] = (
            self.w_sim        * sim_norm  +
            self.w_rating     * rating    +
            self.w_popularity * popularity
        )

        df.sort_values("final_score", ascending=False, inplace=True)

        if top_n is not None:
            df = df.head(top_n)

        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Convenience: experiment with alternate weight distributions
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, weights: dict) -> "HybridRanker":
        """
        Construct a HybridRanker from a weights dict.

        Example:
            HybridRanker.from_dict({'w_similarity': 0.7, 'w_rating': 0.2, 'w_popularity': 0.1})
        """
        return cls(**{**cls.DEFAULT_WEIGHTS, **weights})

    def __repr__(self) -> str:
        return (
            f"HybridRanker(sim={self.w_sim}, rating={self.w_rating}, "
            f"popularity={self.w_popularity})"
        )
