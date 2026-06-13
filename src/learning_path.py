"""
Learning Path Generator.

Given a goal (e.g. "machine learning engineer"), returns an ordered
Beginner → Intermediate → Advanced curriculum drawn from the dataset.
"""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Keyword → difficulty tier (0 = beginner, 1 = intermediate, 2 = advanced)
DIFFICULTY_MAP: dict[str, int] = {
    # Beginner
    "beginner":      0,
    "introductory":  0,
    "introduction":  0,
    "intro":         0,
    "basic":         0,
    "elementary":    0,
    "foundation":    0,
    "fundamental":   0,
    "getting started": 0,
    "101":           0,
    # Intermediate
    "intermediate":  1,
    "mixed":         1,
    "moderate":      1,
    "all levels":    1,
    # Advanced
    "advanced":      2,
    "expert":        2,
    "professional":  2,
    "mastery":       2,
}

LEVEL_LABELS = {0: "Beginner", 1: "Intermediate", 2: "Advanced"}
LEVEL_EMOJIS = {0: "🌱", 1: "📈", 2: "🚀"}


class LearningPathGenerator:
    """
    Builds a tiered learning path for a given skill/goal.

    Workflow:
      1. Query the recommender with the goal string (broad search).
      2. Apply hybrid ranker (optional) to re-rank by quality.
      3. Bucket courses into Beginner / Intermediate / Advanced
         using the difficulty column.
      4. Return top-N courses per tier.
    """

    def __init__(self, df: pd.DataFrame, recommender, ranker=None):
        self.df = df
        self.recommender = recommender
        self.ranker = ranker

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        goal: str,
        n_per_level: int = 3,
        pool_size: int = 120,
    ) -> dict[str, list[dict]]:
        """
        Generate a structured learning path.

        Args:
            goal:         Free-text learning goal, e.g. "data science python".
            n_per_level:  Max courses returned per difficulty tier.
            pool_size:    How many candidates to retrieve before bucketing.

        Returns:
            Dict with keys 'Beginner', 'Intermediate', 'Advanced',
            each mapping to a list of course dicts.
        """
        # 1. Retrieve broad candidate pool
        recs = self.recommender.recommend_by_query(goal, top_n=pool_size)

        # 2. Re-rank (if ranker provided)
        if self.ranker is not None:
            recs = self.ranker.rank(recs, top_n=pool_size)

        # 3. Assign difficulty tier
        recs = recs.copy()
        recs["_tier"] = recs["difficulty"].apply(self._difficulty_tier)

        # Determine score column to display
        score_col = "final_score" if "final_score" in recs.columns else "similarity_score"

        display_cols = ["title", "platform", "difficulty", "rating", "duration", score_col]
        display_cols = [c for c in display_cols if c in recs.columns]

        # 4. Build path dict
        path: dict[str, list[dict]] = {}
        for tier_idx, tier_label in LEVEL_LABELS.items():
            tier_courses = (
                recs[recs["_tier"] == tier_idx]
                .head(n_per_level)[display_cols]
                .to_dict("records")
            )
            path[tier_label] = tier_courses

        return path

    def display(self, path: dict[str, list[dict]]) -> str:
        """
        Return a formatted string representation of the learning path.
        Suitable for printing to console or displaying in Streamlit.
        """
        lines = ["=" * 64, "  PERSONALISED LEARNING PATH", "=" * 64]

        for level, courses in path.items():
            tier_idx = {v: k for k, v in LEVEL_LABELS.items()}.get(level, 1)
            emoji = LEVEL_EMOJIS.get(tier_idx, "📚")
            lines.append(f"\n{emoji}  {level.upper()}")
            lines.append("─" * 44)

            if not courses:
                lines.append("  No courses found for this level.")
                continue

            for i, c in enumerate(courses, 1):
                score = c.get("final_score", c.get("similarity_score", 0.0))
                title    = c.get("title",      "N/A")
                platform = c.get("platform",   "N/A")
                rating   = c.get("rating",     "N/A")
                duration = c.get("duration",   "N/A")
                lines.append(
                    f"  {i}. {title}\n"
                    f"     Platform : {platform}\n"
                    f"     Rating   : {rating}  |  Duration: {duration}\n"
                    f"     Score    : {score:.4f}"
                )

        lines.append("\n" + "=" * 64)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _difficulty_tier(difficulty: str) -> int:
        """Map a raw difficulty string to a tier index (0/1/2)."""
        d = str(difficulty).lower().strip()
        for keyword, tier in DIFFICULTY_MAP.items():
            if keyword in d:
                return tier
        return 1  # default: intermediate
