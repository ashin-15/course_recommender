"""
Recommendation Evaluation Framework.

Implements all five metrics specified in the PRD:
  - Precision@K
  - Recall@K
  - F1@K
  - MAP@K  (Mean Average Precision)
  - NDCG@K (Normalised Discounted Cumulative Gain)

For offline evaluation without user interaction logs, a category-proxy
strategy is used: courses in the same category as the query seed are
treated as the ground-truth relevant set.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# PRD-defined targets
METRIC_TARGETS = {
    "Precision@10": 0.75,
    "Recall@10":    0.70,
    "F1@10":        0.72,
    "MAP@10":       0.75,
    "NDCG@10":      0.80,
}


# ──────────────────────────────────────────────────────────────────────
# Atomic metric functions
# ──────────────────────────────────────────────────────────────────────

def precision_at_k(recommended: list[Any], relevant: list[Any], k: int) -> float:
    """
    Fraction of the top-K recommendations that are in the relevant set.

    P@K = |{recommended[:K]} ∩ relevant| / K
    """
    if k <= 0:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in set(relevant))
    return hits / k


def recall_at_k(recommended: list[Any], relevant: list[Any], k: int) -> float:
    """
    Fraction of relevant items that appear in the top-K recommendations.

    R@K = |{recommended[:K]} ∩ relevant| / |relevant|
    """
    if not relevant:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in set(relevant))
    return hits / len(relevant)


def f1_at_k(recommended: list[Any], relevant: list[Any], k: int) -> float:
    """Harmonic mean of P@K and R@K."""
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def average_precision_at_k(recommended: list[Any], relevant: list[Any], k: int) -> float:
    """
    Average Precision at K (used to compute MAP@K).

    AP@K = (1 / min(|relevant|, K)) × Σ P@i × rel(i)
    where rel(i) = 1 if the item at position i is relevant, else 0.
    """
    if not relevant:
        return 0.0
    relevant_set = set(relevant)
    score = 0.0
    hits = 0
    for i, item in enumerate(recommended[:k], start=1):
        if item in relevant_set:
            hits += 1
            score += hits / i   # precision at this rank
    return score / min(len(relevant), k)


def ndcg_at_k(recommended: list[Any], relevant: list[Any], k: int) -> float:
    """
    Normalised Discounted Cumulative Gain at K.

    DCG@K  = Σ rel_i / log2(i + 1)
    IDCG@K = DCG of an ideal ranking (all relevant items first)
    NDCG@K = DCG@K / IDCG@K
    """
    relevant_set = set(relevant)

    dcg = sum(
        1.0 / np.log2(i + 2)           # i is 0-indexed → denominator log2(i+2)
        for i, item in enumerate(recommended[:k])
        if item in relevant_set
    )
    idcg = sum(
        1.0 / np.log2(i + 2)
        for i in range(min(len(relevant), k))
    )
    return dcg / idcg if idcg > 0 else 0.0


# ──────────────────────────────────────────────────────────────────────
# Evaluator class
# ──────────────────────────────────────────────────────────────────────

class RecommendationEvaluator:
    """
    Aggregates per-query metrics into mean scores across a test set.

    Usage
    -----
    evaluator = RecommendationEvaluator()

    # Structured evaluation (if you have ground-truth pairs)
    queries = [
        {"recommended": ["Course A", "Course B", ...], "relevant": ["Course A", "Course C", ...]},
        ...
    ]
    metrics = evaluator.evaluate_all(queries, k=10)

    # Proxy evaluation against the full dataset (no labels needed)
    metrics = evaluator.evaluate_category_proxy(df, recommender, ranker, k=10, n_samples=200)
    """

    # ------------------------------------------------------------------
    # Batch evaluation
    # ------------------------------------------------------------------

    def evaluate_all(
        self,
        queries: list[dict],
        k: int = 10,
    ) -> dict[str, float]:
        """
        Compute mean metrics over a list of query dicts.

        Each dict must have:
          'recommended' → ordered list of predicted item ids / titles
          'relevant'    → unordered list of ground-truth item ids / titles
        """
        buckets: dict[str, list[float]] = {
            "precision": [], "recall": [], "f1": [], "map": [], "ndcg": []
        }

        for q in queries:
            rec = q["recommended"]
            rel = q["relevant"]
            buckets["precision"].append(precision_at_k(rec, rel, k))
            buckets["recall"].append(recall_at_k(rec, rel, k))
            buckets["f1"].append(f1_at_k(rec, rel, k))
            buckets["map"].append(average_precision_at_k(rec, rel, k))
            buckets["ndcg"].append(ndcg_at_k(rec, rel, k))

        return {
            f"Precision@{k}": float(np.mean(buckets["precision"])),
            f"Recall@{k}":    float(np.mean(buckets["recall"])),
            f"F1@{k}":        float(np.mean(buckets["f1"])),
            f"MAP@{k}":       float(np.mean(buckets["map"])),
            f"NDCG@{k}":      float(np.mean(buckets["ndcg"])),
        }

    # ------------------------------------------------------------------
    # Category-proxy evaluation (no labels needed)
    # ------------------------------------------------------------------

    def evaluate_category_proxy(
        self,
        df: pd.DataFrame,
        recommender,
        ranker=None,
        k: int = 10,
        n_samples: int = 200,
        seed: int = 42,
    ) -> dict[str, float]:
        """
        Offline proxy evaluation using category membership as relevance signal.

        Strategy:
          For each sampled course (seed), the ground-truth relevant set is
          all courses that share the same category.  The recommender is
          called with the seed's title as the query; category overlap in
          the top-K is used to compute all five metrics.

        Args:
            df:          Preprocessed courses DataFrame.
            recommender: Fitted CourseRecommender instance.
            ranker:      Optional HybridRanker. If None, similarity-only ranking is used.
            k:           Evaluation cutoff.
            n_samples:   Number of seed courses to evaluate over.
            seed:        Random seed for reproducible sampling.

        Returns:
            Dict of mean metric scores, plus per-metric pass/fail vs. PRD targets.
        """
        np.random.seed(seed)
        
        # Build proxy categories if the standard category column is empty
        eval_df = df.copy()
        has_categories = eval_df["category"].astype(str).str.strip().ne("").sum() > 5
        if not has_categories:
            logger.info("Category column is empty. Generating proxy categories for evaluation...")
            def get_proxy_cat(row):
                # 1. Try first skill
                skills = str(row.get("skills", "")).strip()
                if skills and skills != "nan":
                    cleaned = skills.strip("{}").replace('"', '').replace("'", "")
                    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
                    if parts:
                        return parts[0]
                # 2. Try first word of title
                title = str(row.get("title", "")).strip()
                if title and title != "nan":
                    parts = [p.strip() for p in title.split() if p.strip()]
                    if parts:
                        return parts[0]
                return "General"
            
            eval_df["category"] = eval_df.apply(get_proxy_cat, axis=1)

        sample = eval_df.sample(min(n_samples, len(eval_df)), random_state=seed)
        queries: list[dict] = []

        for _, row in sample.iterrows():
            category = row.get("category", "")
            if not category:
                continue

            # Ground truth: all courses in the same category
            relevant = eval_df[eval_df["category"] == category]["title"].tolist()
            if len(relevant) < 2:        # skip categories with only one course
                continue

            # Get recommendations for this seed
            try:
                recs = recommender.recommend_by_query(row["title"], top_n=k * 3)
                if ranker is not None:
                    recs = ranker.rank(recs, top_n=k)
                else:
                    recs = recs.head(k)
            except Exception as exc:
                logger.warning("Skipping '%s': %s", row["title"], exc)
                continue

            recommended = recs["title"].tolist()
            queries.append({"recommended": recommended, "relevant": relevant})

        if not queries:
            raise RuntimeError("No valid query pairs produced — check dataset categories.")

        logger.info("Evaluating over %d query pairs …", len(queries))
        return self.evaluate_all(queries, k=k)

    # ------------------------------------------------------------------
    # Pretty-print results
    # ------------------------------------------------------------------

    @staticmethod
    def print_report(metrics: dict[str, float], k: int = 10):
        """Print a formatted table comparing results to PRD targets."""
        width = 50
        print("=" * width)
        print(f"  EVALUATION REPORT  (K = {k})")
        print("=" * width)
        print(f"  {'Metric':<15} {'Score':>8}  {'Target':>8}  {'Status':>6}")
        print("-" * width)
        for metric, value in metrics.items():
            target = METRIC_TARGETS.get(metric)
            if target is not None:
                status = "  ✓ PASS" if value >= target else "  ✗ FAIL"
                print(f"  {metric:<15} {value:>8.4f}  {target:>8.2f}  {status}")
            else:
                print(f"  {metric:<15} {value:>8.4f}")
        print("=" * width)
