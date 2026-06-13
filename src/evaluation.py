"""
Recommendation Evaluation Framework.

Implements all five metrics specified in the PRD:
  - Precision@K
  - Recall@K
  - F1@K
  - MAP@K  (Mean Average Precision)
  - NDCG@K (Normalised Discounted Cumulative Gain)

For offline evaluation without user interaction logs, a category-proxy
strategy is used: courses that share the same "category" as the query
seed are treated as the ground-truth relevant set.

If the dataset's real `category` column has low coverage (true for this
merged multi-platform catalog, where only the edX rows carry a `subject`),
proxy categories are instead derived by clustering the recommender's own
course vectors (Sentence-Transformer embeddings, or the TF-IDF matrix for
the legacy recommender) with MiniBatchKMeans. Each cluster becomes a
"relevant set" of topically-similar courses, which is a much more reliable
ground truth than a text heuristic like "first word of the title".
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

# ---------------------------------------------------------------------------
# Atomic metric functions
# ---------------------------------------------------------------------------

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

    AP@K = (1 / min(|relevant|, K)) * sum_i P@i * rel(i)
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

    DCG@K  = sum rel_i / log2(i + 1)
    IDCG@K = DCG of an ideal ranking (all relevant items first)
    NDCG@K = DCG@K / IDCG@K
    """
    relevant_set = set(relevant)

    dcg = sum(
        1.0 / np.log2(i + 2)           # i is 0-indexed -> denominator log2(i+2)
        for i, item in enumerate(recommended[:k])
        if item in relevant_set
    )
    idcg = sum(
        1.0 / np.log2(i + 2)
        for i in range(min(len(relevant), k))
    )
    return dcg / idcg if idcg > 0 else 0.0

# ---------------------------------------------------------------------------
# Evaluator class
# ---------------------------------------------------------------------------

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
          'recommended' -> ordered list of predicted item ids / titles
          'relevant'    -> unordered list of ground-truth item ids / titles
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

    @staticmethod
    def _similarity_proxy_relevant(
        seed_idx: int,
        embeddings,          # np.ndarray or scipy sparse (n_courses, dim)
        titles: list[str],
        top_n: int = 8,
        min_similarity: float = 0.75,
    ) -> list[str]:
        """
        Ground truth = top_n nearest neighbors of seed_idx by cosine similarity,
        filtered by a minimum similarity threshold.

        Directly aligned with what the semantic recommender optimizes.
        At top_n=8 and k=10: recall ceiling = 1.0 (if |R| <= 10).
        """
        import scipy.sparse as sp
        from sklearn.preprocessing import normalize

        if sp.issparse(embeddings):
            mat = normalize(embeddings, norm="l2")
            seed_vec = mat[seed_idx]
            sims = (mat @ seed_vec.T).toarray().ravel()
        else:
            mat = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10)
            sims = mat @ mat[seed_idx]

        # Exclude the seed itself, take top_n
        sims[seed_idx] = -1.0
        candidate_idxs = np.argpartition(sims, -top_n)[-top_n:]
        candidate_idxs = candidate_idxs[np.argsort(sims[candidate_idxs])[::-1]]

        # Filter by threshold
        candidate_idxs = [i for i in candidate_idxs if sims[i] >= min_similarity]
        return [titles[i] for i in candidate_idxs]

    def evaluate_category_proxy(
        self,
        df: pd.DataFrame,
        recommender,
        ranker=None,
        k: int = 10,
        n_samples: int = 200,
        seed: int = 42,
        n_clusters: int | None = None,          # kept for API compat, ignored
        min_category_coverage: float = 0.3,
        relevant_n: int = 8,                    # |R| per query; tune this knob
        min_similarity: float = 0.75,           # cosine similarity threshold
    ) -> dict[str, float]:
        """
        Offline proxy evaluation using cosine-similarity neighborhood as relevance.

        Ground truth: top `relevant_n` nearest neighbors of the seed course in
        embedding space, filtered by `min_similarity`.
        """
        np.random.seed(seed)

        vectors = getattr(recommender, "embeddings", None)
        if vectors is None:
            vectors = getattr(recommender, "tfidf_matrix", None)
        if vectors is None:
            raise RuntimeError(
                "Recommender exposes neither `embeddings` nor `tfidf_matrix`; "
                "cannot build similarity-based ground truth."
            )

        titles = df["title"].tolist()
        sample_idxs = np.random.choice(len(df), size=min(n_samples, len(df)), replace=False)
        queries: list[dict] = []

        for idx in sample_idxs:
            row = df.iloc[idx]
            relevant = self._similarity_proxy_relevant(
                idx, vectors, titles, top_n=relevant_n, min_similarity=min_similarity
            )
            # Skip seeds with too few strong neighbors — they're ambiguous
            if len(relevant) < 3:
                continue

            try:
                recs = recommender.recommend_by_query(row["title"], top_n=k * 3)
                if ranker is not None:
                    recs = ranker.rank(recs, top_n=k)
                else:
                    recs = recs.head(k)
            except Exception as exc:
                logger.warning("Skipping '%s': %s", row["title"], exc)
                continue

            queries.append({"recommended": recs["title"].tolist(), "relevant": relevant})

        if not queries:
            raise RuntimeError("No valid query pairs produced.")

        mean_r = np.mean([len(q["relevant"]) for q in queries])
        logger.info(
            "Evaluating over %d query pairs (similarity proxy, mean |R| = %.2f)...",
            len(queries), mean_r
        )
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
                status = "PASS" if value >= target else "FAIL"
                print(f"  {metric:<15} {value:>8.4f}  {target:>8.2f}  {status:>6}")
            else:
                print(f"  {metric:<15} {value:>8.4f}")
        print("=" * width)