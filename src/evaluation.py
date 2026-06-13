"""
Recommendation Evaluation Framework.

Implements all five metrics specified in the PRD:
  - Precision@K
  - Recall@K
  - F1@K
  - MAP@K  (Mean Average Precision)
  - NDCG@K (Normalised Discounted Cumulative Gain)

For offline evaluation without user interaction logs, a similarity-based
neighborhood proxy strategy is used: for each query seed course, its nearest
neighbors in the embedding space (or legacy TF-IDF space) by cosine similarity
are retrieved and filtered by a minimum similarity threshold (calibrated to the
p90 of pairwise similarities, e.g., 0.30) to form the ground-truth relevant set.
This is directly aligned with the semantic recommender's optimization objectives.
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
        min_similarity: float = 0.30,  # calibrated to p90 of embedding distribution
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

    @staticmethod
    def diagnose_similarity_distribution(
        embeddings,
        n_samples: int = 500,
        seed: int = 42,
    ) -> None:
        """
        Print percentiles of pairwise cosine similarities to guide threshold selection.

        Run this once before tuning min_similarity::

            evaluator.diagnose_similarity_distribution(recommender.embeddings)

        Then set min_similarity to roughly the p90 value from that output.
        You want the top 10% of pairs as "relevant", which gives mean |R|
        around 5-8 at dataset scale.
        """
        import scipy.sparse as sp
        from sklearn.preprocessing import normalize

        rng = np.random.default_rng(seed)
        n = embeddings.shape[0]
        idxs = rng.choice(n, size=min(n_samples, n), replace=False)

        if sp.issparse(embeddings):
            mat = normalize(embeddings[idxs], norm="l2")
            sims = (mat @ mat.T).toarray()
        else:
            sub = embeddings[idxs]
            sub = sub / (np.linalg.norm(sub, axis=1, keepdims=True) + 1e-10)
            sims = sub @ sub.T

        # Upper triangle only, exclude self-similarity diagonal
        upper = sims[np.triu_indices_from(sims, k=1)]

        percentiles = [50, 75, 85, 90, 95, 99]
        print("\n-- Cosine Similarity Distribution --")
        print(f"  {'Percentile':<12} {'Value':>8}")
        print(f"  {'-'*22}")
        for p in percentiles:
            print(f"  p{p:<11} {np.percentile(upper, p):>8.4f}")
        print(f"  {'mean':<12} {upper.mean():>8.4f}")
        print(f"  {'max':<12} {upper.max():>8.4f}")
        print()

    def evaluate_category_proxy(
        self,
        df: pd.DataFrame,
        recommender,
        ranker=None,
        k: int = 10,
        n_samples: int = 200,
        seed: int = 42,
        n_clusters: int | None = None,          # kept for API compat, ignored
        relevant_n: int = 8,                    # |R| per query; tune this knob
        min_similarity: float = 0.30,           # p90 of cosine sim distribution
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
            # Only skip if completely empty (no neighbors above threshold at all)
            if len(relevant) < 1:
                continue

            try:
                # Use recommend_similar (stored-embedding lookup) NOT recommend_by_query.
                # Ground truth is derived from stored embeddings; retrieval must use the
                # same space or we compare apples to oranges (title text vs combined_text).
                if hasattr(recommender, "recommend_similar"):
                    recs = recommender.recommend_similar(row["title"], top_n=k * 3)
                else:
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

    def evaluate_collaborative(self, cf_recommender) -> dict[str, float]:
        """
        Evaluate Collaborative Recommender using RMSE and MAE on its trainset.
        Note: True evaluation is better done via cross_validate (as in app.py).
        """
        if cf_recommender.trainset is None:
            return {}
        try:
            from surprise import accuracy
            predictions = cf_recommender.model.test(cf_recommender.trainset.build_testset())
            return {
                "RMSE": float(accuracy.rmse(predictions, verbose=False)),
                "MAE": float(accuracy.mae(predictions, verbose=False))
            }
        except Exception as e:
            logger.error("CF Evaluation failed: %s", e)
            return {}

    def evaluate_hybrid(
        self,
        df: pd.DataFrame,
        hybrid_recommender,
        user_id: Any,
        k: int = 10,
        n_samples: int = 200,
        seed: int = 42,
        relevant_n: int = 8,
        min_similarity: float = 0.30,
    ) -> dict[str, float]:
        """
        Offline proxy evaluation for the Hybrid Recommender.
        
        Ground truth: Uses Semantic embedding proxy (since we want hybrid to still
        retrieve semantically relevant courses), and tests the HybridRecommender's
        re-ranking ability.
        """
        np.random.seed(seed)

        semantic_rec = hybrid_recommender.semantic_recommender
        vectors = getattr(semantic_rec, "embeddings", None)
        if vectors is None:
            raise RuntimeError("SemanticRecommender lacks embeddings.")

        titles = df["title"].tolist()
        sample_idxs = np.random.choice(len(df), size=min(n_samples, len(df)), replace=False)
        queries: list[dict] = []

        for idx in sample_idxs:
            row = df.iloc[idx]
            relevant = self._similarity_proxy_relevant(
                idx, vectors, titles, top_n=relevant_n, min_similarity=min_similarity
            )
            if len(relevant) < 1:
                continue

            try:
                # Use HybridRecommender directly
                recs_df = hybrid_recommender.get_recommendations(user_id, row["title"], top_n=k)
            except Exception as exc:
                logger.warning("Skipping '%s': %s", row["title"], exc)
                continue

            queries.append({"recommended": recs_df["title"].tolist(), "relevant": relevant})

        if not queries:
            raise RuntimeError("No valid query pairs produced.")

        mean_r = np.mean([len(q["relevant"]) for q in queries])
        logger.info(
            "Evaluating Hybrid over %d query pairs for user '%s' (mean |R| = %.2f)...",
            len(queries), user_id, mean_r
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