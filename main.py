"""
main.py — CLI entry point for the Course Recommendation System.

Examples
--------
# Basic run (personalized recs + learning path + evaluation)
python main.py --data-path data/processed/courses.csv --query "machine learning python" \\
               --path-goal "data science" --evaluate

# Find courses similar to a specific course
python main.py --data-path data/processed/courses.csv --similar "Introduction to Python"

# Save model artifacts to disk after fitting
python main.py --data-path data/processed/courses.csv --save-model

# Adjust hybrid ranker weights
python main.py --data-path data/processed/courses.csv --w-sim 0.7 --w-rating 0.15 --w-pop 0.15
"""

import argparse
import logging
import os
import sys

# Ensure the project root is on sys.path so `src` always resolves to
# the local package, even if another `src` is installed site-wide.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Avoid UnicodeEncodeError on Windows command line when printing emojis/unicode
if sys.platform.startswith("win"):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")

import pandas as pd

from src import (
    DataPreprocessor,
    HybridRanker,
    RecommendationEvaluator,
    LearningPathGenerator,
)
from src.semantic_recommender import SemanticRecommender as CourseRecommender
from src.collaborative import load_interactions, load_course_mapping, CollaborativeRecommender
from src.hybrid_recommender import HybridRecommender

# ──────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Columns shown in recommendation tables
DISPLAY_COLS = ["title", "platform", "difficulty", "rating", "duration", "semantic_score", "collaborative_score", "final_score"]


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def print_recommendations(df: pd.DataFrame, heading: str):
    cols = [c for c in DISPLAY_COLS if c in df.columns]
    if not cols:
        cols = list(df.columns[:6])
    print(f"\n{heading}")
    print("=" * 72)
    for i, row in df[cols].iterrows():
        print(f"  {i + 1:>2}. {row.get('title', 'N/A')}")
        details = []
        for col in ["platform", "difficulty", "rating", "duration", "semantic_score", "collaborative_score", "final_score"]:
            if col in row and row[col] not in ("", None):
                val = f"{row[col]:.4f}" if "score" in col else row[col]
                details.append(f"{col}: {val}")
        print(f"      {' | '.join(details)}")
    print()


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace):

    # ── 1. Preprocess ───────────────────────────────────────────────
    logger.info("Step 1 / 4 — Preprocessing")
    processor = DataPreprocessor(args.data_path)
    processor.load().clean().engineer_features()
    df = processor.get_dataframe()
    logger.info("Dataset ready: %d courses", len(df))

    # ── 2. Fit recommender ──────────────────────────────────────────
    logger.info("Step 2 / 4 — Fitting recommender")
    recommender = CourseRecommender(df, models_dir="models")
    recommender.fit()

    if args.save_model:
        recommender.save()
        logger.info("Model artifacts saved.")

    # ── 3. Fit collaborative recommender ────────────────────────────
    logger.info("Step 3 / 5 — Fitting collaborative recommender")
    interactions_df = load_interactions(args.interactions_path)
    course_map = load_course_mapping(args.course_map_path)
    cf_recommender = CollaborativeRecommender()
    cf_recommender.fit(interactions_df)

    # ── 4. Build ranker & hybrid recommender ────────────────────────────
    # For the semantic ranker, redistribute collaborative weight into similarity to ensure sum is 1.0
    ranker = HybridRanker(
        w_similarity=args.w_semantic + args.w_collaborative,
        w_rating=args.w_rating,
        w_popularity=args.w_pop,
    )
    hybrid_recommender = HybridRecommender(
        semantic_recommender=recommender,
        collaborative_recommender=cf_recommender,
        course_map=course_map,
        w_semantic=args.w_semantic,
        w_collaborative=args.w_collaborative,
        w_rating=args.w_rating,
        w_popularity=args.w_pop,
    )
    logger.info("Hybrid Recommender ready.")

    # ── 5a. Personalized recommendations ────────────────────────────
    if args.query:
        logger.info("Step 5 / 5 — Personalized recommendations")
        if args.user_id:
            logger.info("Using Hybrid Recommender for user_id: '%s'", args.user_id)
            ranked = hybrid_recommender.get_recommendations(args.user_id, args.query, top_n=args.top_n)
        else:
            logger.info("No user_id provided. Using pure Semantic Recommender.")
            raw = recommender.recommend_by_query(args.query, top_n=30)
            ranked = ranker.rank(raw, top_n=args.top_n)
            
        print_recommendations(ranked, f"Top {args.top_n} Recommendations for: '{args.query}'")

    # ── 4b. Similar-course recommendations ──────────────────────────
    if args.similar:
        logger.info("Finding similar courses to: '%s'", args.similar)
        raw_sim = recommender.recommend_similar(args.similar, top_n=30)
        ranked_sim = ranker.rank(raw_sim, top_n=10)
        print_recommendations(ranked_sim, f"Courses similar to: '{args.similar}'")

    # ── 4c. Learning path ───────────────────────────────────────────
    if args.path_goal:
        logger.info("Generating learning path for: '%s'", args.path_goal)
        path_gen = LearningPathGenerator(df, recommender, ranker)
        path = path_gen.generate(args.path_goal, n_per_level=3)
        print(path_gen.display(path))

    # ── 5d. Evaluation ──────────────────────────────────────────────
    if args.evaluate:
        logger.info("Step 5 / 5 — Running evaluation")
        evaluator = RecommendationEvaluator()
        try:
            logger.info("--- Semantic Evaluation ---")
            metrics = evaluator.evaluate_category_proxy(
                df,
                recommender,
                ranker,
                k=10,
                n_samples=args.eval_samples,
            )
            evaluator.print_report(metrics, k=10)
        except RuntimeError as exc:
            logger.error("Evaluation failed: %s", exc)


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Personalised Course Recommendation System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset
    parser.add_argument(
        "--data-path", default="data/processed/courses.csv",
        help="Path to the courses CSV file"
    )

    # Collaborative Data
    parser.add_argument(
        "--interactions-path", default="data/interactions/online_course_recommendation.csv",
        help="Path to the user-course interactions CSV file"
    )
    parser.add_argument(
        "--course-map-path", default="data/mappings/course_map.csv",
        help="Path to the course mapping CSV file"
    )

    # Recommendations
    parser.add_argument(
        "--user-id", default=None,
        help="User ID for collaborative filtering context"
    )
    parser.add_argument(
        "--query", default="machine learning python",
        help="Free-text query for personalized recommendations"
    )
    parser.add_argument(
        "--similar", default=None,
        help="Course title to find similar courses for"
    )
    parser.add_argument(
        "--top-n", type=int, default=10,
        help="Number of results to display"
    )

    # Learning path
    parser.add_argument(
        "--path-goal", default="data science",
        help="Goal/domain for learning path generation"
    )

    # Ranker weights
    parser.add_argument("--w-semantic",    type=float, default=0.50, help="Semantic weight")
    parser.add_argument("--w-collaborative", type=float, default=0.30, help="Collaborative weight")
    parser.add_argument("--w-rating", type=float, default=0.10, help="Rating weight")
    parser.add_argument("--w-pop",    type=float, default=0.10, help="Popularity weight")

    # Evaluation
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Run offline evaluation framework"
    )
    parser.add_argument(
        "--eval-samples", type=int, default=200,
        help="Number of seed courses for evaluation"
    )

    # Persistence
    parser.add_argument(
        "--save-model", action="store_true",
        help="Save fitted semantic recommender embeddings to models/"
    )

    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
