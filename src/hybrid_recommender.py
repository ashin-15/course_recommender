"""
Hybrid Recommender Module.

Orchestrates the merging of Semantic Search and Collaborative Filtering
to generate a unified hybrid recommendation list.
"""

import logging
from typing import Dict, Optional, Any

import pandas as pd
import numpy as np

from .semantic_recommender import SemanticRecommender
from .collaborative import CollaborativeRecommender

logger = logging.getLogger(__name__)


class HybridRecommender:
    """
    Hybrid Recommender that combines Semantic Search, Collaborative Filtering,
    Course Ratings, and Popularity to generate recommendations.
    """

    def __init__(
        self,
        semantic_recommender: SemanticRecommender,
        collaborative_recommender: CollaborativeRecommender,
        course_map: Dict[str, str],
        w_semantic: float = 0.50,
        w_collaborative: float = 0.30,
        w_rating: float = 0.10,
        w_popularity: float = 0.10,
    ):
        """
        Initialize the HybridRecommender.
        
        Args:
            semantic_recommender: Fitted SemanticRecommender instance.
            collaborative_recommender: Fitted CollaborativeRecommender instance.
            course_map: Mapping from CF course_id to catalog title.
            w_semantic: Weight for semantic similarity score.
            w_collaborative: Weight for collaborative filtering score.
            w_rating: Weight for course rating score.
            w_popularity: Weight for course popularity score.
        """
        self.semantic_recommender = semantic_recommender
        self.collaborative_recommender = collaborative_recommender
        self.course_map = course_map
        
        # Reverse mapping for title to course_id lookup
        # Some titles may map to multiple course_ids or vice versa, we'll keep the first found.
        self.reverse_course_map = {title: cid for cid, title in course_map.items()}
        
        self.w_semantic = w_semantic
        self.w_collaborative = w_collaborative
        self.w_rating = w_rating
        self.w_popularity = w_popularity

        total = w_semantic + w_collaborative + w_rating + w_popularity
        if abs(total - 1.0) > 1e-6:
            logger.warning("Hybrid weights do not sum to 1.0 (Sum = %.4f).", total)

    def get_recommendations(self, user_id: Any, query: str, top_n: int = 10) -> pd.DataFrame:
        """
        Generate hybrid recommendations for a user and a query.
        
        Workflow:
          1. Semantic Search for top 100 candidate courses.
          2. Map candidate titles to collaborative course IDs.
          3. Predict collaborative scores for mapped courses.
          4. Normalize all scores to 0-1.
          5. Compute final hybrid score based on weights.
          6. Rank and return the top N.
          
        Args:
            user_id: The ID of the user requesting recommendations.
            query: The free-text semantic query.
            top_n: The number of recommendations to return.
            
        Returns:
            DataFrame of top N recommendations, sorted by final_score descending.
        """
        logger.info("Generating hybrid recommendations for user '%s' with query '%s'", user_id, query)
        
        # 1. Semantic Search (Top 100 candidates)
        candidates_df = self.semantic_recommender.recommend_by_query(query, top_n=100)
        
        if candidates_df.empty:
            logger.warning("Semantic search returned no candidates.")
            return candidates_df
            
        # 2 & 3. CF Scoring
        cf_scores = []
        is_existing_user = self.collaborative_recommender.user_exists(user_id)
        
        if not is_existing_user:
            logger.info("User '%s' not found in CF model (Cold-Start). Defaulting CF score to 0.", user_id)
            
        for _, row in candidates_df.iterrows():
            title = row["title"]
            course_id = self.reverse_course_map.get(title)
            
            score = 0.0
            if is_existing_user and course_id is not None:
                try:
                    score = self.collaborative_recommender.predict_score(user_id, course_id)
                except Exception as e:
                    logger.debug("Failed to predict CF score for user %s and course %s: %s", user_id, course_id, e)
                    
            cf_scores.append(score)
            
        candidates_df["collaborative_score_raw"] = cf_scores
        
        # 4. Normalize Scores
        sim = candidates_df.get("similarity_score", pd.Series(0.0, index=candidates_df.index))
        cf  = candidates_df["collaborative_score_raw"]
        rat = candidates_df.get("rating_score", pd.Series(0.0, index=candidates_df.index))
        pop = candidates_df.get("popularity_score", pd.Series(0.0, index=candidates_df.index))

        def min_max_norm(series: pd.Series) -> pd.Series:
            s_min, s_max = series.min(), series.max()
            if s_max > s_min:
                return (series - s_min) / (s_max - s_min)
            return series.clip(0, 1)

        sim_norm = min_max_norm(sim)
        cf_norm = min_max_norm(cf)
        rat_norm = rat.fillna(0.0).clip(0, 1) # assuming these are already 0-1 from preprocessor, but let's be safe
        pop_norm = pop.fillna(0.0).clip(0, 1)

        candidates_df["semantic_score"] = sim_norm
        candidates_df["collaborative_score"] = cf_norm

        # 5. Compute Final Score
        candidates_df["final_score"] = (
            self.w_semantic * sim_norm +
            self.w_collaborative * cf_norm +
            self.w_rating * rat_norm +
            self.w_popularity * pop_norm
        )
        
        # 6. Rank and return top N
        candidates_df = candidates_df.sort_values(by="final_score", ascending=False).reset_index(drop=True)
        return candidates_df.head(top_n)
