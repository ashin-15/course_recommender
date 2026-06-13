"""
Collaborative Filtering Module.

Provides loaders for interaction datasets and course mappings,
as well as a CollaborativeRecommender utilizing scikit-surprise SVD.
"""

import os
import logging
from typing import Dict, List, Tuple, Any

import pandas as pd
from surprise import KNNBasic, Dataset, Reader

logger = logging.getLogger(__name__)


def load_interactions(path: str) -> pd.DataFrame:
    """
    Load user-course interactions from a CSV file.
    
    Treats every interaction as implicit feedback by generating rating=1.
    
    Args:
        path: Path to the interactions CSV file.
        
    Returns:
        DataFrame containing user_id, course_id, and rating.
        
    Raises:
        FileNotFoundError: If the interactions file does not exist.
        ValueError: If required columns ('user_id', 'course_id') are missing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Interactions file not found: {path}")

    logger.info("Loading interactions from %s", path)
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Failed to read interactions CSV: {e}")

    if "user_id" not in df.columns or "course_id" not in df.columns:
        raise ValueError(
            f"Interactions file must contain 'user_id' and 'course_id'. "
            f"Found: {list(df.columns)}"
        )

    # Generate implicit feedback rating of 1 for all interactions
    df["rating"] = 1.0
    
    logger.info(
        "Loaded %d interactions with %d unique users and %d unique courses",
        len(df), df["user_id"].nunique(), df["course_id"].nunique()
    )
    return df


def load_course_mapping(path: str) -> Dict[str, str]:
    """
    Load the course ID to title mapping.
    
    Args:
        path: Path to the course mapping CSV file.
        
    Returns:
        Dictionary mapping course_id to title.
    """
    mapping: Dict[str, str] = {}
    if not os.path.exists(path):
        logger.warning("Course mapping file not found at %s. Returning empty mapping.", path)
        return mapping

    logger.info("Loading course mapping from %s", path)
    try:
        df = pd.read_csv(path)
        if "course_id" not in df.columns or "title" not in df.columns:
            logger.warning("Course mapping file missing 'course_id' or 'title'. Returning empty mapping.")
            return mapping
            
        mapping = dict(zip(df["course_id"].astype(str), df["title"].astype(str)))
        logger.info("Loaded %d course mappings.", len(mapping))
    except Exception as e:
        logger.warning("Failed to parse course mapping file: %s", e)

    return mapping


class CollaborativeRecommender:
    """Collaborative Filtering Recommender using User-Based KNN."""

    def __init__(self, k: int = 40, min_k: int = 1, sim_options: dict = None):
        """
        Initialize the Collaborative Recommender.
        
        Args:
            k: The (max) number of neighbors to take into account.
            min_k: The minimum number of neighbors to take into account.
            sim_options: A dictionary of options for the similarity measure.
        """
        if sim_options is None:
            sim_options = {'name': 'cosine', 'user_based': True}
        self.model = KNNBasic(k=k, min_k=min_k, sim_options=sim_options, random_state=42)
        self.trainset = None

    def fit(self, interactions_df: pd.DataFrame) -> "CollaborativeRecommender":
        """
        Train the KNN model on the interactions dataset.
        
        Args:
            interactions_df: DataFrame containing user_id, course_id, and rating.
            
        Returns:
            The fitted CollaborativeRecommender instance.
        """
        logger.info("Fitting CollaborativeRecommender ...")
        # Reader specifically expects a rating scale. Since we use implicit 1.0, scale is [1, 1].
        reader = Reader(rating_scale=(1.0, 1.0))
        
        # Load the dataset from the DataFrame
        data = Dataset.load_from_df(
            interactions_df[["user_id", "course_id", "rating"]], 
            reader
        )
        
        # Build full trainset
        self.trainset = data.build_full_trainset()
        
        # Train model
        self.model.fit(self.trainset)
        logger.info("CollaborativeRecommender fitted successfully.")
        return self

    def user_exists(self, user_id: Any) -> bool:
        """
        Check if a user exists in the training set (to handle cold starts).
        
        Args:
            user_id: The ID of the user.
            
        Returns:
            True if the user exists, False otherwise.
        """
        if self.trainset is None:
            return False
            
        try:
            # trainset.to_inner_uid raises ValueError if inner id doesn't exist
            self.trainset.to_inner_uid(user_id)
            return True
        except ValueError:
            return False

    def predict_score(self, user_id: Any, course_id: Any) -> float:
        """
        Predict the score for a specific user and course.
        
        Args:
            user_id: The ID of the user.
            course_id: The ID of the course.
            
        Returns:
            The predicted rating (float).
        """
        if self.trainset is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
            
        # r_ui is the true rating (unknown here, so we can pass 0.0 or None)
        # est is the estimated rating returned by the prediction
        pred = self.model.predict(uid=user_id, iid=course_id, r_ui=0.0)
        return pred.est

    def recommend(self, user_id: Any, course_ids: List[Any], top_n: int = 10) -> List[Tuple[Any, float]]:
        """
        Recommend courses for a user from a candidate list.
        
        Args:
            user_id: The ID of the user.
            course_ids: A list of candidate course IDs to score.
            top_n: Number of recommendations to return.
            
        Returns:
            List of (course_id, score) tuples sorted by score descending.
        """
        if self.trainset is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
            
        predictions = []
        for cid in course_ids:
            score = self.predict_score(user_id, cid)
            predictions.append((cid, score))
            
        # Sort descending by score
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:top_n]
