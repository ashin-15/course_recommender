r"""
app.py — Streamlit frontend for the Course Recommendation System.

Pages:
  1. 🏠 Home           — user inputs (interests, level, goal)
  2. 🎯 Recommendations — top-N ranked courses
  3. 🗺️  Learning Path  — ordered beginner→advanced curriculum
  4. 📊 Analytics       — evaluation metrics + dataset stats

Run:
    .venv\Scripts\python -m streamlit run app.py
"""

import argparse
import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import streamlit as st

from src import (
    DataPreprocessor,
    CourseRecommender,
    HybridRanker,
    RecommendationEvaluator,
    LearningPathGenerator,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Course Recommender",
    page_icon="🎓",
    layout="wide",
)

# ──────────────────────────────────────────────────────────────────────
# Data / Model loading (cached)
# ──────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading and preprocessing dataset …")
def load_data(data_path: str) -> pd.DataFrame:
    proc = DataPreprocessor(data_path)
    proc.load().clean().engineer_features()
    return proc.get_dataframe()


@st.cache_resource(show_spinner="Fitting semantic recommender …")
def load_recommender(data_path: str) -> tuple[CourseRecommender, HybridRanker]:
    df = load_data(data_path)
    rec = CourseRecommender(df)
    rec.fit()
    ranker = HybridRanker()
    return rec, ranker

@st.cache_resource(show_spinner="Fitting collaborative recommender …")
def load_hybrid(_semantic_recommender: CourseRecommender, interactions_path: str, course_map_path: str):
    from src.collaborative import load_interactions, load_course_mapping, CollaborativeRecommender
    from src.hybrid_recommender import HybridRecommender
    
    interactions_df = load_interactions(interactions_path)
    course_map = load_course_mapping(course_map_path)
    
    cf_recommender = CollaborativeRecommender()
    cf_recommender.fit(interactions_df)
    
    hybrid_recommender = HybridRecommender(
        semantic_recommender=_semantic_recommender,
        collaborative_recommender=cf_recommender,
        course_map=course_map,
        w_semantic=0.50,
        w_collaborative=0.30,
        w_rating=0.10,
        w_popularity=0.10
    )
    return hybrid_recommender, cf_recommender, interactions_df


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

DISPLAY_COLS = ["title", "platform", "difficulty", "rating", "duration", "semantic_score", "collaborative_score", "final_score"]


def show_course_table(df: pd.DataFrame):
    cols = [c for c in DISPLAY_COLS if c in df.columns]
    styled = df[cols].reset_index(drop=True)
    styled.index += 1
    if "final_score" in styled.columns:
        styled["final_score"] = styled["final_score"].map("{:.4f}".format)
    st.dataframe(styled, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────
# Sidebar — data path + nav
# ──────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🎓 Course Recommender")
    data_path = st.text_input("Dataset path", value="data/processed/courses.csv")
    interactions_path = st.text_input("Interactions path", value="data/interactions/online_course_recommendation.csv")
    course_map_path = st.text_input("Course map path", value="data/mappings/course_map.csv")
    
    st.divider()
    user_id = st.text_input("User ID (Optional)", placeholder="e.g. U001", help="Enter User ID for personalized collaborative recommendations.")
    
    st.divider()
    page = st.radio(
        "Navigate",
        ["🏠 Home", "🎯 Recommendations", "🗺️ Learning Path", "📊 Analytics"],
    )

# ──────────────────────────────────────────────────────────────────────
# Load model (once)
# ──────────────────────────────────────────────────────────────────────

try:
    df = load_data(data_path)
    recommender, ranker = load_recommender(data_path)
    hybrid_recommender, cf_recommender, interactions_df = load_hybrid(recommender, interactions_path, course_map_path)
    model_ready = True
except Exception as e:
    st.error(f"Could not load models or data: {e}")
    model_ready = False

# ──────────────────────────────────────────────────────────────────────
# Pages
# ──────────────────────────────────────────────────────────────────────

if page == "🏠 Home":
    st.title("🏠 Personalised Course Recommender")
    st.markdown(
        "Discover the best online courses tailored to **your** interests, "
        "skill level, and career goals — powered by Sentence Transformers + hybrid ranking."
    )
    if model_ready:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Courses", f"{len(df):,}")
        with col2:
            st.metric("Platforms", df["platform"].nunique() if "platform" in df.columns else "—")
        with col3:
            st.metric(
                "Categories",
                df["category"].nunique() if "category" in df.columns else "—"
            )
        st.info("👈 Use the sidebar to navigate to Recommendations or Learning Path.")


elif page == "🎯 Recommendations":
    st.title("🎯 Course Recommendations")
    if model_ready:
        with st.form("rec_form"):
            interests = st.text_input(
                "Interests / skills",
                placeholder="e.g. machine learning, python, neural networks",
            )
            level = st.selectbox(
                "Your level",
                ["Any", "Beginner", "Intermediate", "Advanced"],
            )
            top_n = st.slider("Number of results", 5, 20, 10)
            submitted = st.form_submit_button("🔍 Find Courses")

        if submitted and interests:
            query = interests
            if level != "Any":
                query += f" {level.lower()}"

            with st.spinner("Fetching recommendations …"):
                if user_id:
                    ranked = hybrid_recommender.get_recommendations(user_id, query, top_n=top_n)
                    mode = "Hybrid (Semantic + Collaborative)" if cf_recommender.user_exists(user_id) else "Hybrid (Cold-Start / Pure Semantic)"
                else:
                    raw = recommender.recommend_by_query(query, top_n=top_n * 3)
                    ranked = ranker.rank(raw, top_n=top_n)
                    mode = "Pure Semantic"

            st.subheader(f"Top {top_n} courses for: *{interests}*")
            st.caption(f"Recommendation Mode: **{mode}**")
            show_course_table(ranked)


elif page == "🗺️ Learning Path":
    st.title("🗺️ Learning Path Generator")
    if model_ready:
        with st.form("path_form"):
            goal = st.text_input(
                "Learning goal",
                placeholder="e.g. become a data scientist, learn web development",
            )
            n_per_level = st.slider("Courses per level", 2, 5, 3)
            gen_btn = st.form_submit_button("🚀 Generate Path")

        if gen_btn and goal:
            with st.spinner("Building your learning path …"):
                path_gen = LearningPathGenerator(df, recommender, ranker)
                path = path_gen.generate(goal, n_per_level=n_per_level)

            emojis = {"Beginner": "🌱", "Intermediate": "📈", "Advanced": "🚀"}
            for level, courses in path.items():
                st.subheader(f"{emojis.get(level, '📚')} {level}")
                if courses:
                    show_course_table(pd.DataFrame(courses))
                else:
                    st.write("*No courses found for this level.*")


elif page == "📊 Analytics":
    st.title("📊 Analytics")
    if model_ready:
        # ── Dataset statistics ──────────────────────────────────────
        st.subheader("Dataset Overview")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.write("**Category Distribution**")
            if "category" in df.columns:
                cat_counts = df["category"].value_counts().head(15)
                st.bar_chart(cat_counts)

        with col2:
            st.write("**Difficulty Distribution**")
            if "difficulty" in df.columns:
                diff_counts = df["difficulty"].value_counts()
                st.bar_chart(diff_counts)
                
        with col3:
            st.write("**Collaborative Dataset**")
            if interactions_df is not None:
                n_users = interactions_df["user_id"].nunique()
                n_courses = interactions_df["course_id"].nunique()
                n_interactions = len(interactions_df)
                sparsity = 100.0 * (1 - (n_interactions / (n_users * n_courses))) if n_users > 0 else 0
                st.metric("CF Users", f"{n_users:,}")
                st.metric("CF Courses", f"{n_courses:,}")
                st.metric("Interactions", f"{n_interactions:,}")
                st.metric("Sparsity", f"{sparsity:.2f}%")

        # ── Evaluation ──────────────────────────────────────────────
        st.subheader("Model Evaluation")
        
        tab1, tab2 = st.tabs(["Semantic (Category Proxy)", "Collaborative (RMSE / MAE)"])
        
        with tab1:
            if st.button("▶ Run Semantic Evaluation"):
                evaluator = RecommendationEvaluator()
                with st.spinner("Evaluating Semantic ..."):
                    try:
                        metrics = evaluator.evaluate_category_proxy(
                            df, recommender, ranker, k=10, n_samples=200
                        )
                        from src.evaluation import METRIC_TARGETS
    
                        rows = []
                        for metric, value in metrics.items():
                            target = METRIC_TARGETS.get(metric, None)
                            status = ("✓ Pass" if value >= target else "✗ Fail") if target else "—"
                            rows.append(
                                {"Metric": metric, "Score": round(value, 4),
                                 "Target": target or "—", "Status": status}
                            )
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)
                    except Exception as e:
                        st.error(f"Semantic Evaluation error: {e}")

        with tab2:
            if st.button("▶ Run Collaborative Evaluation"):
                with st.spinner("Running 3-fold Cross Validation ..."):
                    try:
                        from surprise.model_selection import cross_validate
                        from surprise import Reader, Dataset
                        
                        reader = Reader(rating_scale=(1.0, 1.0))
                        data = Dataset.load_from_df(
                            interactions_df[["user_id", "course_id", "rating"]], 
                            reader
                        )
                        
                        cv_results = cross_validate(
                            cf_recommender.model, data, measures=['RMSE', 'MAE'], cv=3, verbose=False
                        )
                        
                        rmse = cv_results['test_rmse'].mean()
                        mae = cv_results['test_mae'].mean()
                        
                        rows = [
                            {"Metric": "RMSE (Root Mean Squared Error)", "Score": round(rmse, 4)},
                            {"Metric": "MAE (Mean Absolute Error)", "Score": round(mae, 4)}
                        ]
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)
                    except Exception as e:
                        st.error(f"Collaborative Evaluation error: {e}")
