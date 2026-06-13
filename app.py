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


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

DISPLAY_COLS = ["title", "platform", "difficulty", "rating", "duration", "final_score"]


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
    model_ready = True
except Exception as e:
    st.error(f"Could not load data from `{data_path}`: {e}")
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
                raw = recommender.recommend_by_query(query, top_n=top_n * 3)
                ranked = ranker.rank(raw, top_n=top_n)

            st.subheader(f"Top {top_n} courses for: *{interests}*")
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
        col1, col2 = st.columns(2)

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

        # ── Evaluation ──────────────────────────────────────────────
        st.subheader("Model Evaluation (Category Proxy @ K=10)")
        if st.button("▶ Run Evaluation  (may take ~30 s)"):
            evaluator = RecommendationEvaluator()
            with st.spinner("Evaluating …"):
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
                    st.error(f"Evaluation error: {e}")
