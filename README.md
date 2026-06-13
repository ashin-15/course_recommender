# Personalised Course Recommendation System

> ML-powered platform that recommends online courses based on interests, skills, experience level, and career goals.

---

## Project Structure

```
course-recommender/
├── data/                  ← put your CSV here
├── models/                ← auto-created; stores TF-IDF artefacts
├── notebooks/             ← EDA and experimentation
├── src/
│   ├── __init__.py
│   ├── preprocess.py      ← DataPreprocessor
│   ├── recommender.py     ← CourseRecommender (TF-IDF + cosine sim)
│   ├── ranker.py          ← HybridRanker (similarity + rating + popularity)
│   ├── evaluation.py      ← RecommendationEvaluator (P@K, R@K, F1, MAP, NDCG)
│   └── learning_path.py   ← LearningPathGenerator
├── app.py                 ← Streamlit frontend
├── main.py                ← CLI entry point
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone and enter the project
cd course-recommender

# 2. Activate virtual environment (if not already activated):
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies (using uv as per PRD)
uv pip install -r requirements.txt

# 4. Drop your dataset CSV into data/
#    Expected: data/courses.csv
#    Column names are auto-resolved — see DataPreprocessor.COLUMN_ALIASES
```

---

## Quick Start

Make sure your virtual environment is activated, or prefix commands with the virtual environment's python executable path (e.g., `.\.venv\Scripts\python` on Windows).

### CLI

```bash
# Full pipeline: recs + learning path + evaluation
python main.py \
  --data-path data/courses.csv \
  --query "machine learning python" \
  --path-goal "data science" \
  --evaluate

# Similar-course recommendations
python main.py --data-path data/courses.csv --similar "Python for Everybody"

# Custom ranker weights
python main.py --data-path data/courses.csv --w-sim 0.7 --w-rating 0.15 --w-pop 0.15

# Fit and save model to models/
python main.py --data-path data/courses.csv --save-model
```

### Streamlit app

To start the interactive web application, use the python module executor to run Streamlit. This avoids executable path resolution issues in some environments (like Windows `uv` trampoline):

```bash
python -m streamlit run app.py
```

---

## Architecture

```
CSV Dataset
    │
    ▼
DataPreprocessor          # clean, normalise, combined_text, score normalisation
    │
    ▼
CourseRecommender         # TF-IDF (unigrams + bigrams) → cosine similarity
    │                     # modes: recommend_by_query / recommend_similar
    ▼
HybridRanker              # final = 0.6·sim + 0.2·rating + 0.2·popularity
    │
    ├──▶ LearningPathGenerator   # tier by difficulty (Beginner/Int./Advanced)
    │
    └──▶ RecommendationEvaluator # P@K, R@K, F1@K, MAP@K, NDCG@K
```

---

## Recommendation Engine

**TF-IDF Hyperparameters** (`src/recommender.py`)

| Parameter     | Value         | Rationale                                     |
|---------------|---------------|-----------------------------------------------|
| `max_features`| 15 000        | Caps vocabulary; speeds up cosine computation |
| `ngram_range` | (1, 2)        | Captures "machine learning", "deep learning"  |
| `min_df`      | 2             | Removes one-off typos / noise tokens          |
| `sublinear_tf`| True          | log(1 + tf) — dampens very frequent terms     |

---

## Hybrid Ranking Formula

```
final_score = 0.6 × sim_norm + 0.2 × rating_score + 0.2 × popularity_score
```

- `sim_norm`         — cosine similarity, min-max normalised within result set
- `rating_score`     — normalised platform rating (0–1)
- `popularity_score` — log-normalised review count (0–1)

Weights are configurable via `--w-sim`, `--w-rating`, `--w-pop` CLI flags.

---

## Evaluation Metrics

| Metric        | PRD Target | Strategy                                    |
|---------------|------------|---------------------------------------------|
| Precision@10  | > 0.75     | Category-proxy (same-category = relevant)   |
| Recall@10     | > 0.70     | Category-proxy                              |
| F1@10         | > 0.72     | Harmonic mean of P@10 and R@10              |
| MAP@10        | > 0.75     | Mean Average Precision across sampled seeds |
| NDCG@10       | > 0.80     | Discounted cumulative gain, normalised      |

---

## Dataset Column Compatibility

The preprocessor auto-detects column names. Tested aliases include:

| Standard Name | Known Aliases                                                    |
|---------------|------------------------------------------------------------------|
| `title`       | course_title, name, course_name                                  |
| `description` | short_intro, summary, about, course_description                  |
| `category`    | subject, topic, domain, sub_category                             |
| `skills`      | skills_gained, tags, what_you_will_learn                         |
| `platform`    | site, provider, course_organization                              |
| `rating`      | course_rating, avg_rating, score                                 |
| `reviews`     | number_of_viewers, num_reviews, course_students_enrolled         |
| `difficulty`  | level, course_difficulty, skill_level, experience_level          |

---

## Future Enhancements

1. Sentence Transformer embeddings (replace TF-IDF)
2. FAISS vector index (replace brute-force cosine)
3. Collaborative filtering with real user interactions
4. LLM-powered learning advisor
5. Real-time recommendation updates
