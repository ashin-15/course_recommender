# Personalised Course Recommendation System

> ML-powered platform that recommends online courses using a Hybrid approach: Semantic Search (Sentence Transformers) + User-Based Collaborative Filtering (k-NN).

---

#WARNING
When first opening the deployment, it may take some time (7-8mins) to load the model and it's embeddings.

## Project Structure

```
course-recommender/
├── data/                  
│   ├── processed/
│   │   └── courses.csv                 ← Final cleaned catalog (use this for recs)
│   ├── interactions/
│   │   └── online_course_recommendation.csv ← Collaborative interactions data
│   └── mappings/
│       └── course_map.csv              ← Maps CF IDs to catalog titles
├── models/                
│   └── embeddings.npy                  ← Saved Sentence Transformer embeddings (cache)
├── src/
│   ├── __init__.py
│   ├── preprocess.py                   ← DataPreprocessor & final clean pipeline
│   ├── semantic_recommender.py         ← SemanticRecommender (Sentence Transformers)
│   ├── collaborative.py                ← CollaborativeRecommender (User-Based KNN via scikit-surprise)
│   ├── hybrid_recommender.py           ← Orchestrates Hybrid scoring (Semantic + CF + Rating + Pop)
│   ├── ranker.py                       ← HybridRanker (Semantic fallback ranking)
│   ├── evaluation.py                   ← RecommendationEvaluator
│   └── learning_path.py                ← LearningPathGenerator
├── app.py                              ← Streamlit frontend

├── main.py                ← CLI entry point
├── requirements.txt
├── uv.lock
├── pyproject.toml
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

# 3. Install dependencies (using uv)
uv pip install -r requirements.txt
```

---

## Preprocessing Pipeline

Already ran the preprocessing script to clean, merge, and normalise all four raw datasets into a single catalog:
```bash
.venv\Scripts\python src\preprocess.py
```
This applies level normalisation, parses reviews/students, strips special characters/HTML, and runs a comprehensive catalog validation check.

The raw datasets are removed.

---

## Quick Start

### CLI (Hybrid & Semantic Search)

Make sure your virtual environment is activated.

```bash
# 1. To make the embeddings and save the model
.venv\Scripts\python main.py --data-path data/processed/courses.csv --query "machine learning python" --save-model --evaluate

# 2. Pure Semantic Query (no user login)
.venv\Scripts\python main.py --query "machine learning python"

# 3. Hybrid Query (provides personalized collaborative score for 'user_84')
.venv\Scripts\python main.py --query "data science" --user-id "user_84"

# 4. Find semantically similar courses to a specific title
.venv\Scripts\python main.py --similar "Introduction to Python"

# 5. Custom hybrid ranker weights
.venv\Scripts\python main.py --query "data science" --user-id "user_84" --w-semantic 0.6 --w-collaborative 0.2 --w-rating 0.1 --w-pop 0.1
```

### Streamlit web app

To start the interactive UI:
```bash
.venv\Scripts\python -m streamlit run app.py
```
> **Note**: Streamlit automatically loads the cached `embeddings.npy` file from `models/`.

---

## Architecture

```
User Query + User ID
    │
    ├──▶ [Semantic Recommender] (SentenceTransformer: all-MiniLM-L6-v2)
    │        ↳ Retrieves Top 100 semantic candidates
    │
    └──▶ [Collaborative Recommender] (scikit-surprise User-Based KNN)
             ↳ Predicts rating scores based on historical interactions
    │
    ▼
[Hybrid Recommender]
    ↳ Normalizes and merges scores: 0.5·Semantic + 0.3·CF + 0.1·Rating + 0.1·Pop
    │
    ├──▶ Streamlit UI / CLI Output
    │
    ├──▶ [LearningPathGenerator] (Tiers curriculum: Beginner -> Intermediate -> Advanced)
    │
    └──▶ [RecommendationEvaluator] (Semantic Proxy & CF RMSE/MAE Evaluation)
```

---

## Recommendation Engine

### 1. Semantic Vector Search
The system implements meaning-based search using **Sentence Transformers**:
- **Model**: `all-MiniLM-L6-v2` (384-dimensional dense vectors).
- **Text Formulation**: `combined_text` features structured field boosting (`title x 4` + `skills x 3` + `category x 2` + `description x 1` + metadata).
- **Smart Caching**: Caches embeddings to `models/embeddings.npy` making subsequent initialisations instantaneous.

### 2. User-Based Collaborative Filtering (KNN)
The system leverages **scikit-surprise** to compute direct user-to-user similarities based on historical interaction data:
- **Model**: `KNNBasic(user_based=True)` using cosine similarity.
- Treats clicks/views as implicit feedback (rating=1.0).
- Gracefully handles cold-start users by falling back entirely to the Semantic pipeline.

---

## Hybrid Ranking Formula

```
final_score = 0.50 × semantic_score + 0.30 × collaborative_score + 0.10 × rating_score + 0.10 × popularity_score
```

- `semantic_score`      — cosine similarity (semantic), min-max normalised
- `collaborative_score` — predicted KNN rating based on user interactions, min-max normalised (0 for unseen users)
- `rating_score`        — normalised average platform rating (0–1)
- `popularity_score`    — log-normalised review count (0–1)

Weights can be adjusted via `--w-semantic`, `--w-collaborative`, `--w-rating`, `--w-pop` CLI flags.

---

## Evaluation Metrics

| Metric        | Target     | Strategy                                    |
|---------------|------------|---------------------------------------------|
| Precision@10  | > 0.75     | Category-proxy (same-category = relevant)   |
| Recall@10     | > 0.70     | Category-proxy                              |
| F1@10         | > 0.72     | Harmonic mean of P@10 and R@10              |
| MAP@10        | > 0.75     | Mean Average Precision across sampled seeds |
| NDCG@10       | > 0.80     | Discounted cumulative gain, normalised      |

*Offline validation uses a category proxy. It samples from courses containing standard categories, runs recommendations using their titles, and checks category alignment in the top-K recommendations.*

---

## Dataset Column Compatibility

The preprocessor auto-detects column names. Tested aliases include:

| Standard Name | Known Aliases                                                    |
|---------------|------------------------------------------------------------------|
| `title`       | course_title, name, course_name, course                          |
| `description` | short_intro, summary, about, course_description, prerequisites   |
| `category`    | subject, topic, domain, sub_category, subcategory                |
| `skills`      | skills_gained, tags, what_you_will_learn, associatedskills       |
| `platform`    | site, provider, course_organization                              |
| `rating`      | course_rating, avg_rating, score, average_rating                 |
| `reviews`     | number_of_viewers, num_reviews, reviewcount                      |
| `difficulty`  | level, course_difficulty, skill_level, experience_level          |

---

## Future Work

1. Incorporate real-time user feedback and behavioral signals.
2. Expand to multi-modal recommendations (video, articles, and certifications).
3. Leverage advanced deep learning models for even better personalization.
4. Explore cross-platform and global recommendation capabilities.
