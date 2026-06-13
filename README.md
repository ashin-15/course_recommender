# Personalised Course Recommendation System

> ML-powered platform that recommends online courses based on interests, skills, experience level, and career goals.

---

## Project Structure

```
course-recommender/
├── data/                  
│   └── processed/
│       ├── courses.csv        ← Intermediate merged dataset
│       └── courses_final.csv  ← Final cleaned catalog (use this for recs)
├── models/                
│   └── embeddings.npy     ← Saved Sentence Transformer embeddings (cache)
├── notebooks/             
│   └── 01_eda.ipynb       
├── src/
│   ├── __init__.py
│   ├── preprocess.py          ← DataPreprocessor & final clean pipeline
│   ├── recommender.py         ← CourseRecommender (Legacy TF-IDF)
│   ├── semantic_recommender.py← SemanticRecommender (Sentence Transformers)
│   ├── ranker.py              ← HybridRanker (similarity + rating + popularity)
│   ├── evaluation.py          ← RecommendationEvaluator
│   └── learning_path.py       ← LearningPathGenerator
├── app.py                 ← Streamlit frontend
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

Run the preprocessing script to clean, merge, and normalise all four raw datasets into a single catalog:
```bash
python src/preprocess.py --input data/processed/courses.csv --output data/processed/courses_final.csv
```
This applies level normalisation, parses reviews/students, strips special characters/HTML, and runs a comprehensive catalog validation check.

---

## Quick Start

### CLI (Semantic Search)

Make sure your virtual environment is activated.

```bash
# 1. Fit the model and compute semantic embeddings (first run is slow, saves cached embeddings.npy)
python main.py --data-path data/processed/courses_final.csv --query "machine learning python" --save-model --evaluate

# 2. Subsequent queries load from cache instantly (< 0.1 seconds)
python main.py --data-path data/processed/courses_final.csv --query "deep learning pytorch"

# Find semantically similar courses to a specific title
python main.py --data-path data/processed/courses_final.csv --similar "Introduction to Python"

# Custom hybrid ranker weights
python main.py --data-path data/processed/courses_final.csv --query "data science" --w-sim 0.7 --w-rating 0.15 --w-pop 0.15
```

### Streamlit web app

To start the interactive UI:
```bash
python -m streamlit run app.py
```
> **Note**: Streamlit automatically loads the cached `embeddings.npy` file from `models/`.

---

## Architecture

```
courses_final.csv (Unified Course Catalog)
    │
    ▼
DataPreprocessor            # Level mapping, clean_text(), title/skills boosting
    │
    ▼
SemanticRecommender         # SentenceTransformer (all-MiniLM-L6-v2) -> 384-dim dense embeddings
    │                       # similarity_score = cosine_similarity(query_emb, course_embs)
    ▼
HybridRanker                # final = 0.6·sim_norm + 0.2·rating_score + 0.2·popularity_score
    │
    ├──▶ LearningPathGenerator   # Tiers curriculum: Beginner -> Intermediate -> Advanced
    │
    └──▶ RecommendationEvaluator # Category-proxy validation framework (Precision/Recall/NDCG)
```

---

## Recommendation Engine

### Semantic Vector Search
The system implements meaning-based search using **Sentence Transformers** to address the limitations of keyword matching (TF-IDF):
- **Model**: `all-MiniLM-L6-v2` (384-dimensional dense vectors).
- **Text Formulation**: `combined_text` features structured field boosting (`title x 4` + `skills x 3` + `category x 2` + `description x 1` + metadata) to guide semantic attention.
- **Smart Caching**: Generating embeddings for all 42k courses on CPU takes about 6-9 minutes. The pipeline automatically checks for and loads from `models/embeddings.npy` if the file exists and the shape matches the current dataset size, making subsequent initialisations instantaneous.

---

## Hybrid Ranking Formula

```
final_score = 0.6 × sim_norm + 0.2 × rating_score + 0.2 × popularity_score
```

- `sim_norm`         — cosine similarity (semantic), min-max normalised within result set
- `rating_score`     — normalised average platform rating (0–1)
- `popularity_score` — log-normalised review count (0–1)

Weights can be adjusted via `--w-sim`, `--w-rating`, `--w-pop` CLI flags.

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