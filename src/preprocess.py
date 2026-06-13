"""
preprocess_final.py - Production-ready final preprocessing pipeline.

Covers all 9 audit phases:
  1. Data loading with correct dtypes
  2. Text column null -> empty string coercion
  3. Level/difficulty normalization (removing Degree/Course/Specialization outliers)
  4. Duplicate column sync (level and difficulty kept identical for compatibility)
  5. clean_text() applied to all text features
  6. Improved combined_text with title/skills boosting
  7. Recommender readiness checks
  8. Full validation report with READY = YES/NO
  9. Final CSV export

Usage:
    .venv\\Scripts\\python src\\preprocess_final.py
    .venv\\Scripts\\python src\\preprocess_final.py --input data/processed/courses.csv
                                                    --output data/processed/courses_final.csv
"""

import re
import logging
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TEXT_COLS = ["title", "description", "skills", "category", "institution", "instructor"]

LEVEL_NORMALIZATION_MAP = {
    # Beginner tier
    "Introductory":   "Beginner",
    "Beginner":       "Beginner",
    # Intermediate tier
    "Intermediate":   "Intermediate",
    # Advanced tier
    "Expert":         "Advanced",
    "Advanced":       "Advanced",
    # Mixed / multi-level
    "All Levels":     "Mixed",
    "Mixed":          "Mixed",
    # Unknown / default
    "Unknown":        "Unknown",
    # Outliers -> remap to Unknown
    "Degree":         "Unknown",
    "Course":         "Unknown",
    "Specialization": "Unknown",
}

VALID_LEVELS = {"Beginner", "Intermediate", "Advanced", "Mixed", "Unknown"}


# ---------------------------------------------------------------------------
# Phase 2: Text column fixes
# ---------------------------------------------------------------------------

def fix_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phase 2 - Text Column Fixes.

    - Replace NaN values with empty strings.
    - Cast to str type to eliminate mixed-type dtype warnings.
    - Strip residual whitespace.
    """
    for col in TEXT_COLS:
        if col not in df.columns:
            df[col] = ""
            continue
        df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def validate_text_nulls(df: pd.DataFrame):
    """Assert no nulls remain in text columns after fix_text_columns()."""
    null_counts = {col: int(df[col].isnull().sum()) for col in TEXT_COLS if col in df.columns}
    if any(v > 0 for v in null_counts.values()):
        logger.error("TEXT NULL CHECK FAILED: %s", null_counts)
        raise ValueError(f"Null values remain in text columns: {null_counts}")
    logger.info("TEXT NULL CHECK: PASSED - zero nulls across all text columns.")


# ---------------------------------------------------------------------------
# Phase 3: Level normalization
# ---------------------------------------------------------------------------

def normalize_levels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phase 3 - Level Normalization.

    Maps all known raw level strings to {Beginner, Intermediate, Advanced, Mixed, Unknown}.
    Any value not in the map is coerced to 'Unknown'.
    """
    df["level"] = (
        df["level"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .map(lambda v: LEVEL_NORMALIZATION_MAP.get(v, "Unknown"))
    )

    # Verify no invalid values slipped through
    invalid_mask = ~df["level"].isin(VALID_LEVELS)
    if invalid_mask.any():
        logger.warning(
            "Unexpected level values found and coerced to Unknown: %s",
            df.loc[invalid_mask, "level"].unique()
        )

    logger.info("LEVEL NORMALIZATION: COMPLETE")
    return df


def print_level_distribution(df: pd.DataFrame):
    """Print level distribution as a formatted table."""
    print("\n--- Level Distribution ---")
    counts = df["level"].value_counts()
    for lvl, cnt in counts.items():
        pct = 100.0 * cnt / len(df)
        print(f"  {lvl:<15}: {cnt:>6,}  ({pct:.1f}%)")


# ---------------------------------------------------------------------------
# Phase 4: Duplicate column sync
# ---------------------------------------------------------------------------

def sync_level_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phase 4 - Duplicate Column Analysis.

    Finding: 'level' and 'difficulty' are 100% identical (verified by audit).
    Decision: KEEP BOTH columns synced to the same normalized values.
    Reason: Downstream code (learning_path.py, app.py, main.py) references 'difficulty';
            removing it would break compatibility without refactoring all consumers.
    """
    are_identical = (df["level"] == df["difficulty"]).all()
    logger.info(
        "PHASE 4: level == difficulty across all rows: %s. Syncing difficulty to level.",
        are_identical
    )
    df["difficulty"] = df["level"]
    return df


# ---------------------------------------------------------------------------
# Phase 5: Production clean_text()
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Phase 5 - Production-quality text normalizer.

    Steps:
      1. Guard: return "" for non-string or empty input.
      2. Lowercase.
      3. Remove URLs (http/https/www).
      4. Remove HTML tags (<...>).
      5. Remove all non-alphanumeric characters (keep a-z, 0-9, space).
      6. Collapse multiple whitespace into a single space.
      7. Strip leading/trailing whitespace.
    """
    if not isinstance(text, str) or text == "":
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # strip URLs
    text = re.sub(r"<[^>]+>", " ", text)                  # strip HTML tags
    text = re.sub(r"[^a-z0-9\s]", " ", text)              # strip special chars
    text = re.sub(r"\s+", " ", text)                       # collapse spaces
    return text.strip()


def apply_text_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Apply clean_text() to all text feature columns (not platform or duration)."""
    clean_cols = ["title", "description", "skills", "category", "institution"]
    for col in clean_cols:
        if col in df.columns:
            df[col] = df[col].apply(clean_text)
    logger.info("PHASE 5: clean_text() applied to: %s", clean_cols)
    return df


# ---------------------------------------------------------------------------
# Phase 6: Improved combined_text
# ---------------------------------------------------------------------------

def build_combined_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phase 6 - Improved combined_text construction.

    Improvement over original flat concatenation:
      - Title repeated x4  (strongest match signal)
      - Skills repeated x3 (core semantic content)
      - Category repeated x2 (domain context)
      - Description x1      (adds breadth, lower weight)
      - Institution x1  (provider authority signal)
      - Level x1         (encodes difficulty context in the vector space)
      - Platform x1      (enables platform-filtered similarity queries)
    """
    title       = df["title"].astype(str)
    description = df.get("description", pd.Series("", index=df.index)).astype(str)
    skills      = df.get("skills", pd.Series("", index=df.index)).astype(str)
    category    = df.get("category", pd.Series("", index=df.index)).astype(str)
    institution = df.get("institution", pd.Series("", index=df.index)).astype(str)
    level       = df["level"].astype(str).str.lower()
    platform    = df["platform"].astype(str).str.lower()

    df["combined_text"] = (
        (title + " ") * 4 +
        (skills + " ") * 3 +
        (category + " ") * 2 +
        description + " " +
        institution + " " +
        level + " " +
        platform
    ).apply(lambda x: re.sub(r"\s+", " ", x).strip())

    logger.info("PHASE 6: combined_text rebuilt with boosted weights (title x4, skills x3, category x2).")
    return df


# ---------------------------------------------------------------------------
# Phase 7: Recommender readiness checks
# ---------------------------------------------------------------------------

def recommender_readiness_check(df: pd.DataFrame) -> list[str]:
    """
    Phase 7 - Recommender Readiness Check.

    Verifies all preconditions for:
      - TF-IDF vectorization
      - Cosine similarity
      - Hybrid ranking (similarity + rating_score + popularity_score)

    Returns a list of blocker strings. Empty list means READY.
    """
    blockers = []

    # combined_text must be non-null and non-empty
    null_ct  = int(df["combined_text"].isnull().sum())
    empty_ct = int((df["combined_text"].astype(str).str.strip() == "").sum())
    if null_ct > 0:
        blockers.append(f"combined_text has {null_ct} null rows.")
    if empty_ct > 0:
        blockers.append(f"combined_text has {empty_ct} empty rows.")

    # rating_score must be in [0, 1]
    if df["rating_score"].min() < 0 or df["rating_score"].max() > 1:
        blockers.append("rating_score out of [0,1] range.")

    # popularity_score must be in [0, 1]
    if df["popularity_score"].min() < 0 or df["popularity_score"].max() > 1:
        blockers.append("popularity_score out of [0,1] range.")

    # No NaN in hybrid ranking inputs
    for col in ["rating", "rating_score", "popularity_score"]:
        n = int(df[col].isnull().sum())
        if n > 0:
            blockers.append(f"'{col}' has {n} NaN values.")

    # Dataset large enough for TF-IDF (min_df=2 needs 2+ docs per term)
    if len(df) < 1000:
        blockers.append(f"Dataset too small for meaningful TF-IDF: {len(df)} rows.")

    # No duplicates on title+platform
    dups = int(df.duplicated(subset=["title", "platform"]).sum())
    if dups > 0:
        blockers.append(f"{dups} duplicate (title, platform) rows detected.")

    return blockers


# ---------------------------------------------------------------------------
# Phase 8: Full validation report
# ---------------------------------------------------------------------------

def print_validation_report(df: pd.DataFrame):
    """Phase 8 - Full Validation Report with READY = YES / NO verdict."""
    LINE = "=" * 56

    print(f"\n{LINE}")
    print("       COURSE CATALOG - FINAL VALIDATION REPORT")
    print(f"{LINE}\n")

    # Shape
    print(f"Dataset Shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")

    # Platform distribution
    print("--- Platform Distribution ---")
    for plat, cnt in df["platform"].value_counts().items():
        pct = 100.0 * cnt / len(df)
        print(f"  {plat:<12}: {cnt:>6,}  ({pct:.1f}%)")

    # Level distribution
    print_level_distribution(df)

    # Missing values
    print("\n--- Missing Values Report ---")
    null_s = df.isnull().sum()
    any_null = False
    for col, cnt in null_s.items():
        if cnt > 0:
            any_null = True
            pct = 100.0 * cnt / len(df)
            print(f"  [MISSING] {col:<20}: {cnt:>6,}  ({pct:.1f}%)")
    if not any_null:
        print("  [OK] No missing values in any column.")

    # Empty strings in text cols
    print("\n--- Empty String Counts (text columns) ---")
    for col in TEXT_COLS:
        n = int((df[col].astype(str).str.strip() == "").sum())
        marker = "[OK]  " if n == 0 else "[WARN]"
        pct = 100.0 * n / len(df)
        print(f"  {marker} {col:<18}: {n:>6,}  ({pct:.1f}%)")

    # Rating statistics
    print("\n--- Rating Statistics ---")
    for stat in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]:
        print(f"  {stat:<8}: {df['rating'].describe()[stat]:.4f}")

    # Reviews statistics
    print("\n--- Reviews Statistics ---")
    for stat in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]:
        print(f"  {stat:<8}: {df['reviews'].describe()[stat]:.1f}")

    # Duplicates
    dups = int(df.duplicated(subset=["title", "platform"]).sum())
    print(f"\n--- Duplicate Rows (title + platform) ---")
    marker = "[OK]  " if dups == 0 else "[FAIL]"
    print(f"  {marker} Count: {dups}")

    # Sample combined_text
    print("\n--- Sample combined_text (first 3 rows) ---")
    for i, val in enumerate(df["combined_text"].head(3), 1):
        print(f"  {i}. {str(val)[:130]}...")

    # Final readiness verdict
    blockers = recommender_readiness_check(df)
    print(f"\n{'-' * 56}")
    if blockers:
        print("  READY FOR RECOMMENDATION SYSTEM = NO")
        print("  Blockers:")
        for b in blockers:
            print(f"    [FAIL] {b}")
    else:
        print("  READY FOR RECOMMENDATION SYSTEM = YES")
        print("  All checks passed:")
        print("    [OK] combined_text: non-null and non-empty for all rows")
        print("    [OK] rating_score:  range [0.0, 1.0]")
        print("    [OK] popularity_score: range [0.0, 1.0]")
        print("    [OK] No NaN in rating / rating_score / popularity_score")
        print(f"    [OK] Dataset size: {len(df):,} courses (sufficient for TF-IDF)")
        print("    [OK] Zero duplicate (title, platform) pairs")
    print(f"{LINE}\n")


# ---------------------------------------------------------------------------
# Phase 9: Master pipeline entry point
# ---------------------------------------------------------------------------

def run_pipeline(input_path: str, output_path: str):
    """
    Phase 9 - Complete production preprocessing pipeline.

    Accepts either:
      (a) the merged intermediate courses.csv from preprocess.py
      (b) any re-pass of the already-cleaned catalog

    Steps:
      1. Load with explicit dtype=str for all text cols (suppresses dtype warnings)
      2. Fix text columns (NaN -> "" with guaranteed str cast)
      3. Normalize levels
      4. Sync difficulty column to normalized level
      5. Apply clean_text() to all text feature columns
      6. Rebuild combined_text with improved boosted weighting
      7. Recompute rating_score and popularity_score from clean numerics
      8. Run full validation report + readiness check
      9. Export final production CSV
    """
    logger.info("Loading: %s", input_path)
    text_dtypes = {
        col: str for col in
        TEXT_COLS + ["level", "difficulty", "duration", "platform", "combined_text"]
    }
    df = pd.read_csv(input_path, dtype=text_dtypes, low_memory=False)
    logger.info("Loaded: %d rows x %d columns", *df.shape)

    # Phase 2
    logger.info("Phase 2: Fixing text columns...")
    df = fix_text_columns(df)
    validate_text_nulls(df)

    # Phase 3
    logger.info("Phase 3: Normalizing levels...")
    df = normalize_levels(df)

    # Phase 4
    logger.info("Phase 4: Syncing level/difficulty...")
    df = sync_level_columns(df)

    # Phase 5
    logger.info("Phase 5: Applying clean_text()...")
    df = apply_text_cleaning(df)

    # Phase 6
    logger.info("Phase 6: Rebuilding combined_text...")
    df = build_combined_text(df)

    # Phase 7 - recompute numeric scores from clean data
    logger.info("Phase 7: Recomputing scores...")
    df["rating"]   = pd.to_numeric(df["rating"],   errors="coerce")
    df["reviews"]  = pd.to_numeric(df["reviews"],  errors="coerce").fillna(0.0)
    df["students"] = pd.to_numeric(df["students"], errors="coerce").fillna(0.0)

    # Rating: platform-level median imputation then global fallback
    global_median = df["rating"].median()
    df["rating"] = (
        df.groupby("platform")["rating"]
        .transform(lambda x: x.fillna(x.median()) if not x.isna().all() else x)
    )
    df["rating"] = df["rating"].fillna(global_median if not pd.isna(global_median) else 0.0)

    max_rating = df["rating"].max()
    df["rating_score"] = (
        (df["rating"] / max_rating).clip(0.0, 1.0) if max_rating > 0 else 0.0
    )

    log_reviews = np.log1p(df["reviews"])
    max_log = log_reviews.max()
    df["popularity_score"] = (
        (log_reviews / max_log).clip(0.0, 1.0) if max_log > 0 else 0.0
    )

    # Phase 8 - validation report
    print_validation_report(df)

    # Phase 9 - export
    FINAL_COLUMNS = [
        "title", "description", "skills", "category", "platform",
        "institution", "instructor", "rating", "reviews", "students",
        "level", "difficulty", "duration",
        "combined_text", "rating_score", "popularity_score"
    ]
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df[FINAL_COLUMNS].to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Final catalog saved: %s  (%d rows)", out_path, len(df))


# ---------------------------------------------------------------------------
# DataPreprocessor - backward-compatible class interface
#
# main.py and app.py use:
#   processor = DataPreprocessor(path)
#   processor.load().clean().engineer_features()
#   df = processor.get_dataframe()
#
# This shim wraps the new functional pipeline so no changes are needed
# in main.py, app.py, or src/__init__.py after the rename.
# ---------------------------------------------------------------------------

class DataPreprocessor:
    """
    Backward-compatible wrapper around the functional preprocessing pipeline.

    Supports the original chained API:
        DataPreprocessor(path).load().clean().engineer_features()

    Also supports multi-dataset catalog generation:
        DataPreprocessor("").preprocess_raw_data(raw_dir).clean().engineer_features()
    """

    # Expose COLUMN_ALIASES so any callers that reference it don't break
    COLUMN_ALIASES: dict[str, list[str]] = {
        "title":      ["title", "course_title", "name", "course_name", "course"],
        "description":["short_intro", "description", "course_description",
                       "intro", "summary", "about", "prerequisites"],
        "category":   ["category", "subject", "topic", "domain",
                       "sub_category", "subcategory"],
        "skills":     ["skills", "skills_gained", "skill", "tags",
                       "what_you_will_learn", "associatedskills"],
        "platform":   ["platform", "site", "source", "provider",
                       "course_organization", "partner", "institution"],
        "rating":     ["rating", "course_rating", "avg_rating",
                       "average_rating", "score"],
        "reviews":    ["reviews", "number_of_viewers", "num_reviews", "review_count",
                       "number_of_reviews", "viewers", "reviewcount"],
        "students":   ["students", "student_count", "enrolled",
                       "course_students_enrolled"],
        "difficulty": ["level", "difficulty", "difficulty_level",
                       "course_difficulty", "skill_level", "experience_level"],
        "duration":   ["duration", "course_time", "hours",
                       "time_to_complete", "length"],
        "instructor": ["instructor", "author", "teacher"],
        "url":        ["url", "link", "course_url"],
    }

    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Chainable pipeline methods
    # ------------------------------------------------------------------

    def load(self) -> "DataPreprocessor":
        """Load a preprocessed CSV from disk (already-merged catalog)."""
        logger.info("Loading dataset from %s", self.data_path)
        text_dtypes = {
            col: str for col in
            TEXT_COLS + ["level", "difficulty", "duration", "platform", "combined_text"]
        }
        self.df = pd.read_csv(self.data_path, dtype=text_dtypes, low_memory=False)
        logger.info("Loaded %d rows | columns: %s", len(self.df), list(self.df.columns))
        return self

    def preprocess_raw_data(self, raw_dir: str | Path) -> "DataPreprocessor":
        """
        Load and merge the four raw CSV datasets into a unified catalog.
        Call this instead of load() when building the catalog from scratch.
        """
        raw_dir = Path(raw_dir)
        logger.info("Preprocessing raw datasets from %s", raw_dir)

        coursera   = pd.read_csv(raw_dir / "coursera.csv")
        udemy      = pd.read_csv(raw_dir / "udemy.csv")
        edx        = pd.read_csv(raw_dir / "edx.csv")
        skillshare = pd.read_csv(raw_dir / "skillshare.csv")

        logger.info(
            "Loaded raw shapes: Coursera %s, Udemy %s, edX %s, Skillshare %s",
            coursera.shape, udemy.shape, edx.shape, skillshare.shape
        )

        coursera_clean = pd.DataFrame({
            "title": coursera["course"], "description": "",
            "skills": coursera["skills"], "category": "",
            "platform": "Coursera", "institution": coursera["partner"],
            "instructor": "", "rating": coursera["rating"],
            "reviews": coursera["reviewcount"], "students": np.nan,
            "level": coursera["level"], "duration": coursera["duration"]
        })
        udemy_clean = pd.DataFrame({
            "title": udemy["title"], "description": udemy["description"],
            "skills": "", "category": "",
            "platform": "Udemy", "institution": "",
            "instructor": udemy["instructor"], "rating": udemy["rating"],
            "reviews": udemy["reviewcount"], "students": np.nan,
            "level": udemy["level"], "duration": udemy["duration"]
        })
        edx_clean = pd.DataFrame({
            "title": edx["title"], "description": edx["prerequisites"],
            "skills": edx["associatedskills"], "category": edx["subject"],
            "platform": "edX", "institution": edx["institution"],
            "instructor": "", "rating": np.nan,
            "reviews": np.nan, "students": np.nan,
            "level": edx["level"], "duration": np.nan
        })
        skillshare_clean = pd.DataFrame({
            "title": skillshare["title"], "description": "",
            "skills": "", "category": "",
            "platform": "Skillshare", "institution": "",
            "instructor": skillshare["instructor"], "rating": np.nan,
            "reviews": np.nan, "students": skillshare["students"],
            "level": "Unknown", "duration": skillshare["duration"]
        })

        self.df = pd.concat(
            [coursera_clean, udemy_clean, edx_clean, skillshare_clean],
            ignore_index=True
        )
        logger.info("Merged dataset raw shape: %s", self.df.shape)
        return self

    def clean(self) -> "DataPreprocessor":
        """Run all cleaning phases: text fixes, level normalization, numeric parsing."""
        if self.df is None:
            raise RuntimeError("No data. Call load() or preprocess_raw_data() first.")

        # Text columns
        self.df = fix_text_columns(self.df)
        validate_text_nulls(self.df)

        # Level normalization + difficulty sync
        self.df = normalize_levels(self.df)
        if "difficulty" not in self.df.columns:
            self.df["difficulty"] = self.df["level"]
        else:
            self.df = sync_level_columns(self.df)

        # Skills: clean Coursera JSON-style formatting
        if "skills" in self.df.columns:
            self.df["skills"] = self.df["skills"].apply(_clean_skills_raw)

        # Apply clean_text
        self.df = apply_text_cleaning(self.df)

        # Numeric parsing
        self.df["rating"]   = pd.to_numeric(self.df.get("rating"),   errors="coerce")
        self.df["reviews"]  = pd.to_numeric(self.df.get("reviews"),  errors="coerce").fillna(0.0)
        self.df["students"] = pd.to_numeric(self.df.get("students"), errors="coerce").fillna(0.0)

        # Rating imputation: platform median, then global median
        global_median = self.df["rating"].median()
        self.df["rating"] = (
            self.df.groupby("platform")["rating"]
            .transform(lambda x: x.fillna(x.median()) if not x.isna().all() else x)
        )
        self.df["rating"] = self.df["rating"].fillna(
            global_median if not pd.isna(global_median) else 0.0
        )

        # Drop empty titles and deduplicate on title+platform
        self.df = self.df[self.df["title"].astype(str).str.strip() != ""]
        self.df.drop_duplicates(subset=["title", "platform"], keep="first", inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        logger.info("After cleaning: %d courses", len(self.df))
        return self

    def engineer_features(self) -> "DataPreprocessor":
        """Build combined_text and compute rating_score / popularity_score."""
        if self.df is None:
            raise RuntimeError("No data. Call clean() first.")

        self.df = build_combined_text(self.df)

        max_rating = self.df["rating"].max()
        self.df["rating_score"] = (
            (self.df["rating"] / max_rating).clip(0.0, 1.0) if max_rating > 0 else 0.0
        )

        log_reviews = np.log1p(self.df["reviews"].astype(float))
        max_log = log_reviews.max()
        self.df["popularity_score"] = (
            (log_reviews / max_log).clip(0.0, 1.0) if max_log > 0 else 0.0
        )

        logger.info("Feature engineering complete.")
        return self

    def get_dataframe(self) -> pd.DataFrame:
        """Return a copy of the processed DataFrame."""
        return self.df.copy()


def _clean_skills_raw(x) -> str:
    """Strip Coursera JSON-style skill braces: {"Python","SQL"} -> Python SQL."""
    if not isinstance(x, str) or x == "":
        return ""
    x = re.sub(r'[\{\}\[\]\"]', '', x)
    x = x.replace(',', ' ')
    return re.sub(r'\s+', ' ', x).strip()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Final production preprocessing pipeline for course recommendation system"
    )
    parser.add_argument(
        "--input",
        default="data/processed/courses.csv",
        help="Input CSV path"
    )
    parser.add_argument(
        "--output",
        default="data/processed/courses_final.csv",
        help="Output CSV path for production catalog"
    )
    args = parser.parse_args()
    run_pipeline(args.input, args.output)
