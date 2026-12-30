"""
Train TF-IDF + Logistic Regression pipelines for `type` and `category`.

Guarantees:
  - Deduplicates on normalized core text BEFORE splitting so no duplicates leak across train/test.
  - Uses a stratified train/test split (random_state=42).
  - Writes data/train.csv and data/test.csv.
  - Saves models/type_model.joblib and models/category_model.joblib via joblib.
  - Prints evaluation metrics from training/evaluate.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.classify import (
    CATEGORY_MODEL_PATH,
    MODELS_DIR,
    TYPE_MODEL_PATH,
    build_classifier_pipeline,
)
from src.clean import clean_single_text
from training.evaluate import evaluate_models

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
DEFAULT_LABELED_CSV = DATA_DIR / "labeled_core.csv"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"


def prepare_and_split(
    labeled_csv: Path = DEFAULT_LABELED_CSV,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load labeled data, deduplicate on normalized core text, and create stratified split."""
    if not labeled_csv.exists():
        raise FileNotFoundError(
            f"Labeled dataset not found at {labeled_csv}. "
            "Run `python -m training.auto_label` first."
        )

    df = pd.read_csv(labeled_csv)
    required = {"text", "type", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Labeled CSV missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["text", "type", "category"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["type"] = df["type"].astype(str).str.strip().str.lower()
    df["category"] = df["category"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["type"] != "") & (df["category"] != "")].copy()

    # Clean & compute dedup key on core text
    cleaned_info = df["text"].map(clean_single_text)
    df["text"] = cleaned_info.map(lambda d: d["core_text"])
    df["norm_key"] = cleaned_info.map(lambda d: d["norm_key"])
    df = df[df["norm_key"] != ""].drop_duplicates(subset=["norm_key"], keep="first").reset_index(drop=True)

    # Filter out ultra-rare combined strata only for stratification fallback
    joint_key = df["type"] + "__" + df["category"]
    vc_joint = joint_key.value_counts()
    if (vc_joint >= 2).all():
        stratify_col = joint_key
    elif (df["category"].value_counts() >= 2).all():
        stratify_col = df["category"]
    else:
        stratify_col = df["type"]

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Hard assertion: ZERO duplicates across train/test split
    overlap = set(train_df["norm_key"]) & set(test_df["norm_key"])
    assert not overlap, f"Data leakage detected! {len(overlap)} overlapping keys across split."

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_CSV, index=False, encoding="utf-8")
    test_df.to_csv(TEST_CSV, index=False, encoding="utf-8")
    print(f"Saved deduplicated stratified split: train={len(train_df)}, test={len(test_df)}, overlap=0")
    return train_df, test_df


def train(
    labeled_csv: Path = DEFAULT_LABELED_CSV,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    train_df, test_df = prepare_and_split(
        labeled_csv=labeled_csv,
        test_size=test_size,
        random_state=random_state,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    type_model = build_classifier_pipeline(max_features=5000, C=3.0)
    type_model.fit(train_df["text"].tolist(), train_df["type"].tolist())
    joblib.dump(type_model, TYPE_MODEL_PATH)
    print(f"Saved type model -> {TYPE_MODEL_PATH}")

    category_model = build_classifier_pipeline(max_features=6000, C=4.0)
    category_model.fit(train_df["text"].tolist(), train_df["category"].tolist())
    joblib.dump(category_model, CATEGORY_MODEL_PATH)
    print(f"Saved category model -> {CATEGORY_MODEL_PATH}")

    print("\n--- Evaluation on held-out test split ---")
    metrics = evaluate_models(
        train_csv=TRAIN_CSV,
        test_csv=TEST_CSV,
        type_model_path=TYPE_MODEL_PATH,
        category_model_path=CATEGORY_MODEL_PATH,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train type and category TF-IDF classifiers.")
    parser.add_argument("--data", type=Path, default=DEFAULT_LABELED_CSV)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    train(args.data, args.test_size, args.random_state)


if __name__ == "__main__":
    main()
