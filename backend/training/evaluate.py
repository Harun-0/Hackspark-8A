"""Evaluate saved type and category classifiers on the held-out test split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.classify import CATEGORY_MODEL_PATH, TYPE_MODEL_PATH
from src.clean import clean_single_text

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
DEFAULT_TRAIN_CSV = DATA_DIR / "train.csv"
DEFAULT_TEST_CSV = DATA_DIR / "test.csv"


def _evaluate_task(
    name: str,
    model,
    texts: list[str],
    y_true: list[str],
) -> dict[str, Any]:
    y_pred = list(model.predict(texts))
    labels = sorted(set(y_true) | set(y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print(f"\n=== {name.upper()} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
    print("Confusion Matrix (rows=true, cols=pred):")
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print(cm_df.to_string())

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_models(
    train_csv: Path = DEFAULT_TRAIN_CSV,
    test_csv: Path = DEFAULT_TEST_CSV,
    type_model_path: Path = TYPE_MODEL_PATH,
    category_model_path: Path = CATEGORY_MODEL_PATH,
) -> dict[str, Any]:
    test_df = pd.read_csv(test_csv)
    test_texts = test_df["text"].astype(str).tolist()
    test_keys = set(
        test_df["norm_key"].astype(str)
        if "norm_key" in test_df.columns
        else test_df["text"].map(lambda s: clean_single_text(str(s))["norm_key"])
    )

    overlap_count = 0
    if train_csv.exists() and train_csv.stat().st_size > 0:
        train_df = pd.read_csv(train_csv)
        train_keys = set(
            train_df["norm_key"].astype(str)
            if "norm_key" in train_df.columns
            else train_df["text"].map(lambda s: clean_single_text(str(s))["norm_key"])
        )
        overlap = train_keys & test_keys
        overlap_count = len(overlap)
        print(f"Split leakage check: train/test overlap = {overlap_count}")
        assert overlap_count == 0, f"Found {overlap_count} duplicates across train/test split!"

    type_model = joblib.load(type_model_path)
    category_model = joblib.load(category_model_path)

    type_metrics = _evaluate_task("type", type_model, test_texts, test_df["type"].astype(str).tolist())
    cat_metrics = _evaluate_task("category", category_model, test_texts, test_df["category"].astype(str).tolist())

    return {
        "test_rows": int(len(test_df)),
        "train_test_overlap": overlap_count,
        "type": type_metrics,
        "category": cat_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained feedback classifiers.")
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--type-model", type=Path, default=TYPE_MODEL_PATH)
    parser.add_argument("--category-model", type=Path, default=CATEGORY_MODEL_PATH)
    args = parser.parse_args()
    evaluate_models(args.train_csv, args.test_csv, args.type_model, args.category_model)


if __name__ == "__main__":
    main()
