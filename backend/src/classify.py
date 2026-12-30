"""TF-IDF + Logistic Regression classification for feedback type and category."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.clean import clean_single_text

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
TYPE_MODEL_PATH = MODELS_DIR / "type_model.joblib"
CATEGORY_MODEL_PATH = MODELS_DIR / "category_model.joblib"


def build_classifier_pipeline(max_features: int = 5000, C: float = 3.0) -> Pipeline:
    """Create a scikit-learn TF-IDF + LogisticRegression Pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_features,
                    sublinear_tf=True,
                    min_df=1,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def load_classifiers(
    type_path: Path | str = TYPE_MODEL_PATH,
    category_path: Path | str = CATEGORY_MODEL_PATH,
) -> tuple[Pipeline, Pipeline]:
    """Load trained type and category joblib pipelines from disk."""
    type_path = Path(type_path)
    category_path = Path(category_path)

    if not type_path.exists():
        raise FileNotFoundError(
            f"Type classifier not found at {type_path}. Run `python -m training.train` first."
        )
    if not category_path.exists():
        raise FileNotFoundError(
            f"Category classifier not found at {category_path}. Run `python -m training.train` first."
        )

    type_model: Pipeline = joblib.load(type_path)
    category_model: Pipeline = joblib.load(category_path)
    return type_model, category_model


def predict_batch(
    texts: Sequence[str],
    type_model: Pipeline,
    category_model: Pipeline,
    already_core: bool = False,
) -> list[dict[str, object]]:
    """Predict type and category (with confidence scores) for a batch of texts."""
    if not texts:
        return []

    inputs = (
        [str(t) for t in texts]
        if already_core
        else [clean_single_text(str(t))["core_text"] for t in texts]
    )

    type_probs = type_model.predict_proba(inputs)
    type_classes = type_model.classes_
    type_idx = np.argmax(type_probs, axis=1)

    cat_probs = category_model.predict_proba(inputs)
    cat_classes = category_model.classes_
    cat_idx = np.argmax(cat_probs, axis=1)

    results: list[dict[str, object]] = []
    for i in range(len(inputs)):
        results.append(
            {
                "type": str(type_classes[type_idx[i]]),
                "type_confidence": round(float(type_probs[i, type_idx[i]]), 4),
                "category": str(cat_classes[cat_idx[i]]),
                "category_confidence": round(float(cat_probs[i, cat_idx[i]]), 4),
            }
        )
    return results
