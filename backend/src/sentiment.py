"""Batched sentiment analysis using cardiffnlp/twitter-roberta-base-sentiment-latest."""

from __future__ import annotations

from typing import Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SENTIMENT_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
_LABEL_MAP = {
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
    "label_0": "negative",
    "label_1": "neutral",
    "label_2": "positive",
}


class SentimentAnalyzer:
    """Loads the RoBERTa sentiment model once and runs fast batched inference."""

    def __init__(
        self,
        model_name: str = SENTIMENT_MODEL_NAME,
        max_length: int = 256,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {
            int(k): _LABEL_MAP.get(str(v).lower(), str(v).lower())
            for k, v in self.model.config.id2label.items()
        }

    def predict_batch(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> list[dict[str, object]]:
        """Run batched sentiment prediction returning label and confidence score."""
        if not texts:
            return []

        cleaned = [str(t).strip() if str(t).strip() else "neutral" for t in texts]
        results: list[dict[str, object]] = []

        with torch.inference_mode():
            for start in range(0, len(cleaned), batch_size):
                chunk = cleaned[start : start + batch_size]
                encoded = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()

                for prob_vec in probs:
                    best_idx = int(max(range(len(prob_vec)), key=lambda i: prob_vec[i]))
                    results.append(
                        {
                            "sentiment": self.id2label.get(best_idx, "neutral"),
                            "sentiment_score": round(float(prob_vec[best_idx]), 4),
                        }
                    )

        return results
