"""Semantic issue grouping using sentence-transformers/all-MiniLM-L6-v2 embeddings."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class IssueGrouper:
    """Encodes comments with MiniLM and groups semantically similar issues."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        distance_threshold: float = 0.45,
    ) -> None:
        self.model_name = model_name
        self.distance_threshold = distance_threshold
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Return L2-normalized float32 embeddings for the input texts."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        emb = self.model.encode(
            [str(t) for t in texts],
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(emb, dtype=np.float32)

    def cluster_embeddings(
        self,
        embeddings: np.ndarray,
        distance_threshold: float | None = None,
    ) -> np.ndarray:
        """Cluster normalized embeddings using cosine AgglomerativeClustering."""
        n = len(embeddings)
        if n == 0:
            return np.array([], dtype=int)
        if n == 1:
            return np.array([0], dtype=int)

        thresh = self.distance_threshold if distance_threshold is None else distance_threshold
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=thresh,
        )
        return clustering.fit_predict(embeddings)

    def group_texts(
        self,
        texts: Sequence[str],
        distance_threshold: float | None = None,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode and cluster texts, returning (cluster_labels, embeddings)."""
        embeddings = self.encode(texts, batch_size=batch_size)
        labels = self.cluster_embeddings(embeddings, distance_threshold=distance_threshold)
        return labels, embeddings


def pick_representative_title(
    texts: Sequence[str],
    embeddings: np.ndarray | None = None,
    max_len: int = 96,
) -> str:
    """Pick the comment closest to the cluster centroid as a concise issue title."""
    if not texts:
        return "Untitled Issue"
    if len(texts) == 1 or embeddings is None or len(embeddings) != len(texts):
        title = str(texts[0]).strip()
    else:
        centroid = embeddings.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        sims = embeddings @ centroid
        best_idx = int(np.argmax(sims))
        title = str(texts[best_idx]).strip()

    title = " ".join(title.split())
    if len(title) > max_len:
        title = title[: max_len - 3].rstrip() + "..."
    return title
