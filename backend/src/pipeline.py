"""End-to-end feedback analysis pipeline with CSV-only persistence."""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.actions import (
    compute_age_days,
    compute_priority,
    get_template,
    validate_status,
)
from src.classify import (
    CATEGORY_MODEL_PATH,
    TYPE_MODEL_PATH,
    load_classifiers,
    predict_batch,
)
from src.clean import clean_dataframe, clean_single_text
from src.group import EMBEDDING_MODEL_NAME, IssueGrouper, pick_representative_title
from src.sentiment import SENTIMENT_MODEL_NAME, SentimentAnalyzer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROCESSED_CSV_PATH = DATA_DIR / "processed.csv"
ISSUES_CSV_PATH = DATA_DIR / "issues.csv"

PROCESSED_COLUMNS = [
    "Feedback_ID",
    "text",
    "clean_text",
    "core_text",
    "norm_key",
    "Date_Time",
    "Department",
    "type",
    "type_confidence",
    "category",
    "category_confidence",
    "sentiment",
    "sentiment_score",
    "issue_id",
    "issue_title",
    "status",
    "priority_score",
    "priority_level",
    "owner",
    "suggested_action",
]

ISSUES_COLUMNS = [
    "issue_id",
    "title",
    "category",
    "dominant_type",
    "dominant_sentiment",
    "frequency",
    "age_days",
    "priority_score",
    "priority_level",
    "owner",
    "suggested_action",
    "status",
    "departments",
    "earliest_date",
    "latest_date",
]


@dataclass
class ModelBundle:
    """Container holding all ML models loaded once at application startup."""

    type_model: Pipeline
    category_model: Pipeline
    sentiment_analyzer: SentimentAnalyzer
    grouper: IssueGrouper
    issue_centroids: dict[str, np.ndarray] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


def load_models(
    type_path: Path | str = TYPE_MODEL_PATH,
    category_path: Path | str = CATEGORY_MODEL_PATH,
    sentiment_model_name: str = SENTIMENT_MODEL_NAME,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    distance_threshold: float = 0.45,
) -> ModelBundle:
    """Load all classifiers, sentiment model, and embedding model once."""
    type_model, category_model = load_classifiers(type_path, category_path)
    sentiment_analyzer = SentimentAnalyzer(model_name=sentiment_model_name)
    grouper = IssueGrouper(
        model_name=embedding_model_name,
        distance_threshold=distance_threshold,
    )
    return ModelBundle(
        type_model=type_model,
        category_model=category_model,
        sentiment_analyzer=sentiment_analyzer,
        grouper=grouper,
    )


def _dominant_value(values: list[str], default: str) -> str:
    counts = Counter(v for v in values if v)
    if not counts:
        return default
    return counts.most_common(1)[0][0]


def _build_issues_from_processed(
    df: pd.DataFrame,
    embeddings: np.ndarray | None = None,
    existing_statuses: dict[str, str] | None = None,
    existing_titles: dict[str, str] | None = None,
    reference_time: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Aggregate comment-level rows into issue-level records with priority & templates."""
    if df.empty:
        return pd.DataFrame(columns=ISSUES_COLUMNS), {}

    statuses = existing_statuses or {}
    titles = existing_titles or {}
    issue_rows: list[dict[str, Any]] = []
    centroids: dict[str, np.ndarray] = {}

    for issue_id, grp in df.groupby("issue_id", sort=True):
        idxs = grp.index.to_list()
        sub_emb = (
            embeddings[idxs]
            if embeddings is not None and len(embeddings) == len(df)
            else None
        )
        if sub_emb is not None and len(sub_emb) > 0:
            c = sub_emb.mean(axis=0)
            norm = np.linalg.norm(c)
            if norm > 0:
                c = c / norm
            centroids[str(issue_id)] = c.astype(np.float32)

        core_texts = grp["core_text"].fillna(grp["text"]).astype(str).tolist()
        if sub_emb is not None:
            title = pick_representative_title(core_texts, sub_emb)
        else:
            title = titles.get(str(issue_id)) or pick_representative_title(core_texts, None)
        category = _dominant_value(grp["category"].astype(str).tolist(), "Campus Life & Welfare")
        types = grp["type"].astype(str).tolist()
        sentiments = grp["sentiment"].astype(str).tolist()
        dom_type = _dominant_value(types, "complaint")
        dom_sent = _dominant_value(sentiments, "neutral")
        dates = grp["Date_Time"].astype(str).tolist()
        age_days = compute_age_days(dates, reference_time=reference_time)
        status = statuses.get(str(issue_id), _dominant_value(grp["status"].astype(str).tolist(), "open"))
        if status not in ("open", "in_progress", "resolved"):
            status = "open"

        priority_score, priority_level = compute_priority(
            frequency=len(grp),
            types=types,
            sentiments=sentiments,
            age_days=age_days,
            status=status,
        )
        template = get_template(category)
        depts = sorted({str(d) for d in grp["Department"].dropna().tolist() if str(d).strip()})
        parsed_dates = [d for d in dates if d and d.lower() != "nan"]
        earliest = min(parsed_dates) if parsed_dates else ""
        latest = max(parsed_dates) if parsed_dates else ""

        issue_rows.append(
            {
                "issue_id": str(issue_id),
                "title": title,
                "category": category,
                "dominant_type": dom_type,
                "dominant_sentiment": dom_sent,
                "frequency": int(len(grp)),
                "age_days": age_days,
                "priority_score": priority_score,
                "priority_level": priority_level,
                "owner": template["owner"],
                "suggested_action": template["action"],
                "status": status,
                "departments": ", ".join(depts),
                "earliest_date": earliest,
                "latest_date": latest,
            }
        )

    issues_df = pd.DataFrame(issue_rows, columns=ISSUES_COLUMNS)
    issues_df = issues_df.sort_values(
        by=["priority_score", "frequency", "issue_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return issues_df, centroids


def _sync_issue_fields_to_comments(processed_df: pd.DataFrame, issues_df: pd.DataFrame) -> pd.DataFrame:
    """Copy computed issue metadata back onto each row in processed.csv."""
    if processed_df.empty or issues_df.empty:
        return processed_df

    issue_map = issues_df.set_index("issue_id").to_dict(orient="index")
    out = processed_df.copy()
    out["issue_title"] = out["issue_id"].map(lambda i: issue_map[i]["title"])
    out["status"] = out["issue_id"].map(lambda i: issue_map[i]["status"])
    out["priority_score"] = out["issue_id"].map(lambda i: issue_map[i]["priority_score"])
    out["priority_level"] = out["issue_id"].map(lambda i: issue_map[i]["priority_level"])
    out["owner"] = out["issue_id"].map(lambda i: issue_map[i]["owner"])
    out["suggested_action"] = out["issue_id"].map(lambda i: issue_map[i]["suggested_action"])
    return out[PROCESSED_COLUMNS]


def _save_csvs(
    processed_df: pd.DataFrame,
    issues_df: pd.DataFrame,
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> None:
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    issues_path.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(processed_path, index=False, encoding="utf-8")
    issues_df.to_csv(issues_path, index=False, encoding="utf-8")


def load_stored_data(
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed comments and issues tables from CSV storage."""
    if processed_path.exists() and processed_path.stat().st_size > 0:
        processed_df = pd.read_csv(processed_path, dtype={"Feedback_ID": str, "issue_id": str})
        for col in PROCESSED_COLUMNS:
            if col not in processed_df.columns:
                processed_df[col] = ""
    else:
        processed_df = pd.DataFrame(columns=PROCESSED_COLUMNS)

    if issues_path.exists() and issues_path.stat().st_size > 0:
        issues_df = pd.read_csv(issues_path, dtype={"issue_id": str})
        for col in ISSUES_COLUMNS:
            if col not in issues_df.columns:
                issues_df[col] = ""
    elif not processed_df.empty:
        issues_df, _ = _build_issues_from_processed(processed_df)
    else:
        issues_df = pd.DataFrame(columns=ISSUES_COLUMNS)

    return processed_df, issues_df


def _ensure_centroids(bundle: ModelBundle, processed_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build in-memory issue centroids from processed.csv if missing (e.g., after restart)."""
    if bundle.issue_centroids or processed_df.empty:
        return bundle.issue_centroids

    core_texts = processed_df["core_text"].fillna(processed_df["text"]).astype(str).tolist()
    emb = bundle.grouper.encode(core_texts)
    centroids: dict[str, np.ndarray] = {}
    for issue_id, grp in processed_df.groupby("issue_id"):
        sub = emb[grp.index.to_list()]
        c = sub.mean(axis=0)
        norm = np.linalg.norm(c)
        if norm > 0:
            c = c / norm
        centroids[str(issue_id)] = c.astype(np.float32)
    bundle.issue_centroids = centroids
    return centroids


def run_batch_pipeline(
    raw_df: pd.DataFrame,
    bundle: ModelBundle,
    text_col: str | None = None,
    sentiment_batch_size: int = 32,
    embedding_batch_size: int = 64,
    distance_threshold: float | None = None,
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> dict[str, Any]:
    """
    Run the full pipeline on a batch DataFrame:
      clean -> classify -> sentiment -> group -> actions -> save CSVs.
    """
    t0 = time.perf_counter()
    raw_count = int(len(raw_df))

    cleaned_df = clean_dataframe(raw_df, text_col=text_col, deduplicate=True, dedup_on_core=True)
    cleaned_count = int(len(cleaned_df))
    dropped_total = raw_count - cleaned_count

    if cleaned_df.empty:
        empty_proc = pd.DataFrame(columns=PROCESSED_COLUMNS)
        empty_iss = pd.DataFrame(columns=ISSUES_COLUMNS)
        with bundle.lock:
            bundle.issue_centroids = {}
            _save_csvs(empty_proc, empty_iss, processed_path, issues_path)
        return {
            "raw_rows": raw_count,
            "processed_rows": 0,
            "duplicates_or_empty_removed": dropped_total,
            "issues_created": 0,
            "processing_seconds": round(time.perf_counter() - t0, 3),
        }

    core_texts = cleaned_df["core_text"].astype(str).tolist()

    # Step 2: Classify type & category
    cls_results = predict_batch(
        core_texts,
        bundle.type_model,
        bundle.category_model,
        already_core=True,
    )

    # Step 3: Batched sentiment analysis
    sent_results = bundle.sentiment_analyzer.predict_batch(
        core_texts, batch_size=sentiment_batch_size
    )

    # Step 4: Embed & cluster similar issues
    cluster_labels, embeddings = bundle.grouper.group_texts(
        core_texts,
        distance_threshold=distance_threshold,
        batch_size=embedding_batch_size,
    )

    # Assign stable human-readable issue IDs ordered by cluster size (largest first)
    label_counts = Counter(int(lbl) for lbl in cluster_labels)
    ordered_labels = [lbl for lbl, _ in label_counts.most_common()]
    label_to_issue_id = {lbl: f"ISS-{idx + 1:03d}" for idx, lbl in enumerate(ordered_labels)}

    processed_df = cleaned_df[["Feedback_ID", "text", "clean_text", "core_text", "norm_key", "Date_Time", "Department"]].copy()
    processed_df["type"] = [r["type"] for r in cls_results]
    processed_df["type_confidence"] = [r["type_confidence"] for r in cls_results]
    processed_df["category"] = [r["category"] for r in cls_results]
    processed_df["category_confidence"] = [r["category_confidence"] for r in cls_results]
    processed_df["sentiment"] = [r["sentiment"] for r in sent_results]
    processed_df["sentiment_score"] = [r["sentiment_score"] for r in sent_results]
    processed_df["issue_id"] = [label_to_issue_id[int(lbl)] for lbl in cluster_labels]
    processed_df["status"] = "open"
    processed_df["issue_title"] = ""
    processed_df["priority_score"] = 0.0
    processed_df["priority_level"] = "low"
    processed_df["owner"] = ""
    processed_df["suggested_action"] = ""
    processed_df = processed_df.reset_index(drop=True)

    # Step 5: Priority, owner & action recommendations
    issues_df, centroids = _build_issues_from_processed(processed_df, embeddings=embeddings)
    processed_df = _sync_issue_fields_to_comments(processed_df, issues_df)

    # Step 6: Save CSV storage
    with bundle.lock:
        bundle.issue_centroids = centroids
        _save_csvs(processed_df, issues_df, processed_path, issues_path)

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "raw_rows": raw_count,
        "processed_rows": cleaned_count,
        "duplicates_or_empty_removed": dropped_total,
        "issues_created": int(len(issues_df)),
        "processing_seconds": elapsed,
    }


def analyze_single_comment(
    text: str,
    bundle: ModelBundle,
    department: str = "General",
    date_time: str | None = None,
    similarity_threshold: float = 0.55,
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> dict[str, Any]:
    """Analyze a single comment, assign it to an existing or new issue, and persist to CSV."""
    cleaned = clean_single_text(text)
    if len(cleaned["clean_text"]) < 3 or not cleaned["norm_key"]:
        raise ValueError("Comment must contain at least 3 valid non-noise characters.")

    core = cleaned["core_text"]
    ts = date_time or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    dept = (department or "General").strip() or "General"

    cls_res = predict_batch([core], bundle.type_model, bundle.category_model, already_core=True)[0]
    sent_res = bundle.sentiment_analyzer.predict_batch([core], batch_size=1)[0]
    emb = bundle.grouper.encode([core], batch_size=1)[0]

    with bundle.lock:
        processed_df, issues_df = load_stored_data(processed_path, issues_path)
        centroids = _ensure_centroids(bundle, processed_df)

        # Match against existing issue centroids (prefer same predicted category)
        issue_cat_map = (
            dict(zip(issues_df["issue_id"].astype(str), issues_df["category"].astype(str)))
            if not issues_df.empty
            else {}
        )
        best_issue_id: str | None = None
        best_sim = -1.0
        best_score = -1.0
        for iid, centroid in centroids.items():
            sim = float(np.dot(emb, centroid))
            same_cat = issue_cat_map.get(iid) == cls_res["category"]
            required = similarity_threshold if same_cat else min(0.75, similarity_threshold + 0.15)
            score = sim + (0.05 if same_cat else 0.0)
            if sim >= required and score > best_score:
                best_score = score
                best_sim = sim
                best_issue_id = iid

        if best_issue_id is not None:
            issue_id = best_issue_id
            matched_existing = True
        else:
            # Allocate next sequential ISS-XXX id
            existing_nums = []
            for iid in issues_df["issue_id"].astype(str).tolist() if not issues_df.empty else []:
                if iid.startswith("ISS-") and iid[4:].isdigit():
                    existing_nums.append(int(iid[4:]))
            next_num = max(existing_nums, default=0) + 1
            issue_id = f"ISS-{next_num:03d}"
            matched_existing = False

        # Generate next Feedback_ID
        next_fb = len(processed_df) + 1
        feedback_id = f"FB{next_fb:04d}"

        new_row = {
            "Feedback_ID": feedback_id,
            "text": text.strip(),
            "clean_text": cleaned["clean_text"],
            "core_text": core,
            "norm_key": cleaned["norm_key"],
            "Date_Time": ts,
            "Department": dept,
            "type": cls_res["type"],
            "type_confidence": cls_res["type_confidence"],
            "category": cls_res["category"],
            "category_confidence": cls_res["category_confidence"],
            "sentiment": sent_res["sentiment"],
            "sentiment_score": sent_res["sentiment_score"],
            "issue_id": issue_id,
            "issue_title": "",
            "status": "open",
            "priority_score": 0.0,
            "priority_level": "low",
            "owner": "",
            "suggested_action": "",
        }

        updated_processed = pd.concat(
            [processed_df, pd.DataFrame([new_row], columns=PROCESSED_COLUMNS)],
            ignore_index=True,
        )

        # Preserve statuses and representative titles of all existing issues
        existing_statuses = (
            dict(zip(issues_df["issue_id"].astype(str), issues_df["status"].astype(str)))
            if not issues_df.empty
            else {}
        )
        existing_titles = (
            dict(zip(issues_df["issue_id"].astype(str), issues_df["title"].astype(str)))
            if not issues_df.empty
            else {}
        )
        existing_statuses.setdefault(issue_id, "open")

        # Update centroid for the matched/new issue
        if matched_existing and issue_id in centroids:
            old_count = int((processed_df["issue_id"] == issue_id).sum()) if not processed_df.empty else 0
            new_c = (centroids[issue_id] * old_count + emb) / (old_count + 1)
            norm = np.linalg.norm(new_c)
            if norm > 0:
                new_c = new_c / norm
            centroids[issue_id] = new_c.astype(np.float32)
        else:
            centroids[issue_id] = emb.astype(np.float32)

        updated_issues, _ = _build_issues_from_processed(
            updated_processed,
            embeddings=None,
            existing_statuses=existing_statuses,
            existing_titles=existing_titles,
        )
        updated_processed = _sync_issue_fields_to_comments(updated_processed, updated_issues)
        bundle.issue_centroids = centroids
        _save_csvs(updated_processed, updated_issues, processed_path, issues_path)

        issue_record = updated_issues[updated_issues["issue_id"] == issue_id].iloc[0].to_dict()

    return {
        "feedback_id": feedback_id,
        "text": text.strip(),
        "clean_text": cleaned["clean_text"],
        "department": dept,
        "date_time": ts,
        "type": cls_res["type"],
        "type_confidence": cls_res["type_confidence"],
        "category": cls_res["category"],
        "category_confidence": cls_res["category_confidence"],
        "sentiment": sent_res["sentiment"],
        "sentiment_score": sent_res["sentiment_score"],
        "issue_id": issue_id,
        "matched_existing_issue": matched_existing,
        "similarity_score": round(max(0.0, best_sim), 4) if best_issue_id else 0.0,
        "priority_score": float(issue_record["priority_score"]),
        "priority_level": str(issue_record["priority_level"]),
        "owner": str(issue_record["owner"]),
        "suggested_action": str(issue_record["suggested_action"]),
        "status": str(issue_record["status"]),
    }


def get_issues_with_comments(
    status: str | None = None,
    category: str | None = None,
    priority_level: str | None = None,
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> list[dict[str, Any]]:
    """Return issues sorted by priority (descending) along with their source comments."""
    processed_df, issues_df = load_stored_data(processed_path, issues_path)
    if issues_df.empty:
        return []

    filtered = issues_df.copy()
    if status:
        valid = validate_status(status)
        filtered = filtered[filtered["status"].astype(str).str.lower() == valid]
    if category:
        filtered = filtered[filtered["category"].astype(str).str.lower() == category.strip().lower()]
    if priority_level:
        filtered = filtered[
            filtered["priority_level"].astype(str).str.lower() == priority_level.strip().lower()
        ]

    filtered["priority_score"] = pd.to_numeric(filtered["priority_score"], errors="coerce").fillna(0.0)
    filtered["frequency"] = pd.to_numeric(filtered["frequency"], errors="coerce").fillna(0).astype(int)
    filtered["age_days"] = pd.to_numeric(filtered["age_days"], errors="coerce").fillna(0.0)
    filtered = filtered.sort_values(
        by=["priority_score", "frequency", "issue_id"],
        ascending=[False, False, True],
    )

    comments_by_issue: dict[str, list[dict[str, Any]]] = {}
    if not processed_df.empty:
        for iid, grp in processed_df.groupby("issue_id"):
            comments_by_issue[str(iid)] = [
                {
                    "feedback_id": str(row.get("Feedback_ID", "")),
                    "text": str(row.get("text", "")),
                    "clean_text": str(row.get("clean_text", "")),
                    "department": str(row.get("Department", "General")),
                    "date_time": str(row.get("Date_Time", "")),
                    "type": str(row.get("type", "")),
                    "category": str(row.get("category", "")),
                    "sentiment": str(row.get("sentiment", "")),
                    "sentiment_score": float(row.get("sentiment_score", 0.0) or 0.0),
                }
                for row in grp.to_dict(orient="records")
            ]

    output: list[dict[str, Any]] = []
    for row in filtered.to_dict(orient="records"):
        iid = str(row["issue_id"])
        output.append(
            {
                "issue_id": iid,
                "title": str(row.get("title", "")),
                "category": str(row.get("category", "")),
                "dominant_type": str(row.get("dominant_type", "")),
                "dominant_sentiment": str(row.get("dominant_sentiment", "")),
                "frequency": int(row.get("frequency", 0)),
                "age_days": float(row.get("age_days", 0.0)),
                "priority_score": float(row.get("priority_score", 0.0)),
                "priority_level": str(row.get("priority_level", "low")),
                "owner": str(row.get("owner", "")),
                "suggested_action": str(row.get("suggested_action", "")),
                "status": str(row.get("status", "open")),
                "departments": [d.strip() for d in str(row.get("departments", "")).split(",") if d.strip()],
                "earliest_date": str(row.get("earliest_date", "")),
                "latest_date": str(row.get("latest_date", "")),
                "comments": comments_by_issue.get(iid, []),
            }
        )
    return output


def get_stats(
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> dict[str, Any]:
    """Return aggregate counts by type, category, sentiment, and status."""
    processed_df, issues_df = load_stored_data(processed_path, issues_path)

    def _counts(df: pd.DataFrame, col: str) -> dict[str, int]:
        if df.empty or col not in df.columns:
            return {}
        vc = df[col].fillna("unknown").astype(str).value_counts()
        return {str(k): int(v) for k, v in vc.items()}

    return {
        "total_comments": int(len(processed_df)),
        "total_issues": int(len(issues_df)),
        "by_type": _counts(processed_df, "type"),
        "by_category": _counts(processed_df, "category"),
        "by_sentiment": _counts(processed_df, "sentiment"),
        "by_status": _counts(issues_df, "status"),
    }


def update_issue_status(
    issue_id: str,
    new_status: str,
    lock: threading.Lock | None = None,
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> dict[str, Any]:
    """Update an issue's status, recompute its priority, and persist to CSV."""
    valid_status = validate_status(new_status)

    def _apply() -> dict[str, Any]:
        processed_df, issues_df = load_stored_data(processed_path, issues_path)
        if issues_df.empty or issue_id not in issues_df["issue_id"].astype(str).values:
            raise KeyError(f"Issue '{issue_id}' not found.")

        existing_statuses = dict(
            zip(issues_df["issue_id"].astype(str), issues_df["status"].astype(str))
        )
        existing_titles = dict(
            zip(issues_df["issue_id"].astype(str), issues_df["title"].astype(str))
        )
        existing_statuses[issue_id] = valid_status

        updated_issues, _ = _build_issues_from_processed(
            processed_df,
            embeddings=None,
            existing_statuses=existing_statuses,
            existing_titles=existing_titles,
        )
        updated_processed = _sync_issue_fields_to_comments(processed_df, updated_issues)
        _save_csvs(updated_processed, updated_issues, processed_path, issues_path)

        row = updated_issues[updated_issues["issue_id"] == issue_id].iloc[0].to_dict()
        row["departments"] = [
            d.strip() for d in str(row.get("departments", "")).split(",") if d.strip()
        ]
        return row

    if lock is not None:
        with lock:
            return _apply()
    return _apply()
