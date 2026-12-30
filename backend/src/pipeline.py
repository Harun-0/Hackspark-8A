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
    SENTIMENT_INTERPRETATIONS,
    VALID_PRIORITIES,
    VALID_SENTIMENTS,
    compute_age_days,
    compute_priority,
    get_template,
    validate_priority,
    validate_sentiment,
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
    "action_title",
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
    "action_title",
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


def _format_date_display(value: Any) -> str:
    """Format timestamp as e.g. '30 Dec 2026' for dashboard tables."""
    if not value or str(value).lower() == "nan":
        return ""
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return str(value)
    return dt.strftime("%d %b %Y")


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
                "action_title": template["action_title"],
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
    out["action_title"] = out["issue_id"].map(lambda i: issue_map[i]["action_title"])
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
        # Normalize any legacy 'critical' values to 'high'
        processed_df["priority_level"] = (
            processed_df["priority_level"].fillna("low").astype(str).str.lower().replace("critical", "high")
        )
    else:
        processed_df = pd.DataFrame(columns=PROCESSED_COLUMNS)

    if issues_path.exists() and issues_path.stat().st_size > 0:
        issues_df = pd.read_csv(issues_path, dtype={"issue_id": str})
        for col in ISSUES_COLUMNS:
            if col not in issues_df.columns:
                issues_df[col] = ""
        issues_df["priority_level"] = (
            issues_df["priority_level"].fillna("low").astype(str).str.lower().replace("critical", "high")
        )
        # Backfill action_title for older CSVs
        if (issues_df["action_title"].fillna("").astype(str).str.strip() == "").any():
            issues_df["action_title"] = issues_df.apply(
                lambda r: str(r["action_title"]).strip()
                if str(r["action_title"]).strip() and str(r["action_title"]).lower() != "nan"
                else get_template(str(r.get("category", "")))["action_title"],
                axis=1,
            )
    elif not processed_df.empty:
        issues_df, _ = _build_issues_from_processed(processed_df)
    else:
        issues_df = pd.DataFrame(columns=ISSUES_COLUMNS)

    return processed_df, issues_df


def recompute_stored_priorities(
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> tuple[int, int]:
    """Recompute priority bands & action titles on existing CSV storage without re-running models."""
    processed_df, issues_df = load_stored_data(processed_path, issues_path)
    if processed_df.empty:
        return 0, 0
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
    updated_issues, _ = _build_issues_from_processed(
        processed_df,
        embeddings=None,
        existing_statuses=existing_statuses,
        existing_titles=existing_titles,
    )
    updated_processed = _sync_issue_fields_to_comments(processed_df, updated_issues)
    _save_csvs(updated_processed, updated_issues, processed_path, issues_path)
    return int(len(updated_processed)), int(len(updated_issues))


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
    """Run clean -> classify -> sentiment -> group -> actions -> save CSVs."""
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
    cls_results = predict_batch(core_texts, bundle.type_model, bundle.category_model, already_core=True)
    sent_results = bundle.sentiment_analyzer.predict_batch(core_texts, batch_size=sentiment_batch_size)
    cluster_labels, embeddings = bundle.grouper.group_texts(
        core_texts,
        distance_threshold=distance_threshold,
        batch_size=embedding_batch_size,
    )

    label_counts = Counter(int(lbl) for lbl in cluster_labels)
    ordered_labels = [lbl for lbl, _ in label_counts.most_common()]
    label_to_issue_id = {lbl: f"ISS-{idx + 1:03d}" for idx, lbl in enumerate(ordered_labels)}

    processed_df = cleaned_df[
        ["Feedback_ID", "text", "clean_text", "core_text", "norm_key", "Date_Time", "Department"]
    ].copy()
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
    processed_df["action_title"] = ""
    processed_df["suggested_action"] = ""
    processed_df = processed_df.reset_index(drop=True)

    issues_df, centroids = _build_issues_from_processed(processed_df, embeddings=embeddings)
    processed_df = _sync_issue_fields_to_comments(processed_df, issues_df)

    with bundle.lock:
        bundle.issue_centroids = centroids
        _save_csvs(processed_df, issues_df, processed_path, issues_path)

    return {
        "raw_rows": raw_count,
        "processed_rows": cleaned_count,
        "duplicates_or_empty_removed": dropped_total,
        "issues_created": int(len(issues_df)),
        "processing_seconds": round(time.perf_counter() - t0, 3),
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
            existing_nums = []
            for iid in issues_df["issue_id"].astype(str).tolist() if not issues_df.empty else []:
                if iid.startswith("ISS-") and iid[4:].isdigit():
                    existing_nums.append(int(iid[4:]))
            next_num = max(existing_nums, default=0) + 1
            issue_id = f"ISS-{next_num:03d}"
            matched_existing = False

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
            "action_title": "",
            "suggested_action": "",
        }

        updated_processed = pd.concat(
            [processed_df, pd.DataFrame([new_row], columns=PROCESSED_COLUMNS)],
            ignore_index=True,
        )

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
        "date_display": _format_date_display(ts),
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
        "action_title": str(issue_record["action_title"]),
        "suggested_action": str(issue_record["suggested_action"]),
        "status": str(issue_record["status"]),
    }


def get_issues_with_comments(
    status: str | None = None,
    category: str | None = None,
    priority_level: str | None = None,
    search: str | None = None,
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
        valid_p = validate_priority(priority_level)
        filtered = filtered[filtered["priority_level"].astype(str).str.lower() == valid_p]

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
                    "date_display": _format_date_display(row.get("Date_Time", "")),
                    "type": str(row.get("type", "")),
                    "category": str(row.get("category", "")),
                    "sentiment": str(row.get("sentiment", "")),
                    "sentiment_score": float(row.get("sentiment_score", 0.0) or 0.0),
                }
                for row in grp.to_dict(orient="records")
            ]

    q = (search or "").strip().lower()
    output: list[dict[str, Any]] = []
    for row in filtered.to_dict(orient="records"):
        iid = str(row["issue_id"])
        comments = comments_by_issue.get(iid, [])
        if q:
            haystack = " ".join(
                [
                    iid,
                    str(row.get("title", "")),
                    str(row.get("category", "")),
                    str(row.get("owner", "")),
                    str(row.get("action_title", "")),
                    " ".join(c["text"] for c in comments),
                ]
            ).lower()
            if q not in haystack:
                continue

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
                "action_title": str(
                    row.get("action_title") or get_template(str(row.get("category", "")))["action_title"]
                ),
                "suggested_action": str(row.get("suggested_action", "")),
                "status": str(row.get("status", "open")),
                "departments": [d.strip() for d in str(row.get("departments", "")).split(",") if d.strip()],
                "earliest_date": str(row.get("earliest_date", "")),
                "latest_date": str(row.get("latest_date", "")),
                "comments": comments,
            }
        )
    return output


def get_feedback_list(
    sentiment: str | None = None,
    priority: str | None = None,
    category: str | None = None,
    type_filter: str | None = None,
    status: str | None = None,
    search: str | None = None,
    sort: str = "date_desc",
    limit: int = 500,
    offset: int = 0,
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> dict[str, Any]:
    """Return a filterable, searchable flat list of feedback rows for the All Feedback & Priority Center tables."""
    processed_df, _ = load_stored_data(processed_path, issues_path)
    if processed_df.empty:
        return {"total": 0, "items": []}

    df = processed_df.copy()
    if sentiment:
        valid_s = validate_sentiment(sentiment)
        df = df[df["sentiment"].astype(str).str.lower() == valid_s]
    if priority:
        valid_p = validate_priority(priority)
        df = df[df["priority_level"].astype(str).str.lower() == valid_p]
    if category:
        df = df[df["category"].astype(str).str.lower() == category.strip().lower()]
    if type_filter:
        df = df[df["type"].astype(str).str.lower() == type_filter.strip().lower()]
    if status:
        valid_st = validate_status(status)
        df = df[df["status"].astype(str).str.lower() == valid_st]

    if search and search.strip():
        q = search.strip().lower()
        mask = (
            df["Feedback_ID"].fillna("").astype(str).str.lower().str.contains(q, regex=False)
            | df["text"].fillna("").astype(str).str.lower().str.contains(q, regex=False)
            | df["clean_text"].fillna("").astype(str).str.lower().str.contains(q, regex=False)
            | df["category"].fillna("").astype(str).str.lower().str.contains(q, regex=False)
            | df["Department"].fillna("").astype(str).str.lower().str.contains(q, regex=False)
            | df["issue_id"].fillna("").astype(str).str.lower().str.contains(q, regex=False)
        )
        df = df[mask]

    df["_dt"] = pd.to_datetime(df["Date_Time"], errors="coerce")
    df["priority_score"] = pd.to_numeric(df["priority_score"], errors="coerce").fillna(0.0)
    if sort == "priority_desc":
        df = df.sort_values(by=["priority_score", "_dt"], ascending=[False, False])
    elif sort == "date_asc":
        df = df.sort_values(by=["_dt", "Feedback_ID"], ascending=[True, True])
    else:
        df = df.sort_values(by=["_dt", "Feedback_ID"], ascending=[False, False])

    total = int(len(df))
    sliced = df.iloc[offset : offset + limit]

    items: list[dict[str, Any]] = []
    for row in sliced.to_dict(orient="records"):
        items.append(
            {
                "feedback_id": str(row.get("Feedback_ID", "")),
                "text": str(row.get("text", "")),
                "clean_text": str(row.get("clean_text", "")),
                "category": str(row.get("category", "")),
                "type": str(row.get("type", "")),
                "sentiment": str(row.get("sentiment", "")),
                "sentiment_score": float(row.get("sentiment_score", 0.0) or 0.0),
                "priority": str(row.get("priority_level", "low")),
                "priority_score": float(row.get("priority_score", 0.0) or 0.0),
                "department": str(row.get("Department", "General")),
                "date_time": str(row.get("Date_Time", "")),
                "date_display": _format_date_display(row.get("Date_Time", "")),
                "issue_id": str(row.get("issue_id", "")),
                "status": str(row.get("status", "open")),
            }
        )
    return {"total": total, "items": items}


def get_stats(
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> dict[str, Any]:
    """Return aggregate counts, priority buckets, and sentiment percentages for dashboard screens."""
    processed_df, issues_df = load_stored_data(processed_path, issues_path)

    def _counts(df: pd.DataFrame, col: str) -> dict[str, int]:
        if df.empty or col not in df.columns:
            return {}
        vc = df[col].fillna("unknown").astype(str).value_counts()
        return {str(k): int(v) for k, v in vc.items()}

    def _ordered_counts(df: pd.DataFrame, col: str, keys: tuple[str, ...]) -> dict[str, int]:
        raw = _counts(df, col)
        return {k: int(raw.get(k, 0)) for k in keys}

    total_comments = int(len(processed_df))
    by_sentiment = _ordered_counts(processed_df, "sentiment", VALID_SENTIMENTS)
    by_priority = _ordered_counts(issues_df, "priority_level", VALID_PRIORITIES)
    feedback_by_priority = _ordered_counts(processed_df, "priority_level", VALID_PRIORITIES)

    sentiment_percentages: dict[str, float] = {}
    sentiment_breakdown: list[dict[str, Any]] = []
    for key in VALID_SENTIMENTS:
        cnt = by_sentiment.get(key, 0)
        pct = round((cnt / total_comments) * 100.0, 1) if total_comments > 0 else 0.0
        sentiment_percentages[key] = pct
        sentiment_breakdown.append(
            {
                "sentiment": key,
                "count": cnt,
                "percentage": pct,
                "interpretation": SENTIMENT_INTERPRETATIONS[key],
            }
        )

    return {
        "total_comments": total_comments,
        "total_issues": int(len(issues_df)),
        "high_priority_count": by_priority["high"],
        "negative_feedback_count": by_sentiment["negative"],
        "by_type": _counts(processed_df, "type"),
        "by_category": _counts(processed_df, "category"),
        "by_sentiment": by_sentiment,
        "by_status": _counts(issues_df, "status"),
        "by_priority": by_priority,
        "feedback_by_priority": feedback_by_priority,
        "sentiment_percentages": sentiment_percentages,
        "sentiment_breakdown": sentiment_breakdown,
    }


def get_insights(
    top_actions: int = 5,
    processed_path: Path = PROCESSED_CSV_PATH,
    issues_path: Path = ISSUES_CSV_PATH,
) -> dict[str, Any]:
    """Return pre-aggregated data for the AI Insights & Priority Center overview pages."""
    processed_df, issues_df = load_stored_data(processed_path, issues_path)
    stats = get_stats(processed_path=processed_path, issues_path=issues_path)
    total_comments = stats["total_comments"]

    # Common issues: category counts & share sorted descending
    common_issues: list[dict[str, Any]] = []
    for cat, cnt in sorted(stats["by_category"].items(), key=lambda kv: -kv[1]):
        pct = round((cnt / total_comments) * 100.0, 1) if total_comments > 0 else 0.0
        common_issues.append({"category": cat, "count": int(cnt), "percentage": pct})

    # Complaint counts by priority
    complaints_by_priority = {k: 0 for k in VALID_PRIORITIES}
    if not processed_df.empty:
        comp = processed_df[processed_df["type"].astype(str).str.lower() == "complaint"]
        for k in VALID_PRIORITIES:
            complaints_by_priority[k] = int(
                (comp["priority_level"].astype(str).str.lower() == k).sum()
            )

    # Recommended actions: top open/in_progress issues ranked by priority (one per category first for diversity)
    recommended_actions: list[dict[str, Any]] = []
    if not issues_df.empty:
        active = issues_df[issues_df["status"].astype(str).str.lower() != "resolved"].copy()
        active["priority_score"] = pd.to_numeric(active["priority_score"], errors="coerce").fillna(0.0)
        active = active.sort_values(by=["priority_score", "frequency"], ascending=[False, False])

        seen_cats: set[str] = set()
        ordered_rows: list[dict[str, Any]] = []
        remainder: list[dict[str, Any]] = []
        for row in active.to_dict(orient="records"):
            cat = str(row.get("category", ""))
            if cat not in seen_cats:
                seen_cats.add(cat)
                ordered_rows.append(row)
            else:
                remainder.append(row)
        picked = (ordered_rows + remainder)[: max(1, top_actions)]

        for idx, row in enumerate(picked, start=1):
            cat = str(row.get("category", ""))
            tmpl = get_template(cat)
            recommended_actions.append(
                {
                    "rank": idx,
                    "issue_id": str(row.get("issue_id", "")),
                    "category": cat,
                    "title": str(row.get("action_title") or tmpl["action_title"]),
                    "description": str(row.get("suggested_action") or tmpl["action"]),
                    "owner": str(row.get("owner") or tmpl["owner"]),
                    "priority": str(row.get("priority_level", "low")),
                    "priority_score": float(row.get("priority_score", 0.0)),
                    "affected_comments": int(row.get("frequency", 0)),
                    "status": str(row.get("status", "open")),
                }
            )

    return {
        "feedback_analysed": total_comments,
        "negative_feedback": stats["negative_feedback_count"],
        "high_priority_issues": stats["high_priority_count"],
        "high_priority_feedback": stats["feedback_by_priority"]["high"],
        "priority_summary": stats["by_priority"],
        "complaints_by_priority": complaints_by_priority,
        "common_issues": common_issues,
        "recommended_actions": recommended_actions,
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
