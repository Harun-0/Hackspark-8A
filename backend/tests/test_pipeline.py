"""Unit and API tests for the Student Feedback Analyzer backend."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import create_app
from src.actions import compute_priority, validate_status
from src.classify import build_classifier_pipeline
from src.clean import clean_dataframe, clean_single_text, strip_wrappers
from src.pipeline import ModelBundle


class FakeSentiment:
    def predict_batch(self, texts, batch_size=32):
        out = []
        for t in texts:
            tl = str(t).lower()
            if any(w in tl for w in ("great", "love", "satisfied", "good", "excellent")):
                out.append({"sentiment": "positive", "sentiment_score": 0.92})
            elif any(w in tl for w in ("broken", "slow", "no wifi", "missing", "never", "bad", "dirty")):
                out.append({"sentiment": "negative", "sentiment_score": 0.89})
            else:
                out.append({"sentiment": "neutral", "sentiment_score": 0.65})
        return out


class FakeGrouper:
    def __init__(self, distance_threshold=0.45):
        self.distance_threshold = distance_threshold

    def encode(self, texts, batch_size=64):
        vecs = []
        for t in texts:
            tl = str(t).lower()
            if "wifi" in tl or "internet" in tl:
                v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "library" in tl or "book" in tl:
                v = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            elif "bus" in tl or "transport" in tl:
                v = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            else:
                v = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            vecs.append(v)
        return np.vstack(vecs) if vecs else np.zeros((0, 4), dtype=np.float32)

    def group_texts(self, texts, distance_threshold=None, batch_size=64):
        emb = self.encode(texts)
        labels = np.argmax(emb, axis=1)
        return labels, emb


def _make_fake_bundle() -> ModelBundle:
    train_texts = [
        "wifi is slow and missing in classrooms",
        "campus wifi signal drops frequently",
        "library is noisy and lacks charging ports",
        "need more books in the library reading room",
        "bus route is delayed every morning",
        "great teaching by faculty very satisfied",
        "classroom ac is broken and lights flicker",
        "quiz evaluation is unfair and delayed",
    ]
    train_types = [
        "complaint", "complaint", "complaint", "suggestion",
        "complaint", "praise", "complaint", "complaint",
    ]
    train_cats = [
        "IT & Wi-Fi", "IT & Wi-Fi", "Library", "Library",
        "Transport", "Academics & Faculty", "Infrastructure & Facilities",
        "Examinations & Grading",
    ]
    type_m = build_classifier_pipeline().fit(train_texts, train_types)
    cat_m = build_classifier_pipeline().fit(train_texts, train_cats)
    return ModelBundle(
        type_model=type_m,
        category_model=cat_m,
        sentiment_analyzer=FakeSentiment(),
        grouper=FakeGrouper(),
    )


def test_clean_removes_pii_and_noise():
    raw = "WiFi broken! Email me at test@example.edu or call +1 555-234-5678 https://example.com   now."
    res = clean_single_text(raw)
    assert "test@example.edu" not in res["clean_text"]
    assert "555-234-5678" not in res["clean_text"]
    assert "https://example.com" not in res["clean_text"]
    assert "WiFi broken!" in res["clean_text"]


def test_strip_wrappers():
    wrapped = "A concern I have regarding the college is that we can never find our adviser. Needs attention."
    assert strip_wrappers(wrapped) == "we can never find our adviser."


def test_clean_dataframe_dedups_and_drops_empty():
    df = pd.DataFrame(
        {
            "text": [
                "",
                "   ",
                "We can never find our adviser.",
                "A concern I have regarding the college is that we can never find our adviser. Please look into it.",
                "a@b.com",
                "Campus wifi is down on 8th floor.",
            ]
        }
    )
    cleaned = clean_dataframe(df)
    assert len(cleaned) == 2


def test_priority_scoring_and_status_validation():
    high_score, high_band = compute_priority(
        frequency=12,
        types=["complaint"] * 12,
        sentiments=["negative"] * 12,
        age_days=60,
        status="open",
    )
    praise_score, praise_band = compute_priority(
        frequency=12,
        types=["praise"] * 12,
        sentiments=["positive"] * 12,
        age_days=60,
        status="open",
    )
    resolved_score, resolved_band = compute_priority(
        frequency=12,
        types=["complaint"] * 12,
        sentiments=["negative"] * 12,
        age_days=60,
        status="resolved",
    )
    assert high_score > praise_score
    assert high_band in ("high", "critical")
    assert praise_band == "low"
    assert resolved_score == 0.0 and resolved_band == "low"
    assert validate_status("IN_PROGRESS") == "in_progress"
    with pytest.raises(ValueError):
        validate_status("archived")


def test_api_end_to_end(tmp_path: Path):
    proc_path = tmp_path / "processed.csv"
    iss_path = tmp_path / "issues.csv"
    bundle = _make_fake_bundle()

    with (
        patch("src.pipeline.PROCESSED_CSV_PATH", proc_path),
        patch("src.pipeline.ISSUES_CSV_PATH", iss_path),
        patch("main.get_issues_with_comments") as mock_get_issues,
        patch("main.get_stats") as mock_get_stats,
        patch("main.run_batch_pipeline") as mock_batch,
        patch("main.analyze_single_comment") as mock_single,
        patch("main.update_issue_status") as mock_patch,
    ):
        from src import pipeline as pl

        mock_batch.side_effect = lambda raw_df, bundle, text_col="text": pl.run_batch_pipeline(
            raw_df, bundle, text_col=text_col, processed_path=proc_path, issues_path=iss_path
        )
        mock_single.side_effect = lambda text, bundle, department="General", date_time=None: pl.analyze_single_comment(
            text, bundle, department=department, date_time=date_time, processed_path=proc_path, issues_path=iss_path
        )
        mock_get_issues.side_effect = lambda status=None, category=None, priority_level=None: pl.get_issues_with_comments(
            status=status, category=category, priority_level=priority_level, processed_path=proc_path, issues_path=iss_path
        )
        mock_get_stats.side_effect = lambda: pl.get_stats(processed_path=proc_path, issues_path=iss_path)
        mock_patch.side_effect = lambda issue_id, new_status, lock=None: pl.update_issue_status(
            issue_id, new_status, lock=lock, processed_path=proc_path, issues_path=iss_path
        )

        app = create_app(bundle_override=bundle)
        with TestClient(app) as client:
            # 1. Upload valid CSV
            csv_data = (
                "text,Department\n"
                "Campus wifi is slow and missing,CSE\n"
                "Wifi signal is broken on 8th floor,EEE\n"
                "Library is noisy without charging ports,LAW\n"
                "   ,CSE\n"
                "Campus wifi is slow and missing,CSE\n"
            )
            r = client.post(
                "/upload",
                files={"file": ("sample.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")},
            )
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["raw_rows"] == 5
            assert body["processed_rows"] == 3
            assert body["duplicates_or_empty_removed"] == 2
            assert body["issues_created"] == 2

            # 2. Upload missing 'text' column -> 400
            bad = client.post(
                "/upload",
                files={"file": ("bad.csv", b"comment\nhello world\n", "text/csv")},
            )
            assert bad.status_code == 400

            # 3. Upload non-csv -> 400
            bad_ext = client.post(
                "/upload",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            assert bad_ext.status_code == 400

            # 4. GET /issues sorted descending by priority
            r_iss = client.get("/issues")
            assert r_iss.status_code == 200
            issues = r_iss.json()["issues"]
            assert len(issues) == 2
            assert issues[0]["priority_score"] >= issues[1]["priority_score"]
            assert len(issues[0]["comments"]) >= 1
            first_id = issues[0]["issue_id"]

            # 5. POST /analyze matches existing wifi issue
            r_one = client.post("/analyze", json={"text": "Internet wifi is very slow today", "department": "CSE"})
            assert r_one.status_code == 200
            assert r_one.json()["matched_existing_issue"] is True

            # 6. GET /stats
            r_stats = client.get("/stats")
            assert r_stats.status_code == 200
            st = r_stats.json()
            assert st["total_comments"] == 4
            assert st["total_issues"] == 2
            assert st["by_status"]["open"] == 2

            # 7. PATCH /issues/{id} valid & invalid & 404 (and title preserved)
            orig_title = issues[0]["title"]
            r_up = client.patch(f"/issues/{first_id}", json={"status": "in_progress"})
            assert r_up.status_code == 200
            assert r_up.json()["status"] == "in_progress"
            assert r_up.json()["title"] == orig_title

            r_bad_status = client.patch(f"/issues/{first_id}", json={"status": "closed"})
            assert r_bad_status.status_code == 422

            r_404 = client.patch("/issues/ISS-999", json={"status": "resolved"})
            assert r_404.status_code == 404
