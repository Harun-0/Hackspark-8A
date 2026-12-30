# Student Feedback Analyzer — Backend API Docs

Base URL: `http://localhost:8000`  
CORS enabled for: `http://localhost:5173`  
Storage: CSV only (`data/processed.csv` and `data/issues.csv` — no database)  
Interactive Swagger UI: `http://localhost:8000/docs`

---

## Run Commands (Windows PowerShell)

```powershell
cd c:\Users\KiTE\Desktop\Hackspark\Hackspark-8A\backend

# Activate virtual environment (already created with Python 3.12 + CPU PyTorch)
.\.venv\Scripts\Activate.ps1

# (First time only on a new machine)
# pip install -r requirements.txt

# 1. Auto-label deduplicated core comments (only needed to regenerate labels)
python -m training.auto_label

# 2. Train TF-IDF + Logistic Regression models (saves to models/*.joblib)
python -m training.train

# 3. Evaluate saved models on held-out test split (zero train/test overlap)
python -m training.evaluate

# 4. Run unit & API tests
pytest -v

# 5. Start the FastAPI server (models load once at startup, ~3s from cache)
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 1. `GET /health`

Quick liveness check.

**Response `200 OK`**
```json
{
  "status": "ok"
}
```

---

## 2. `POST /analyze`

Analyze a single student comment, assign it to an existing similar issue (or create a new one), recompute priority, and append to CSV storage.

**Request Body (`application/json`)**
```json
{
  "text": "The Wi-Fi on the 8th floor keeps disconnecting during online lab exams.",
  "department": "CSE"
}
```
- `text` (required, string, 3–2000 chars)
- `department` (optional, string, default `"General"`)
- `date_time` (optional, string, defaults to current UTC timestamp)

**Response `200 OK`**
```json
{
  "feedback_id": "FB0373",
  "text": "The Wi-Fi on the 8th floor keeps disconnecting during online lab exams.",
  "clean_text": "The Wi-Fi on the 8th floor keeps disconnecting during online lab exams.",
  "department": "CSE",
  "date_time": "2026-12-30 07:17:36",
  "type": "complaint",
  "type_confidence": 0.7267,
  "category": "IT & Wi-Fi",
  "category_confidence": 0.4841,
  "sentiment": "negative",
  "sentiment_score": 0.7308,
  "issue_id": "ISS-002",
  "matched_existing_issue": true,
  "similarity_score": 0.646,
  "priority_score": 97.25,
  "priority_level": "critical",
  "owner": "IT Services & Network Team",
  "suggested_action": "Run floor-by-floor Wi-Fi signal diagnostics, verify router/access-point uptime, and stabilize portal/server capacity during peak exam and result windows.",
  "status": "in_progress"
}
```

**Error Responses**
- `400 Bad Request` — comment becomes empty/too short after removing emails, phones, URLs, or noise.
- `422 Unprocessable Entity` — missing `text` or fewer than 3 characters.

---

## 3. `POST /upload`

Upload a CSV file containing a `"text"` column (optional columns: `"Department"`, `"Date_Time"`, `"Feedback_ID"`). Runs cleaning, classification, sentiment analysis, clustering, and priority/action recommendations, then saves `data/processed.csv` and `data/issues.csv`.

**Request (`multipart/form-data`)**
- Field name: `file`
- File: `.csv` (UTF-8 encoded, max 10 MB, must include a `"text"` column)

Example with `curl`:
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@data/sample_1000.csv"
```

**Response `200 OK`**
```json
{
  "filename": "sample_1000.csv",
  "raw_rows": 1000,
  "processed_rows": 372,
  "duplicates_or_empty_removed": 628,
  "issues_created": 157,
  "processing_seconds": 21.133,
  "message": "Processed 372 unique comments into 157 issues."
}
```

**Error Responses**
- `400 Bad Request` — non-`.csv` file, empty file, file > 10 MB, invalid UTF-8, missing `"text"` column, or 0 data rows.

---

## 4. `GET /issues`

Return grouped issues sorted by `priority_score` (descending), including their source comments.

**Optional Query Parameters**
- `status`: `open` | `in_progress` | `resolved`
- `category`: exact category name (e.g., `IT & Wi-Fi`)
- `priority_level`: `critical` | `high` | `medium` | `low`

Example:
```text
GET /issues?status=open&priority_level=critical
```

**Response `200 OK`**
```json
{
  "total": 157,
  "issues": [
    {
      "issue_id": "ISS-002",
      "title": "Campus Wi-Fi speed and coverage are insufficient; the signal does not reach inside classrooms...",
      "category": "IT & Wi-Fi",
      "dominant_type": "complaint",
      "dominant_sentiment": "negative",
      "frequency": 17,
      "age_days": 323.8,
      "priority_score": 97.09,
      "priority_level": "critical",
      "owner": "IT Services & Network Team",
      "suggested_action": "Run floor-by-floor Wi-Fi signal diagnostics, verify router/access-point uptime, and stabilize portal/server capacity during peak exam and result windows.",
      "status": "open",
      "departments": ["CSE", "EEE", "ENG", "IPE"],
      "earliest_date": "2026-02-09 12:18:58",
      "latest_date": "2026-11-05 06:09:00",
      "comments": [
        {
          "feedback_id": "FB0021",
          "text": "On most parts of the 8th/9th floor, WiFi is missing at all.",
          "clean_text": "On most parts of the 8th/9th floor, WiFi is missing at all.",
          "department": "IPE",
          "date_time": "2026-02-09 12:18:58",
          "type": "complaint",
          "category": "IT & Wi-Fi",
          "sentiment": "neutral",
          "sentiment_score": 0.5303
        },
        {
          "feedback_id": "FB0027",
          "text": "Campus Wi-Fi speed and coverage are insufficient; the signal does not reach inside classrooms. Would appreciate a resolution soon.",
          "clean_text": "Campus Wi-Fi speed and coverage are insufficient; the signal does not reach inside classrooms. Would appreciate a resolution soon.",
          "department": "CSE",
          "date_time": "2026-02-09 13:20:41",
          "type": "complaint",
          "category": "IT & Wi-Fi",
          "sentiment": "negative",
          "sentiment_score": 0.8761
        }
      ]
    }
  ]
}
```

**Error Responses**
- `400 Bad Request` — invalid `status` query value.

---

## 5. `GET /stats`

Return aggregate counts by `type`, `category`, `sentiment`, and `status`.

**Response `200 OK`**
```json
{
  "total_comments": 372,
  "total_issues": 157,
  "by_type": {
    "complaint": 223,
    "praise": 105,
    "suggestion": 44
  },
  "by_category": {
    "Academics & Faculty": 134,
    "Infrastructure & Facilities": 56,
    "Examinations & Grading": 47,
    "Library": 32,
    "Campus Life & Welfare": 29,
    "Transport": 27,
    "IT & Wi-Fi": 24,
    "Administration & Fees": 23
  },
  "by_sentiment": {
    "negative": 159,
    "neutral": 113,
    "positive": 100
  },
  "by_status": {
    "open": 157
  }
}
```

---

## 6. `PATCH /issues/{id}`

Update an issue's status (`open`, `in_progress`, or `resolved`). Resolved issues drop to `priority_score: 0.0` (`low`).

**Request Body (`application/json`)**
```json
{
  "status": "in_progress"
}
```

**Response `200 OK`**
```json
{
  "issue_id": "ISS-002",
  "title": "Campus Wi-Fi speed and coverage are insufficient; the signal does not reach inside classrooms...",
  "category": "IT & Wi-Fi",
  "status": "in_progress",
  "priority_score": 97.09,
  "priority_level": "critical",
  "owner": "IT Services & Network Team",
  "suggested_action": "Run floor-by-floor Wi-Fi signal diagnostics, verify router/access-point uptime, and stabilize portal/server capacity during peak exam and result windows."
}
```

**Error Responses**
- `404 Not Found` — unknown `issue_id` (e.g., `ISS-999`).
- `422 Unprocessable Entity` — invalid `status` value (must be `open`, `in_progress`, or `resolved`).

---

## Categories & Types

- **Types:** `complaint`, `suggestion`, `praise`
- **Categories:** `Academics & Faculty`, `Examinations & Grading`, `IT & Wi-Fi`, `Infrastructure & Facilities`, `Library`, `Administration & Fees`, `Transport`, `Campus Life & Welfare`
- **Sentiments:** `negative`, `neutral`, `positive`
- **Statuses:** `open`, `in_progress`, `resolved`
- **Priority levels:** `critical` (≥75), `high` (≥55), `medium` (≥35), `low` (<35)
