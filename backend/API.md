# FeedbackAI — Backend API Docs (v1.1.0)

Base URL: `http://localhost:8000`  
CORS enabled for: `http://localhost:5173`  
Storage: CSV only (`data/processed.csv` and `data/issues.csv` — no database)  
Interactive Swagger UI: `http://localhost:8000/docs`

---

## Run Commands (Windows PowerShell)

```powershell
cd c:\Users\KiTE\Desktop\Hackspark\Hackspark-8A\backend

# Start server directly (no script execution policy issues)
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000

# Run tests
.\.venv\Scripts\python.exe -m pytest -v

# Re-label / re-train / evaluate (optional)
.\.venv\Scripts\python.exe -m training.auto_label
.\.venv\Scripts\python.exe -m training.train
.\.venv\Scripts\python.exe -m training.evaluate
```

---

## Frontend Screen → Endpoint Mapping

| Screen / Element | Endpoint |
|---|---|
| Top search bar (`Search feedback...`) | `GET /feedback?search=<q>` or `GET /issues?search=<q>` |
| Sidebar **Priority Center** badge (`81`) | `GET /stats` → `high_priority_count` |
| **Overview** / footer `System operational` | `GET /health` + `GET /stats` |
| **All Feedback** table + dropdown filters | `GET /feedback?sentiment=&priority=&search=&sort=date_desc` |
| **Sentiment Analysis** cards + donut + interpretation | `GET /stats` → `sentiment_percentages` & `sentiment_breakdown` |
| **Priority Center** KPI cards + prioritized complaints | `GET /insights` → `priority_summary` & `GET /feedback?type=complaint&priority=high&sort=priority_desc` (or `GET /issues?priority_level=high`) |
| **AI Insights** KPI cards + Common Issues + Recommended Actions | `GET /insights` |
| Single comment submission / live analyzer | `POST /analyze` |
| CSV upload | `POST /upload` |
| Change issue status (`open` / `in_progress` / `resolved`) | `PATCH /issues/{issue_id}` |

---

## 1. `GET /health`

**Response `200 OK`**
```json
{
  "status": "ok",
  "total_comments": 372,
  "total_issues": 157
}
```

---

## 2. `GET /feedback` *(powers All Feedback table & Priority Center complaints)*

**Query Parameters (all optional)**
- `sentiment`: `positive` | `neutral` | `negative`
- `priority`: `high` | `medium` | `low` *(legacy `critical` maps to `high`)*
- `category`: exact category name (e.g., `IT & Wi-Fi`)
- `type`: `complaint` | `suggestion` | `praise`
- `status`: `open` | `in_progress` | `resolved`
- `search`: case-insensitive substring search across `feedback_id`, `text`, `clean_text`, `category`, `department`, `issue_id`
- `sort`: `date_desc` *(default)* | `date_asc` | `priority_desc`
- `limit`: `1–2000` *(default `500`)*
- `offset`: `>= 0` *(default `0`)*

Example: `GET /feedback?sentiment=negative&priority=high&sort=priority_desc&limit=2`

**Response `200 OK`**
```json
{
  "total": 148,
  "items": [
    {
      "feedback_id": "FB0354",
      "text": "My experience has been that there is no proper wifi in campus. We should be provided with a working campus wifi",
      "clean_text": "My experience has been that there is no proper wifi in campus. We should be provided with a working campus wifi",
      "category": "IT & Wi-Fi",
      "type": "suggestion",
      "sentiment": "negative",
      "sentiment_score": 0.8411,
      "priority": "high",
      "priority_score": 97.09,
      "department": "ENG",
      "date_time": "2026-11-05 06:09:00",
      "date_display": "05 Nov 2026",
      "issue_id": "ISS-002",
      "status": "open"
    }
  ]
}
```

**Error Responses**
- `400 Bad Request` — invalid `sentiment`, `priority`, or `status` value.

---

## 3. `GET /stats` *(powers Sentiment Analysis, KPI cards & sidebar badge)*

**Response `200 OK`**
```json
{
  "total_comments": 372,
  "total_issues": 157,
  "high_priority_count": 81,
  "negative_feedback_count": 159,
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
    "positive": 100,
    "neutral": 113,
    "negative": 159
  },
  "by_status": {
    "open": 157
  },
  "by_priority": {
    "high": 81,
    "medium": 51,
    "low": 25
  },
  "feedback_by_priority": {
    "high": 238,
    "medium": 105,
    "low": 29
  },
  "sentiment_percentages": {
    "positive": 26.9,
    "neutral": 30.4,
    "negative": 42.7
  },
  "sentiment_breakdown": [
    {
      "sentiment": "positive",
      "count": 100,
      "percentage": 26.9,
      "interpretation": "Students have shared appreciation and satisfaction."
    },
    {
      "sentiment": "neutral",
      "count": 113,
      "percentage": 30.4,
      "interpretation": "Feedback contains neutral observations or suggestions."
    },
    {
      "sentiment": "negative",
      "count": 159,
      "percentage": 42.7,
      "interpretation": "Students have reported issues requiring attention."
    }
  ]
}
```

---

## 4. `GET /insights` *(powers AI Insights & Priority Center summary)*

**Query Parameters**
- `top_actions`: `1–20` *(default `5`)*

**Response `200 OK`**
```json
{
  "feedback_analysed": 372,
  "negative_feedback": 159,
  "high_priority_issues": 81,
  "high_priority_feedback": 238,
  "priority_summary": {
    "high": 81,
    "medium": 51,
    "low": 25
  },
  "complaints_by_priority": {
    "high": 182,
    "medium": 41,
    "low": 0
  },
  "common_issues": [
    { "category": "Academics & Faculty", "count": 134, "percentage": 36.0 },
    { "category": "Infrastructure & Facilities", "count": 56, "percentage": 15.1 },
    { "category": "Examinations & Grading", "count": 47, "percentage": 12.6 },
    { "category": "Library", "count": 32, "percentage": 8.6 },
    { "category": "Campus Life & Welfare", "count": 29, "percentage": 7.8 },
    { "category": "Transport", "count": 27, "percentage": 7.3 },
    { "category": "IT & Wi-Fi", "count": 24, "percentage": 6.5 },
    { "category": "Administration & Fees", "count": 23, "percentage": 6.2 }
  ],
  "recommended_actions": [
    {
      "rank": 1,
      "issue_id": "ISS-002",
      "category": "IT & Wi-Fi",
      "title": "Improve campus Wi-Fi",
      "description": "Run floor-by-floor Wi-Fi signal diagnostics, verify router/access-point uptime, and stabilize portal/server capacity during peak exam and result windows.",
      "owner": "IT Services & Network Team",
      "priority": "high",
      "priority_score": 97.09,
      "affected_comments": 17,
      "status": "open"
    },
    {
      "rank": 2,
      "issue_id": "ISS-007",
      "category": "Library",
      "title": "Enhance library study environment",
      "description": "Enforce quiet-zone guidelines, inspect seating/charging port availability, and review book stock and reading-room hours against student demand.",
      "owner": "Chief Librarian",
      "priority": "high",
      "priority_score": 90.0,
      "affected_comments": 7,
      "status": "open"
    }
  ]
}
```

---

## 5. `GET /issues`

Grouped issues sorted by `priority_score` (descending), with source comments.

**Optional Query Parameters**
- `status`: `open` | `in_progress` | `resolved`
- `category`: exact category name
- `priority_level`: `high` | `medium` | `low`
- `search`: search across `issue_id`, `title`, `category`, `owner`, `action_title`, and comment texts

Example: `GET /issues?search=wifi`

**Response `200 OK`**
```json
{
  "total": 2,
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
      "priority_level": "high",
      "owner": "IT Services & Network Team",
      "action_title": "Improve campus Wi-Fi",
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
          "date_display": "09 Feb 2026",
          "type": "complaint",
          "category": "IT & Wi-Fi",
          "sentiment": "neutral",
          "sentiment_score": 0.5303
        }
      ]
    }
  ]
}
```

---

## 6. `POST /analyze`

Analyze a single comment and attach it to an existing similar issue (or create a new one).

**Request Body**
```json
{
  "text": "The Wi-Fi on the 8th floor keeps disconnecting during online lab exams.",
  "department": "CSE"
}
```

**Response `200 OK`**
```json
{
  "feedback_id": "FB0373",
  "text": "The Wi-Fi on the 8th floor keeps disconnecting during online lab exams.",
  "clean_text": "The Wi-Fi on the 8th floor keeps disconnecting during online lab exams.",
  "department": "CSE",
  "date_time": "2026-12-30 07:17:36",
  "date_display": "30 Dec 2026",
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
  "priority_level": "high",
  "owner": "IT Services & Network Team",
  "action_title": "Improve campus Wi-Fi",
  "suggested_action": "Run floor-by-floor Wi-Fi signal diagnostics, verify router/access-point uptime, and stabilize portal/server capacity during peak exam and result windows.",
  "status": "open"
}
```

---

## 7. `POST /upload`

Upload a UTF-8 `.csv` file with a `"text"` column (max 10 MB).

```bash
curl -X POST "http://localhost:8000/upload" -F "file=@data/sample_1000.csv"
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

---

## 8. `PATCH /issues/{id}`

Update status (`open`, `in_progress`, or `resolved`). Resolved issues drop to `priority_score: 0.0` (`low`).

**Request Body**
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
  "priority_level": "high",
  "owner": "IT Services & Network Team",
  "action_title": "Improve campus Wi-Fi",
  "suggested_action": "Run floor-by-floor Wi-Fi signal diagnostics, verify router/access-point uptime, and stabilize portal/server capacity during peak exam and result windows."
}
```

---

## Enumerations

- **Types:** `complaint`, `suggestion`, `praise`
- **Categories:** `Academics & Faculty`, `Examinations & Grading`, `IT & Wi-Fi`, `Infrastructure & Facilities`, `Library`, `Administration & Fees`, `Transport`, `Campus Life & Welfare`
- **Sentiments:** `positive`, `neutral`, `negative`
- **Priorities:** `high` (≥65), `medium` (≥40), `low` (<40)
- **Statuses:** `open`, `in_progress`, `resolved`
