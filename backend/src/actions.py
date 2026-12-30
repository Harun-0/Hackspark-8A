"""Priority scoring, owner/action recommendation templates, and issue status management."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Iterable

import pandas as pd

CATEGORIES = [
    "Academics & Faculty",
    "Examinations & Grading",
    "IT & Wi-Fi",
    "Infrastructure & Facilities",
    "Library",
    "Administration & Fees",
    "Transport",
    "Campus Life & Welfare",
]

VALID_TYPES = ("complaint", "suggestion", "praise")
VALID_STATUSES = ("open", "in_progress", "resolved")
VALID_PRIORITIES = ("high", "medium", "low")
VALID_SENTIMENTS = ("positive", "neutral", "negative")

SENTIMENT_INTERPRETATIONS: dict[str, str] = {
    "positive": "Students have shared appreciation and satisfaction.",
    "negative": "Students have reported issues requiring attention.",
    "neutral": "Feedback contains neutral observations or suggestions.",
}

CATEGORY_TEMPLATES: dict[str, dict[str, str]] = {
    "Academics & Faculty": {
        "owner": "Dean of Academics & Department Heads",
        "action_title": "Review teaching & course delivery",
        "action": (
            "Review course delivery, faculty availability, and class scheduling with the "
            "concerned department; gather follow-up student checks within 2 weeks."
        ),
    },
    "Examinations & Grading": {
        "owner": "Controller of Examinations",
        "action_title": "Standardize exam & grading fairness",
        "action": (
            "Audit quiz/exam difficulty parity, rubric transparency, and result publication "
            "workflows; share clear evaluation guidelines before the next assessment."
        ),
    },
    "IT & Wi-Fi": {
        "owner": "IT Services & Network Team",
        "action_title": "Improve campus Wi-Fi",
        "action": (
            "Run floor-by-floor Wi-Fi signal diagnostics, verify router/access-point uptime, "
            "and stabilize portal/server capacity during peak exam and result windows."
        ),
    },
    "Infrastructure & Facilities": {
        "owner": "Campus Facilities & Maintenance Office",
        "action_title": "Upgrade classroom equipment",
        "action": (
            "Dispatch maintenance inspection for lighting, AC, electrical safety, lab gear, "
            "and washrooms; publish repair ETA and prioritize safety hazards immediately."
        ),
    },
    "Library": {
        "owner": "Chief Librarian",
        "action_title": "Enhance library study environment",
        "action": (
            "Enforce quiet-zone guidelines, inspect seating/charging port availability, and "
            "review book stock and reading-room hours against student demand."
        ),
    },
    "Administration & Fees": {
        "owner": "Registrar & Accounts Office",
        "action_title": "Streamline fee & office workflows",
        "action": (
            "Streamline certificate issuance and online payment verification to eliminate "
            "repeat office visits; review student fee policies and turnaround SLAs."
        ),
    },
    "Transport": {
        "owner": "Transport & Fleet Coordinator",
        "action_title": "Optimize campus bus routing",
        "action": (
            "Review bus routes, peak-hour capacity, and timetable alignment; publish updated "
            "pickup schedules and track delay reports weekly."
        ),
    },
    "Campus Life & Welfare": {
        "owner": "Student Affairs & Welfare Office",
        "action_title": "Improve student welfare & breaks",
        "action": (
            "Address student well-being, prayer/lunch schedule breaks, canteen/privacy needs, "
            "and project-group support through a joint student-council review."
        ),
    },
}

DEFAULT_TEMPLATE = {
    "owner": "Student Affairs Office",
    "action_title": "Review student feedback cluster",
    "action": "Review the student feedback cluster, assign a department owner, and post a status update.",
}


def get_template(category: str) -> dict[str, str]:
    """Return owner, short action title, and suggested action description for a category."""
    return CATEGORY_TEMPLATES.get(category, DEFAULT_TEMPLATE)


def priority_band(score: float) -> str:
    """Convert a 0-100 priority score into the 3 UI priority buckets: high / medium / low."""
    if score >= 65:
        return "high"
    if score >= 40:
        return "medium"
    return "low"


def compute_age_days(timestamps: Iterable[str], reference_time: datetime | None = None) -> float:
    """Compute issue age in days from the earliest parseable comment timestamp."""
    ref = reference_time or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)

    parsed_dates: list[datetime] = []
    for ts in timestamps:
        if not ts:
            continue
        dt = pd.to_datetime(ts, errors="coerce", utc=True)
        if pd.notna(dt):
            parsed_dates.append(dt.to_pydatetime())

    if not parsed_dates:
        return 0.0

    earliest = min(parsed_dates)
    age_days = (ref - earliest).total_seconds() / 86400.0
    return max(0.0, round(age_days, 1))


def compute_priority(
    frequency: int,
    types: Iterable[str],
    sentiments: Iterable[str],
    age_days: float,
    status: str = "open",
) -> tuple[float, str]:
    """
    Compute a transparent 0-100 priority score from:
      - frequency (0-40 pts, log-scaled so repeated issues rise steadily)
      - severity  (0-40 pts, driven by complaint/suggestion ratio & negative sentiment)
      - age       (0-20 pts, older unresolved issues gain urgency, capped at 90 days)
    Resolved issues return score 0.0 and band 'low'.
    """
    if status == "resolved":
        return 0.0, "low"

    freq = max(1, int(frequency))
    type_list = [str(t).lower() for t in types]
    sent_list = [str(s).lower() for s in sentiments]

    n_type = max(1, len(type_list))
    n_sent = max(1, len(sent_list))

    # 1. Frequency component (0-40)
    freq_score = min(40.0, 40.0 * (math.log1p(freq) / math.log1p(15)))

    # 2. Severity component (0-40)
    type_weights = {"complaint": 1.0, "suggestion": 0.55, "praise": 0.05}
    sent_weights = {"negative": 1.0, "neutral": 0.45, "positive": 0.05}
    avg_type = sum(type_weights.get(t, 0.5) for t in type_list) / n_type
    avg_sent = sum(sent_weights.get(s, 0.45) for s in sent_list) / n_sent
    severity_score = 40.0 * (0.55 * avg_type + 0.45 * avg_sent)

    # 3. Age component (0-20): rises linearly from 0 to 90 days
    age_clamped = max(0.0, min(90.0, float(age_days)))
    age_score = 20.0 * (age_clamped / 90.0)

    # Pure praise issues stay low priority even if old/frequent
    if all(t == "praise" for t in type_list) and all(s == "positive" for s in sent_list):
        total = min(20.0, round(0.35 * freq_score + severity_score, 2))
    else:
        total = min(100.0, round(freq_score + severity_score + age_score, 2))

    return total, priority_band(total)


def validate_status(status: str) -> str:
    """Validate and normalize issue status."""
    s = str(status).strip().lower()
    if s not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Must be one of: {', '.join(VALID_STATUSES)}")
    return s


def validate_priority(priority: str) -> str:
    """Validate and normalize priority filter value (high / medium / low)."""
    p = str(priority).strip().lower()
    if p == "critical":
        p = "high"
    if p not in VALID_PRIORITIES:
        raise ValueError(
            f"Invalid priority '{priority}'. Must be one of: {', '.join(VALID_PRIORITIES)}"
        )
    return p


def validate_sentiment(sentiment: str) -> str:
    """Validate and normalize sentiment filter value."""
    s = str(sentiment).strip().lower()
    if s not in VALID_SENTIMENTS:
        raise ValueError(
            f"Invalid sentiment '{sentiment}'. Must be one of: {', '.join(VALID_SENTIMENTS)}"
        )
    return s
