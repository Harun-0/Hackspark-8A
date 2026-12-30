"""Text cleaning, PII removal, boilerplate wrapper stripping, and deduplication."""

from __future__ import annotations

import re
from typing import Optional

import pandas as pd

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,4}(?!\d)"
)
MULTISPACE_RE = re.compile(r"\s+")
NON_WORD_RE = re.compile(r"[^\w\s]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")

LEADING_WRAPPERS = [
    r"i would appreciate it if the college could address this\s*:\s*",
    r"a concern i have regarding the college is that\s+",
    r"i would like to bring attention to this issue\s*:\s*",
    r"it would be helpful if the institution could improve this\s*:\s*",
    r"i would like to report that\s+",
    r"one issue i noticed is that\s+",
    r"my experience has been that\s+",
]
LEADING_WRAPPER_RE = re.compile(r"^(?:" + "|".join(LEADING_WRAPPERS) + ")", re.IGNORECASE)

TRAILING_WRAPPERS = [
    r"kindly verify and take action\.?",
    r"this is affecting regular activities\.?",
    r"requesting a quick check\.?",
    r"please look into it\.?",
    r"needs attention\.?",
    r"hoping for a quick resolution\.?",
    r"please resolve this soon\.?",
]
TRAILING_WRAPPER_RE = re.compile(
    r"\s*(?:" + "|".join(TRAILING_WRAPPERS) + r")\s*$", re.IGNORECASE
)


def remove_pii_and_noise(text: str) -> str:
    """Remove emails, URLs, phone numbers, control chars, and extra whitespace."""
    if not isinstance(text, str):
        return ""
    s = CONTROL_RE.sub(" ", text)
    s = EMAIL_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = PHONE_RE.sub(" ", s)
    # Remove stray punctuation artifacts left by removed tokens
    s = re.sub(r"[<>\\^~`|]+", " ", s)
    s = MULTISPACE_RE.sub(" ", s).strip()
    return s


def strip_wrappers(text: str) -> str:
    """Strip common synthetic/boilerplate wrapper phrases to expose the core comment."""
    if not isinstance(text, str):
        return ""
    s = text.strip()
    prev = None
    # Loop briefly in case a phrase repeats
    while s != prev:
        prev = s
        s = LEADING_WRAPPER_RE.sub("", s).strip()
        s = TRAILING_WRAPPER_RE.sub("", s).strip()
    return s if s else text.strip()


def normalize_key(text: str) -> str:
    """Canonical lowercase alphanumeric key used for deduplication."""
    if not isinstance(text, str):
        return ""
    s = NON_WORD_RE.sub(" ", text.lower())
    return MULTISPACE_RE.sub(" ", s).strip()


def clean_single_text(text: str) -> dict[str, str]:
    """Return cleaned display text, wrapper-stripped core text, and dedup key."""
    cleaned = remove_pii_and_noise(text)
    core = strip_wrappers(cleaned)
    return {
        "clean_text": cleaned,
        "core_text": core,
        "norm_key": normalize_key(core),
    }


def detect_text_column(df: pd.DataFrame) -> str:
    """Return the text column name, preferring 'text' then 'Feedback'."""
    for candidate in ("text", "Feedback", "feedback", "comment"):
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"CSV must contain a 'text' column. Found columns: {list(df.columns)}"
    )


def clean_dataframe(
    df: pd.DataFrame,
    text_col: Optional[str] = None,
    deduplicate: bool = True,
    dedup_on_core: bool = True,
) -> pd.DataFrame:
    """Clean a feedback DataFrame: drop empties, remove PII/noise, and deduplicate."""
    if df is None or len(df) == 0:
        return pd.DataFrame(
            columns=["Feedback_ID", "text", "clean_text", "core_text", "norm_key", "Date_Time", "Department"]
        )

    out = df.copy()
    col = text_col or detect_text_column(out)

    # Standardize columns while preserving metadata
    out["raw_text"] = out[col].fillna("").astype(str).str.strip()
    if "text" not in out.columns:
        out["text"] = out["raw_text"]
    else:
        out["text"] = out["text"].fillna("").astype(str).str.strip()

    # Drop empty rows before cleaning
    out = out[out["raw_text"] != ""].copy()

    # Clean text and strip wrappers
    out["clean_text"] = out["raw_text"].map(remove_pii_and_noise)
    out["core_text"] = out["clean_text"].map(strip_wrappers)

    # Drop rows that became empty after removing PII/noise
    out = out[out["clean_text"].str.len() >= 3].copy()

    out["norm_key"] = out["core_text" if dedup_on_core else "clean_text"].map(normalize_key)
    out = out[out["norm_key"] != ""].copy()

    if deduplicate:
        out = out.drop_duplicates(subset=["norm_key"], keep="first").copy()

    # Ensure standard optional metadata columns exist
    if "Feedback_ID" not in out.columns:
        out["Feedback_ID"] = [f"FB{idx + 1:04d}" for idx in range(len(out))]
    if "Date_Time" not in out.columns:
        out["Date_Time"] = pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M:%S")
    else:
        out["Date_Time"] = out["Date_Time"].fillna(
            pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M:%S")
        ).astype(str)
    if "Department" not in out.columns:
        out["Department"] = "General"
    else:
        out["Department"] = out["Department"].fillna("General").astype(str).replace("", "General")

    return out.reset_index(drop=True)
