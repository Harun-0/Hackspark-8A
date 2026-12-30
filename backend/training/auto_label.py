"""
Auto-label deduplicated core feedback comments for `type` and `category`.

Why this exists:
  backend/data/feedbackai_500.csv has NO `type` or `category` labels.
  This script strips boilerplate wrappers, deduplicates to the unique core
  comments, assigns clean silver labels using:
    - Category: high-precision campus topic keywords + MiniLM semantic prototype fallback
    - Type: calibrated RoBERTa sentiment (already cached for sentiment.py) + phrasing cues
  and writes data/labeled_core.csv so training/train.py can train fast
  TF-IDF + Logistic Regression pipelines.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.actions import CATEGORIES
from src.clean import clean_dataframe
from src.group import IssueGrouper
from src.sentiment import SentimentAnalyzer

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = BACKEND_DIR / "data" / "feedbackai_500.csv"
DEFAULT_OUTPUT = BACKEND_DIR / "data" / "labeled_core.csv"

# Ordered specific-to-general patterns so e.g. "wifi in library" or "bus routing" hits accurately
CATEGORY_KEYWORDS: list[tuple[str, re.Pattern[str]]] = [
    (
        "IT & Wi-Fi",
        re.compile(
            r"\b(wi-?fi|wifi|internet|network|router|bandwidth|signal|iums|server|portal|"
            r"website|web site|online system|erp|software|login|download|broadband)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Transport",
        re.compile(
            r"\b(bus|buses|route|routing|transport|transportation|shuttle|commute|pickup|"
            r"driver|parking|vehicle|campus bus)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Library",
        re.compile(
            r"\b(library|librarian|reading room|books?|textbook|borrow|study room|"
            r"study space|loud talking|quiet study)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Administration & Fees",
        re.compile(
            r"\b(fee|fees|tuition|scholarship|payment|taka|certificate|transcript|"
            r"studentship|office visit|multiple office|registrar|admin|administration|"
            r"accounts?|clearance|document|paperwork|registration|admission|billing|"
            r"fine|refund|cost a student|costs a student|transaction|waiver|verification)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Examinations & Grading",
        re.compile(
            r"\b(exam|exams|examination|quiz|quizzes|mid-?term|final exam|marks?|grade|"
            r"grades|grading|cgpa|gpa|result|results|evaluation|evaluat|question pattern|"
            r"question paper|assessment|script|viva|marking|recheck|retake|syllabus coverage|"
            r"percentage)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Infrastructure & Facilities",
        re.compile(
            r"\b(washroom|toilet|restroom|bathroom|water|drinking water|electricity|power|"
            r"wiring|wire|electrical|light|lights|fan|fans|ac|acs|air condition|projector|"
            r"microphone|mic|speaker|sound|charging port|socket|outlet|chair|desk|bench|"
            r"furniture|elevator|lift|window|glass|door|room|classroom|building|floor|"
            r"cleanliness|dirty|hygiene|repair|maintenance|equipment|hardware|pc|computer lab|"
            r"lab entrance|broken|faulty|heat|hot|ventilation|seating)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Academics & Faculty",
        re.compile(
            r"\b(teacher|teachers|faculty|faculties|lecturer|lecturers|professor|professors|"
            r"instructor|adviser|advisor|course|courses|curriculum|syllabus|lecture|lectures|"
            r"teaching|class|classes|lab work|lab duration|experiment|assignment|project|"
            r"group member|academic|study|learning|depth|punctuality|subject|grip|"
            r"interaction|mentor|practical|semester|credit|section|materials?|resources?|"
            r"homework|presentation|thesis|research)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Campus Life & Welfare",
        re.compile(
            r"\b(prayer|namaj|namaz|mosque|lunch|break|routine|canteen|cafeteria|food|"
            r"meal|privacy|safety|security|guard|medical|health|clinic|counseling|"
            r"mental|stress|load|club|clubs|sports|playground|gym|hostel|dorm|event|"
            r"cultural|common room|female|male|gender|welfare|comfort|environment|"
            r"campus life|discipline|bullying|harassment|noise|crowd)\b",
            re.IGNORECASE,
        ),
    ),
]

CATEGORY_PROTOTYPES: dict[str, str] = {
    "Academics & Faculty": (
        "Teaching quality, faculty lectures, course syllabus, lab learning, academic advisor, "
        "group projects, and classroom instruction."
    ),
    "Examinations & Grading": (
        "Quizzes, midterm and final exams, grading fairness, marks, question paper pattern, "
        "result publication, and student evaluation."
    ),
    "IT & Wi-Fi": (
        "Campus Wi-Fi speed, missing network signal, routers, internet connectivity, "
        "online student portal, website, and server downtime."
    ),
    "Infrastructure & Facilities": (
        "Classroom lights, AC, electricity outages, exposed wiring, lab equipment, "
        "charging ports, washrooms, windows, microphones, repairs, and building maintenance."
    ),
    "Library": (
        "University library books, reading room seating, quiet study environment, "
        "borrowing time limits, and study spaces."
    ),
    "Administration & Fees": (
        "Tuition fees, scholarship adjustments, certificate costs, online payment failures, "
        "multiple office visits, paperwork, registrar, and administrative delays."
    ),
    "Transport": (
        "University bus routing, shuttle timing, commute problems, pickup schedules, "
        "bus overcrowding, and campus parking."
    ),
    "Campus Life & Welfare": (
        "Prayer room space, lunch break in class routine, student workload, canteen food, "
        "privacy, safety, clubs, sports, and student welfare."
    ),
}

# Re-check: if comment has prayer/lunch/routine or privacy, prefer Campus Life & Welfare over generic words
PRIORITY_OVERRIDES: list[tuple[str, re.Pattern[str]]] = [
    ("Transport", re.compile(r"\b(bus|buses|routing system of the bus|transport|commute|parking)\b", re.I)),
    ("IT & Wi-Fi", re.compile(r"\b(wi-?fi|wifi|internet|router|iums|server)\b", re.I)),
    ("Library", re.compile(r"\b(library|reading room|borrow(?:ing)? books?)\b", re.I)),
    ("Administration & Fees", re.compile(r"\b(fee payment|payment portal|payment verification|scholarship|studentship certificate|office visits?|tuition)\b", re.I)),
    ("Campus Life & Welfare", re.compile(r"\b(prayer|lunch|canteen|cafeteria|privacy|common room|medical|counseling|workload|too much load)\b", re.I)),
]

SUGGESTION_RE = re.compile(
    r"\b(should|could|suggest|recommend|propose|would be better|consider|"
    r"please add|please introduce|please provide|please replace|need to add|"
    r"needs to be|must be replaced|allocated by|selected by|should use|"
    r"should have|should be free|should be increased|should be provided|"
    r"ought to|it would help if|hope to see)\b",
    re.IGNORECASE,
)
PROBLEM_RE = re.compile(
    r"\b(not|no\b|never|missing|lack|lacks|lacking|fail|fails|failed|failing|"
    r"problem|problems|issue|issues|delay|delayed|delays|difficult|hard|"
    r"insufficient|inadequate|overcrowded|faulty|broken|exposed|unfair|"
    r"poor|bad|slow|weak|down|unable|suffer|suffering|cost|costs|"
    r"multiple office visits|lag|lags|loses|lost|uneven|dirty|loud|"
    r"noisy|less|only for marks|does not|do not|don't|doesn't|can't|cannot|"
    r"too much|too long|too short|very long|very less|shortage|unavailable|"
    r"not reflected|not properly|not maintained|complain|complaint|disappear|disconnect)\b",
    re.IGNORECASE,
)
PRAISE_RE = re.compile(
    r"\b(good|great|excellent|awesome|wonderful|amazing|best|nice|love|loved|like|"
    r"liked|satisfied|happy|helpful|supportive|friendly|smooth|well maintained|"
    r"properly covered|appreciate|thank|thanks|impressive|enjoy|enjoyed|"
    r"very hard for us|punctual|organized|cooperative|fantastic|superb)\b",
    re.IGNORECASE,
)


def _assign_category(
    text: str,
    emb: np.ndarray,
    proto_embs: np.ndarray,
    proto_names: list[str],
) -> tuple[str, str]:
    """Assign category using specific overrides, keyword matching, then MiniLM similarity."""
    for cat, pattern in PRIORITY_OVERRIDES:
        if pattern.search(text):
            return cat, "override_keyword"

    scores: dict[str, int] = {}
    for cat, pattern in CATEGORY_KEYWORDS:
        hits = len(pattern.findall(text))
        if hits > 0:
            scores[cat] = hits

    if scores:
        # Tie-break with MiniLM cosine similarity
        sims = {proto_names[i]: float(emb @ proto_embs[i]) for i in range(len(proto_names))}
        best_cat = max(scores.keys(), key=lambda c: (scores[c], sims.get(c, 0.0)))
        return best_cat, "keyword"

    sims = emb @ proto_embs.T
    best_idx = int(np.argmax(sims))
    return proto_names[best_idx], "embedding_proto"


def _assign_type(text: str, sentiment: str, sentiment_score: float) -> str:
    """Assign complaint / suggestion / praise from calibrated sentiment + cues."""
    has_sugg = bool(SUGGESTION_RE.search(text))
    has_prob = bool(PROBLEM_RE.search(text))
    has_praise = bool(PRAISE_RE.search(text))

    # Pure praise: positive sentiment without problem/suggestion cues
    if sentiment == "positive" and not has_prob and not has_sugg:
        return "praise"

    # Explicit positive praise phrase with no real complaint/suggestion
    if has_praise and not has_prob and not has_sugg and sentiment != "negative":
        return "praise"

    # Mixed sentence like "everything is good but ..." or "good teaching but too much load"
    if has_prob and has_praise and re.search(r"\b(but|however|although|except|thing is)\b", text, re.I):
        return "suggestion" if has_sugg else "complaint"

    # Suggestions proposing concrete changes/additions
    if has_sugg and sentiment != "positive":
        return "suggestion"
    if has_sugg and has_prob:
        return "suggestion"

    # Clear problems / negative sentiment
    if sentiment == "negative" or has_prob:
        return "complaint"

    # Strong positive fallback even if weak cue
    if sentiment == "positive" and sentiment_score >= 0.65:
        return "praise"

    # Default remaining neutral comments without praise words to suggestion/complaint safely
    if has_praise:
        return "praise"
    return "complaint"


def auto_label(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
) -> pd.DataFrame:
    print(f"Loading raw data from {input_path}...")
    raw_df = pd.read_csv(input_path)
    cleaned_df = clean_dataframe(raw_df, deduplicate=True, dedup_on_core=True)
    texts = cleaned_df["core_text"].astype(str).tolist()
    print(f"Unique core comments after wrapper-stripping & dedup: {len(texts)} (from {len(raw_df)} rows)")

    print("Running RoBERTa sentiment on core comments...")
    sent_analyzer = SentimentAnalyzer()
    sent_results = sent_analyzer.predict_batch(texts, batch_size=32)

    print("Loading MiniLM embeddings for category prototype matching...")
    grouper = IssueGrouper()
    proto_names = list(CATEGORIES)
    proto_texts = [CATEGORY_PROTOTYPES[c] for c in proto_names]
    proto_embs = grouper.encode(proto_texts, batch_size=16)
    text_embs = grouper.encode(texts, batch_size=64)

    pred_categories: list[str] = []
    cat_sources: list[str] = []
    pred_types: list[str] = []

    for i, txt in enumerate(texts):
        cat, src = _assign_category(txt, text_embs[i], proto_embs, proto_names)
        t_label = _assign_type(
            txt,
            sent_results[i]["sentiment"],
            float(sent_results[i]["sentiment_score"]),
        )
        pred_categories.append(cat)
        cat_sources.append(src)
        pred_types.append(t_label)

    out_df = pd.DataFrame(
        {
            "Feedback_ID": cleaned_df["Feedback_ID"],
            "text": cleaned_df["core_text"],
            "norm_key": cleaned_df["norm_key"],
            "Department": cleaned_df["Department"],
            "Date_Time": cleaned_df["Date_Time"],
            "type": pred_types,
            "category": pred_categories,
            "category_rule_source": cat_sources,
            "sentiment": [s["sentiment"] for s in sent_results],
            "sentiment_score": [s["sentiment_score"] for s in sent_results],
            "label_source": "auto_hybrid_rules_minilm_roberta",
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nSaved {len(out_df)} labeled core rows to {output_path}")
    print("\nType distribution:")
    print(out_df["type"].value_counts().to_string())
    print("\nCategory distribution:")
    print(out_df["category"].value_counts().to_string())
    print("\nCategory source breakdown:")
    print(out_df["category_rule_source"].value_counts().to_string())
    print("\nSentiment distribution:")
    print(out_df["sentiment"].value_counts().to_string())
    print("\nSample 15 labeled rows:")
    for _, row in out_df.iloc[:: max(1, len(out_df) // 15)].head(15).iterrows():
        print(f"  [{row['type']:10s} | {row['category']:27s} | {row['sentiment']:8s}] {row['text'][:85]}")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-label student feedback dataset.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    auto_label(args.input, args.output)


if __name__ == "__main__":
    main()
