"""Pydantic request and response schemas for the Feedback Analyzer API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

StatusType = Literal["open", "in_progress", "resolved"]
PriorityType = Literal["high", "medium", "low"]


class HealthResponse(BaseModel):
    status: str
    total_comments: int = 0
    total_issues: int = 0


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=2000, description="Single student feedback comment.")
    department: Optional[str] = Field(default="General", max_length=50, description="Optional student department.")
    date_time: Optional[str] = Field(default=None, description="Optional ISO/YYYY-MM-DD HH:MM:SS timestamp.")

    @field_validator("text")
    @classmethod
    def strip_and_check(cls, value: str) -> str:
        s = value.strip()
        if len(s) < 3:
            raise ValueError("Comment text must be at least 3 characters long.")
        return s


class AnalyzeResponse(BaseModel):
    feedback_id: str
    text: str
    clean_text: str
    department: str
    date_time: str
    date_display: str
    type: str
    type_confidence: float
    category: str
    category_confidence: float
    sentiment: str
    sentiment_score: float
    issue_id: str
    matched_existing_issue: bool
    similarity_score: float
    priority_score: float
    priority_level: PriorityType
    owner: str
    action_title: str
    suggested_action: str
    status: StatusType


class UploadResponse(BaseModel):
    filename: str
    raw_rows: int
    processed_rows: int
    duplicates_or_empty_removed: int
    issues_created: int
    processing_seconds: float
    message: str


class SourceComment(BaseModel):
    feedback_id: str
    text: str
    clean_text: str
    department: str
    date_time: str
    date_display: str
    type: str
    category: str
    sentiment: str
    sentiment_score: float


class IssueItem(BaseModel):
    issue_id: str
    title: str
    category: str
    dominant_type: str
    dominant_sentiment: str
    frequency: int
    age_days: float
    priority_score: float
    priority_level: PriorityType
    owner: str
    action_title: str
    suggested_action: str
    status: StatusType
    departments: list[str]
    earliest_date: str
    latest_date: str
    comments: list[SourceComment]


class IssuesResponse(BaseModel):
    total: int
    issues: list[IssueItem]


class FeedbackItem(BaseModel):
    feedback_id: str
    text: str
    clean_text: str
    category: str
    type: str
    sentiment: str
    sentiment_score: float
    priority: PriorityType
    priority_score: float
    department: str
    date_time: str
    date_display: str
    issue_id: str
    status: StatusType


class FeedbackListResponse(BaseModel):
    total: int
    items: list[FeedbackItem]


class SentimentBreakdownItem(BaseModel):
    sentiment: str
    count: int
    percentage: float
    interpretation: str


class StatsResponse(BaseModel):
    total_comments: int
    total_issues: int
    high_priority_count: int
    negative_feedback_count: int
    by_type: dict[str, int]
    by_category: dict[str, int]
    by_sentiment: dict[str, int]
    by_status: dict[str, int]
    by_priority: dict[str, int]
    feedback_by_priority: dict[str, int]
    sentiment_percentages: dict[str, float]
    sentiment_breakdown: list[SentimentBreakdownItem]


class CommonIssueItem(BaseModel):
    category: str
    count: int
    percentage: float


class RecommendedActionItem(BaseModel):
    rank: int
    issue_id: str
    category: str
    title: str
    description: str
    owner: str
    priority: PriorityType
    priority_score: float
    affected_comments: int
    status: StatusType


class InsightsResponse(BaseModel):
    feedback_analysed: int
    negative_feedback: int
    high_priority_issues: int
    high_priority_feedback: int
    priority_summary: dict[str, int]
    complaints_by_priority: dict[str, int]
    common_issues: list[CommonIssueItem]
    recommended_actions: list[RecommendedActionItem]


class StatusUpdateRequest(BaseModel):
    status: StatusType


class StatusUpdateResponse(BaseModel):
    issue_id: str
    title: str
    category: str
    status: StatusType
    priority_score: float
    priority_level: PriorityType
    owner: str
    action_title: str
    suggested_action: str
