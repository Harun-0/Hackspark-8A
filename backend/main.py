"""FastAPI server for the AI-Powered Student Feedback Analyzer."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    FeedbackListResponse,
    HealthResponse,
    InsightsResponse,
    IssuesResponse,
    StatsResponse,
    StatusUpdateRequest,
    StatusUpdateResponse,
    UploadResponse,
)
from src.pipeline import (
    ModelBundle,
    analyze_single_comment,
    get_feedback_list,
    get_insights,
    get_issues_with_comments,
    get_stats,
    load_models,
    run_batch_pipeline,
    update_issue_status,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def create_app(bundle_override: ModelBundle | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if bundle_override is not None:
            app.state.models = bundle_override
        else:
            app.state.models = load_models()
        yield

    app = FastAPI(
        title="FeedbackAI Student Feedback Analyzer API",
        description=(
            "Classifies student feedback, detects sentiment, groups similar issues, "
            "ranks priority (high/medium/low), and recommends administrative actions."
        ),
        version="1.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    def health():
        st = get_stats()
        return HealthResponse(
            status="ok",
            total_comments=st["total_comments"],
            total_issues=st["total_issues"],
        )

    @app.post("/analyze", response_model=AnalyzeResponse)
    def analyze(payload: AnalyzeRequest):
        try:
            result = analyze_single_comment(
                text=payload.text,
                bundle=app.state.models,
                department=payload.department or "General",
                date_time=payload.date_time,
            )
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc

    @app.post("/upload", response_model=UploadResponse)
    async def upload_csv(file: UploadFile = File(...)):
        filename = file.filename or "upload.csv"
        if not filename.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only .csv files are supported.")

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="CSV file exceeds the 10 MB limit.")

        try:
            text_stream = io.StringIO(raw_bytes.decode("utf-8-sig"))
            df = pd.read_csv(text_stream)
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="CSV file must be UTF-8 encoded.") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {exc}") from exc

        if "text" not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"CSV must contain a 'text' column. Found columns: {list(df.columns)}",
            )
        if len(df) == 0:
            raise HTTPException(status_code=400, detail="Uploaded CSV contains no data rows.")

        try:
            summary = run_batch_pipeline(
                raw_df=df,
                bundle=app.state.models,
                text_col="text",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc

        return UploadResponse(
            filename=filename,
            raw_rows=summary["raw_rows"],
            processed_rows=summary["processed_rows"],
            duplicates_or_empty_removed=summary["duplicates_or_empty_removed"],
            issues_created=summary["issues_created"],
            processing_seconds=summary["processing_seconds"],
            message=f"Processed {summary['processed_rows']} unique comments into {summary['issues_created']} issues.",
        )

    @app.get("/feedback", response_model=FeedbackListResponse)
    def list_feedback(
        sentiment: Optional[str] = Query(default=None, description="Filter by positive, neutral, or negative."),
        priority: Optional[str] = Query(default=None, description="Filter by high, medium, or low."),
        category: Optional[str] = Query(default=None, description="Filter by category name."),
        type: Optional[str] = Query(default=None, description="Filter by complaint, suggestion, or praise."),
        status: Optional[str] = Query(default=None, description="Filter by open, in_progress, or resolved."),
        search: Optional[str] = Query(default=None, description="Search feedback ID, text, category, or department."),
        sort: str = Query(default="date_desc", description="Sort order: date_desc, date_asc, or priority_desc."),
        limit: int = Query(default=500, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
    ):
        try:
            return get_feedback_list(
                sentiment=sentiment,
                priority=priority,
                category=category,
                type_filter=type,
                status=status,
                search=search,
                sort=sort,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/issues", response_model=IssuesResponse)
    def list_issues(
        status: Optional[str] = Query(default=None, description="Filter by open, in_progress, or resolved."),
        category: Optional[str] = Query(default=None, description="Filter by exact category name."),
        priority_level: Optional[str] = Query(default=None, description="Filter by high, medium, or low."),
        search: Optional[str] = Query(default=None, description="Search issue ID, title, category, owner, or comments."),
    ):
        try:
            issues = get_issues_with_comments(
                status=status,
                category=category,
                priority_level=priority_level,
                search=search,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return IssuesResponse(total=len(issues), issues=issues)

    @app.get("/stats", response_model=StatsResponse)
    def stats():
        return get_stats()

    @app.get("/insights", response_model=InsightsResponse)
    def insights(
        top_actions: int = Query(default=5, ge=1, le=20, description="Number of recommended actions to return."),
    ):
        return get_insights(top_actions=top_actions)

    @app.patch("/issues/{issue_id}", response_model=StatusUpdateResponse)
    def patch_issue_status(issue_id: str, payload: StatusUpdateRequest):
        try:
            updated = update_issue_status(
                issue_id=issue_id,
                new_status=payload.status,
                lock=app.state.models.lock,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return StatusUpdateResponse(
            issue_id=str(updated["issue_id"]),
            title=str(updated["title"]),
            category=str(updated["category"]),
            status=str(updated["status"]),
            priority_score=float(updated["priority_score"]),
            priority_level=str(updated["priority_level"]),
            owner=str(updated["owner"]),
            action_title=str(updated["action_title"]),
            suggested_action=str(updated["suggested_action"]),
        )

    return app


app = create_app()
