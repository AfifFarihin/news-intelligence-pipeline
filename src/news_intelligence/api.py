"""Read-only FastAPI service for predictions and warehouse analytics."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from news_intelligence.classifier import TopicClassifier
from news_intelligence.config import (
    PROJECT_ROOT,
    PipelinePaths,
    confidence_threshold,
)
from news_intelligence.contracts import Topic
from news_intelligence.warehouse import NewsWarehouse


class ClassificationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=1000)
    summary: str = Field(default="", max_length=10000)


def _records(frame: object) -> list[dict[str, object]]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def create_app(project_root: Path = PROJECT_ROOT) -> FastAPI:
    paths = PipelinePaths.from_environment(project_root)
    warehouse = NewsWarehouse(paths.warehouse, paths.sql_dir, read_only=True)
    classifier_cache: dict[str, TopicClassifier] = {}

    def classifier() -> TopicClassifier:
        if "model" not in classifier_cache:
            classifier_cache["model"] = TopicClassifier.load(
                paths.model,
                paths.model_metadata,
                confidence_threshold=confidence_threshold(),
            )
        return classifier_cache["model"]

    application = FastAPI(
        title="News Intelligence API",
        version="0.1.0",
        description="Read-only topic inference and aggregate news analytics.",
    )

    @application.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok" if paths.model.exists() and paths.warehouse.exists() else "setup",
            "model_ready": paths.model.exists(),
            "warehouse_ready": paths.warehouse.exists(),
        }

    @application.post("/classify")
    def classify_text(request: ClassificationRequest) -> dict[str, object]:
        try:
            return classifier().predict_text(
                request.title,
                request.summary,
            ).model_dump()
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @application.get("/articles")
    def articles(
        topic: Topic | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[dict[str, object]]:
        if not paths.warehouse.exists():
            raise HTTPException(status_code=503, detail="Warehouse has not been built")
        return _records(warehouse.recent_articles(limit=limit, topic=topic))

    @application.get("/analytics/topics/daily")
    def daily_topics(
        days: int = Query(default=30, ge=1, le=365),
    ) -> list[dict[str, object]]:
        if not paths.warehouse.exists():
            raise HTTPException(status_code=503, detail="Warehouse has not been built")
        return _records(warehouse.daily_topics(days=days))

    @application.get("/analytics/sources")
    def source_quality() -> list[dict[str, object]]:
        if not paths.warehouse.exists():
            raise HTTPException(status_code=503, detail="Warehouse has not been built")
        return _records(warehouse.source_quality())

    return application


app = create_app()
