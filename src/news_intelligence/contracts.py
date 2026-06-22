"""Typed contracts passed between pipeline stages."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

Topic = Literal["World", "Sports", "Business", "Sci/Tech"]


class FeedSource(BaseModel):
    """A configured public RSS source."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, max_length=100)
    url: HttpUrl
    expected_topic: Topic | None = None


class CollectedArticle(BaseModel):
    """Validated metadata collected from an RSS item."""

    model_config = ConfigDict(frozen=True)

    article_id: str = Field(min_length=64, max_length=64)
    source_name: str
    expected_topic: Topic | None = None
    title: str = Field(min_length=1, max_length=1000)
    summary: str = Field(max_length=10000)
    url: HttpUrl
    published_at: datetime | None = None
    collected_at: datetime
    content_hash: str = Field(min_length=64, max_length=64)

    @field_validator("title", "summary")
    @classmethod
    def normalize_space(cls, value: str) -> str:
        return " ".join(value.split())

    @property
    def model_text(self) -> str:
        return f"{self.title} {self.summary}".strip()


class ClassifiedArticle(CollectedArticle):
    """An article enriched with a topic prediction."""

    predicted_topic: Topic
    confidence: float = Field(ge=0.0, le=1.0)
    needs_review: bool
    model_version: str = Field(min_length=1)


class PipelineResult(BaseModel):
    """Aggregate outcome for one collection run."""

    run_id: str
    started_at: datetime
    completed_at: datetime
    status: Literal["completed", "partial", "failed"]
    sources_attempted: int = Field(ge=0)
    sources_succeeded: int = Field(ge=0)
    articles_collected: int = Field(ge=0)
    articles_written: int = Field(ge=0)
    low_confidence_articles: int = Field(ge=0)
    failures: dict[str, str] = Field(default_factory=dict)


class TextPrediction(BaseModel):
    """Prediction returned by the API and dashboard."""

    topic: Topic
    confidence: float = Field(ge=0.0, le=1.0)
    needs_review: bool
    probabilities: dict[Topic, float]
    model_version: str
