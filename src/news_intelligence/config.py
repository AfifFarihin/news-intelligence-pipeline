"""Configuration loading and project paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from news_intelligence.contracts import FeedSource

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelinePaths:
    """Filesystem locations used by the local pipeline."""

    project_root: Path
    warehouse: Path
    model: Path
    model_metadata: Path
    feed_config: Path
    sql_dir: Path

    @classmethod
    def from_environment(cls, project_root: Path = PROJECT_ROOT) -> "PipelinePaths":
        root = project_root.resolve()

        def resolve(value: str) -> Path:
            path = Path(value)
            return path if path.is_absolute() else root / path

        model = resolve(
            os.getenv("NEWS_MODEL_PATH", "outputs/models/topic_classifier.joblib")
        )
        return cls(
            project_root=root,
            warehouse=resolve(
                os.getenv("NEWS_WAREHOUSE_PATH", "data/warehouse/news.duckdb")
            ),
            model=model,
            model_metadata=model.with_suffix(".metadata.json"),
            feed_config=resolve(os.getenv("NEWS_FEED_CONFIG", "config/feeds.yml")),
            sql_dir=root / "sql",
        )


def confidence_threshold() -> float:
    """Return the configured human-review threshold."""

    value = float(os.getenv("NEWS_CONFIDENCE_THRESHOLD", "0.60"))
    if not 0.0 <= value <= 1.0:
        raise ValueError("NEWS_CONFIDENCE_THRESHOLD must be between 0 and 1")
    return value


def load_feed_sources(path: Path) -> list[FeedSource]:
    """Load and validate RSS source definitions."""

    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw_feeds = payload.get("feeds", [])
    if not raw_feeds:
        raise ValueError(f"No feeds are configured in {path}")
    sources = [FeedSource.model_validate(item) for item in raw_feeds]
    urls = [str(source.url) for source in sources]
    if len(urls) != len(set(urls)):
        raise ValueError("Feed URLs must be unique")
    return sources
