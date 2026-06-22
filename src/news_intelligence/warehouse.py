"""DuckDB persistence and analytical query helpers."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from news_intelligence.contracts import ClassifiedArticle, PipelineResult

ARTICLE_COLUMNS = [
    "article_id",
    "source_name",
    "expected_topic",
    "title",
    "summary",
    "url",
    "published_at",
    "collected_at",
    "predicted_topic",
    "confidence",
    "needs_review",
    "model_version",
    "content_hash",
]


class NewsWarehouse:
    """Idempotent local analytical warehouse."""

    def __init__(
        self,
        path: Path,
        sql_dir: Path,
        read_only: bool = False,
    ) -> None:
        self.path = path
        self.sql_dir = sql_dir
        self.read_only = read_only

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if self.read_only and not self.path.exists():
            raise FileNotFoundError(f"Warehouse not found at {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return duckdb.connect(str(self.path), read_only=self.read_only)

    def _require_writable(self) -> None:
        if self.read_only:
            raise PermissionError("This warehouse connection is read-only")

    def initialize(self) -> None:
        self._require_writable()
        schema = (self.sql_dir / "schema.sql").read_text(encoding="utf-8")
        with self._connect() as connection:
            connection.execute(schema)

    def upsert_articles(self, articles: list[ClassifiedArticle]) -> int:
        self._require_writable()
        if not articles:
            return 0
        frame = pd.DataFrame([article.model_dump(mode="json") for article in articles])
        frame["url"] = frame["url"].astype(str)
        frame = frame[ARTICLE_COLUMNS]
        assignments = ", ".join(
            f"{column} = excluded.{column}"
            for column in ARTICLE_COLUMNS
            if column != "article_id"
        )
        with self._connect() as connection:
            connection.register("incoming_articles", frame)
            connection.execute(
                f"""
                INSERT INTO articles
                SELECT * FROM incoming_articles
                ON CONFLICT (article_id) DO UPDATE SET {assignments}
                """
            )
        return len(frame)

    def record_run(self, result: PipelineResult) -> None:
        self._require_writable()
        failure_message = (
            "; ".join(f"{name}: {message}" for name, message in result.failures.items())
            or None
        )
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO pipeline_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    completed_at = excluded.completed_at,
                    status = excluded.status,
                    sources_attempted = excluded.sources_attempted,
                    sources_succeeded = excluded.sources_succeeded,
                    articles_collected = excluded.articles_collected,
                    articles_written = excluded.articles_written,
                    low_confidence_articles = excluded.low_confidence_articles,
                    error_message = excluded.error_message
                """,
                [
                    result.run_id,
                    result.started_at,
                    result.completed_at,
                    result.status,
                    result.sources_attempted,
                    result.sources_succeeded,
                    result.articles_collected,
                    result.articles_written,
                    result.low_confidence_articles,
                    failure_message,
                ],
            )

    def refresh_analytics(self) -> None:
        self._require_writable()
        with self._connect() as connection:
            for filename in ("daily_topic_summary.sql", "source_quality.sql"):
                connection.execute((self.sql_dir / filename).read_text(encoding="utf-8"))

    def recent_articles(
        self,
        limit: int = 100,
        topic: str | None = None,
    ) -> pd.DataFrame:
        where_clause = "WHERE predicted_topic = ?" if topic else ""
        parameters = [topic, limit] if topic else [limit]
        with self._connect() as connection:
            return connection.execute(
                f"""
                SELECT title, source_name, predicted_topic, confidence, needs_review,
                       published_at, url
                FROM articles
                {where_clause}
                ORDER BY COALESCE(published_at, collected_at) DESC
                LIMIT ?
                """,
                parameters,
            ).fetchdf()

    def daily_topics(self, days: int = 30) -> pd.DataFrame:
        with self._connect() as connection:
            return connection.execute(
                """
                SELECT *
                FROM daily_topic_summary
                WHERE article_date >= CURRENT_DATE - CAST(? AS INTEGER)
                ORDER BY article_date, predicted_topic
                """,
                [days],
            ).fetchdf()

    def source_quality(self) -> pd.DataFrame:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM source_quality ORDER BY source_name"
            ).fetchdf()

    def latest_run(self) -> pd.DataFrame:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM pipeline_runs ORDER BY completed_at DESC LIMIT 1"
            ).fetchdf()
