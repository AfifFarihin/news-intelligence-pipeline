from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pytest

from news_intelligence.collector import CollectionError, parse_feed
from news_intelligence.contracts import ClassifiedArticle, FeedSource
from news_intelligence.pipeline import execute_pipeline
from news_intelligence.warehouse import NewsWarehouse

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ExpectedTopicClassifier:
    model_version = "fixture-v1"

    def classify(self, articles):
        topics = ["World", "Sports", "Business", "Sci/Tech"]
        classified = []
        for index, article in enumerate(articles):
            confidence = 0.55 if index == 0 else 0.95
            classified.append(
                ClassifiedArticle(
                    **article.model_dump(),
                    predicted_topic=topics[index],
                    confidence=confidence,
                    needs_review=confidence < 0.60,
                    model_version=self.model_version,
                )
            )
        return classified


def test_pipeline_is_idempotent_and_refreshes_analytics(tmp_path: Path) -> None:
    source = FeedSource(
        name="Synthetic",
        url="https://example.com/rss.xml",
        expected_topic="World",
    )

    def fixture_fetcher(active_source: FeedSource):
        return parse_feed(
            (FIXTURES / "sample_feed.xml").read_bytes(),
            active_source,
            collected_at=datetime(2026, 6, 21, tzinfo=UTC),
        )

    warehouse_path = tmp_path / "news.duckdb"
    warehouse = NewsWarehouse(warehouse_path, PROJECT_ROOT / "sql")
    first = execute_pipeline(
        [source],
        ExpectedTopicClassifier(),
        warehouse,
        fetcher=fixture_fetcher,
    )
    second = execute_pipeline(
        [source],
        ExpectedTopicClassifier(),
        warehouse,
        fetcher=fixture_fetcher,
    )

    with duckdb.connect(str(warehouse_path)) as connection:
        article_count = connection.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        summary_count = connection.execute(
            "SELECT COUNT(*) FROM daily_topic_summary"
        ).fetchone()[0]
        run_count = connection.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0]

    assert first.status == "completed"
    assert second.status == "completed"
    assert first.low_confidence_articles == 1
    assert article_count == 4
    assert summary_count == 4
    assert run_count == 2

    read_only = NewsWarehouse(
        warehouse_path,
        PROJECT_ROOT / "sql",
        read_only=True,
    )
    assert len(read_only.recent_articles()) == 4
    with pytest.raises(PermissionError, match="read-only"):
        read_only.initialize()


def test_pipeline_preserves_partial_success(tmp_path: Path) -> None:
    working = FeedSource(name="Working", url="https://example.com/working.xml")
    broken = FeedSource(name="Broken", url="https://example.com/broken.xml")

    def partial_fetcher(source: FeedSource):
        if source.name == "Broken":
            raise CollectionError("synthetic feed failure")
        return parse_feed(
            (FIXTURES / "sample_feed.xml").read_bytes(),
            source,
            collected_at=datetime(2026, 6, 21, tzinfo=UTC),
        )

    result = execute_pipeline(
        [working, broken],
        ExpectedTopicClassifier(),
        NewsWarehouse(tmp_path / "news.duckdb", PROJECT_ROOT / "sql"),
        fetcher=partial_fetcher,
    )

    assert result.status == "partial"
    assert result.sources_succeeded == 1
    assert result.articles_written == 4
    assert "Broken" in result.failures
