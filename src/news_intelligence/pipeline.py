"""Sequential pipeline stages shared by the CLI, Prefect flow, and tests."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

from news_intelligence.classifier import TopicClassifier
from news_intelligence.collector import fetch_feed
from news_intelligence.contracts import (
    ClassifiedArticle,
    CollectedArticle,
    FeedSource,
    PipelineResult,
)
from news_intelligence.warehouse import NewsWarehouse

FeedFetcher = Callable[[FeedSource], list[CollectedArticle]]


def collect_stage(
    sources: list[FeedSource],
    fetcher: FeedFetcher = fetch_feed,
) -> tuple[list[CollectedArticle], dict[str, str]]:
    """Collect configured sources and retain successful partial results."""

    by_id: dict[str, CollectedArticle] = {}
    seen_content: set[str] = set()
    failures: dict[str, str] = {}
    for source in sources:
        try:
            articles = fetcher(source)
        except Exception as error:
            failures[source.name] = str(error)
            continue
        for article in articles:
            if article.content_hash in seen_content:
                continue
            seen_content.add(article.content_hash)
            by_id.setdefault(article.article_id, article)
    return list(by_id.values()), failures


def classify_stage(
    articles: list[CollectedArticle],
    classifier: TopicClassifier,
) -> list[ClassifiedArticle]:
    return classifier.classify(articles)


def persist_stage(
    articles: list[ClassifiedArticle],
    warehouse: NewsWarehouse,
) -> int:
    warehouse.initialize()
    written = warehouse.upsert_articles(articles)
    warehouse.refresh_analytics()
    return written


def execute_pipeline(
    sources: list[FeedSource],
    classifier: TopicClassifier,
    warehouse: NewsWarehouse,
    fetcher: FeedFetcher = fetch_feed,
) -> PipelineResult:
    """Run one idempotent pipeline cycle."""

    run_id = str(uuid4())
    started_at = datetime.now(UTC)
    articles, failures = collect_stage(sources, fetcher=fetcher)
    classified = classify_stage(articles, classifier)
    written = persist_stage(classified, warehouse)
    succeeded = len(sources) - len(failures)

    if failures and succeeded:
        status = "partial"
    elif failures:
        status = "failed"
    else:
        status = "completed"

    result = PipelineResult(
        run_id=run_id,
        started_at=started_at,
        completed_at=datetime.now(UTC),
        status=status,
        sources_attempted=len(sources),
        sources_succeeded=succeeded,
        articles_collected=len(articles),
        articles_written=written,
        low_confidence_articles=sum(article.needs_review for article in classified),
        failures=failures,
    )
    warehouse.record_run(result)
    return result
