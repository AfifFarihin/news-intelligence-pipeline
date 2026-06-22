from datetime import UTC, datetime
from pathlib import Path

from news_intelligence.collector import canonicalize_url, parse_feed, strip_markup
from news_intelligence.contracts import FeedSource

FIXTURES = Path(__file__).parent / "fixtures"


def test_canonicalize_url_removes_tracking_and_fragment() -> None:
    assert (
        canonicalize_url(
            "HTTPS://Example.COM/story?utm_source=test&at_medium=RSS&b=2&a=1#section"
        )
        == "https://example.com/story?a=1&b=2"
    )


def test_strip_markup_keeps_readable_text() -> None:
    assert strip_markup("<p>One <strong>clear</strong> sentence.</p>") == (
        "One clear sentence."
    )


def test_parse_feed_produces_typed_unique_articles() -> None:
    source = FeedSource(
        name="Synthetic",
        url="https://example.com/rss.xml",
        expected_topic="World",
    )
    articles = parse_feed(
        (FIXTURES / "sample_feed.xml").read_bytes(),
        source,
        collected_at=datetime(2026, 6, 21, tzinfo=UTC),
    )

    assert len(articles) == 4
    assert len({article.article_id for article in articles}) == 4
    assert str(articles[0].url) == "https://example.com/world/aid"
    assert "<p>" not in articles[0].summary
    assert all(article.collected_at.tzinfo is not None for article in articles)
