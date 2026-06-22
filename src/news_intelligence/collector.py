"""RSS collection, normalization, and deterministic deduplication."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from html.parser import HTMLParser
from time import struct_time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from news_intelligence.contracts import CollectedArticle, FeedSource

TRACKING_PARAMETERS = {"fbclid", "gclid", "mc_cid", "mc_eid"}
USER_AGENT = "news-intelligence-pipeline/0.1 (+portfolio research)"


class CollectionError(RuntimeError):
    """Raised when a feed cannot produce usable records."""


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.fragments: list[str] = []

    def handle_data(self, data: str) -> None:
        self.fragments.append(data)


def strip_markup(value: str | None) -> str:
    """Convert small RSS HTML fragments into plain text."""

    parser = _TextExtractor()
    parser.feed(value or "")
    return " ".join(" ".join(parser.fragments).split())


def canonicalize_url(value: str) -> str:
    """Drop fragments and common tracking parameters from an article URL."""

    parts = urlsplit(value.strip())
    query = [
        (key, item)
        for key, item in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith(("utm_", "at_"))
        and key.lower() not in TRACKING_PARAMETERS
    ]
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path or "/",
            urlencode(sorted(query)),
            "",
        )
    )


def _as_datetime(value: struct_time | None) -> datetime | None:
    if value is None:
        return None
    return datetime(*value[:6], tzinfo=UTC)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def parse_feed(
    content: bytes,
    source: FeedSource,
    collected_at: datetime | None = None,
) -> list[CollectedArticle]:
    """Parse feed bytes into validated, unique article metadata."""

    parsed = feedparser.parse(content)
    if parsed.bozo and not parsed.entries:
        raise CollectionError(f"{source.name} returned invalid RSS")

    observed_at = collected_at or datetime.now(UTC)
    records: dict[str, CollectedArticle] = {}
    for entry in parsed.entries:
        title = strip_markup(entry.get("title"))
        link = entry.get("link")
        if not title or not link:
            continue
        summary = strip_markup(entry.get("summary") or entry.get("description"))
        canonical_url = canonicalize_url(str(link))
        content_hash = _digest(f"{title.casefold()}\n{summary.casefold()}")
        article_id = _digest(canonical_url or content_hash)
        published = _as_datetime(
            entry.get("published_parsed") or entry.get("updated_parsed")
        )
        records[article_id] = CollectedArticle(
            article_id=article_id,
            source_name=source.name,
            expected_topic=source.expected_topic,
            title=title,
            summary=summary,
            url=canonical_url,
            published_at=published,
            collected_at=observed_at,
            content_hash=content_hash,
        )

    if not records:
        raise CollectionError(f"{source.name} contained no usable entries")
    return list(records.values())


@retry(
    retry=retry_if_exception_type((httpx.HTTPError, CollectionError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)
def fetch_feed(source: FeedSource, timeout_seconds: float = 15.0) -> list[CollectedArticle]:
    """Fetch one public RSS feed with bounded retries."""

    with httpx.Client(
        follow_redirects=True,
        timeout=timeout_seconds,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        response = client.get(str(source.url))
        response.raise_for_status()
    return parse_feed(response.content, source)


def collect_sources(
    sources: list[FeedSource],
) -> tuple[list[CollectedArticle], dict[str, str]]:
    """Collect all configured sources without losing successful partial results."""

    records: dict[str, CollectedArticle] = {}
    failures: dict[str, str] = {}
    for source in sources:
        try:
            for article in fetch_feed(source):
                records.setdefault(article.article_id, article)
        except (httpx.HTTPError, CollectionError) as error:
            failures[source.name] = str(error)
    return list(records.values()), failures
