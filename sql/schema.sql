CREATE TABLE IF NOT EXISTS articles (
    article_id VARCHAR PRIMARY KEY,
    source_name VARCHAR NOT NULL,
    expected_topic VARCHAR,
    title VARCHAR NOT NULL,
    summary VARCHAR NOT NULL,
    url VARCHAR NOT NULL,
    published_at TIMESTAMPTZ,
    collected_at TIMESTAMPTZ NOT NULL,
    predicted_topic VARCHAR NOT NULL,
    confidence DOUBLE NOT NULL,
    needs_review BOOLEAN NOT NULL,
    model_version VARCHAR NOT NULL,
    content_hash VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id VARCHAR PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL,
    completed_at TIMESTAMPTZ NOT NULL,
    status VARCHAR NOT NULL,
    sources_attempted INTEGER NOT NULL,
    sources_succeeded INTEGER NOT NULL,
    articles_collected INTEGER NOT NULL,
    articles_written INTEGER NOT NULL,
    low_confidence_articles INTEGER NOT NULL,
    error_message VARCHAR
);
