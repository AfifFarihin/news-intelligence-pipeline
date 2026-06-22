CREATE OR REPLACE TABLE daily_topic_summary AS
SELECT
    CAST(COALESCE(published_at, collected_at) AS DATE) AS article_date,
    predicted_topic,
    COUNT(*) AS article_count,
    AVG(confidence) AS average_confidence,
    SUM(CASE WHEN needs_review THEN 1 ELSE 0 END) AS review_count
FROM articles
GROUP BY 1, 2;
