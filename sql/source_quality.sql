CREATE OR REPLACE TABLE source_quality AS
SELECT
    source_name,
    COUNT(*) AS article_count,
    AVG(confidence) AS average_confidence,
    AVG(CASE WHEN needs_review THEN 1.0 ELSE 0.0 END) AS review_rate,
    AVG(
        CASE
            WHEN expected_topic IS NULL THEN NULL
            WHEN expected_topic = predicted_topic THEN 1.0
            ELSE 0.0
        END
    ) AS expected_topic_match_rate,
    MAX(collected_at) AS last_collected_at
FROM articles
GROUP BY 1;
