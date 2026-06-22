import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from news_intelligence.classifier import TopicClassifier


def fitted_classifier() -> TopicClassifier:
    texts = [
        "government diplomacy international election",
        "team match tournament championship",
        "stocks company market bank",
        "software chip computer technology",
    ] * 3
    labels = ["World", "Sports", "Business", "Sci/Tech"] * 3
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("model", LogisticRegression(max_iter=200, random_state=42)),
        ]
    ).fit(texts, labels)
    return TopicClassifier(pipeline, model_version="test-v1", confidence_threshold=0.40)


def test_predict_text_returns_probabilities_and_version() -> None:
    prediction = fitted_classifier().predict_text(
        "Technology company unveils a new computer chip"
    )

    assert prediction.topic == "Sci/Tech"
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)
    assert prediction.model_version == "test-v1"


def test_predict_text_rejects_blank_input() -> None:
    with pytest.raises(ValueError, match="headline or summary"):
        fitted_classifier().predict_text("   ")
