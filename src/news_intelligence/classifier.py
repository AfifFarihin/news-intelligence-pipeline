"""Load and apply the operational topic classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from news_intelligence.contracts import (
    ClassifiedArticle,
    CollectedArticle,
    TextPrediction,
)


class TopicClassifier:
    """Thin inference wrapper around a scikit-learn text pipeline."""

    def __init__(
        self,
        pipeline: Any,
        model_version: str,
        confidence_threshold: float = 0.60,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.pipeline = pipeline
        self.model_version = model_version
        self.confidence_threshold = confidence_threshold

    @classmethod
    def load(
        cls,
        model_path: Path,
        metadata_path: Path | None = None,
        confidence_threshold: float = 0.60,
    ) -> "TopicClassifier":
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run the training command first."
            )
        metadata_file = metadata_path or model_path.with_suffix(".metadata.json")
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        return cls(
            pipeline=joblib.load(model_path),
            model_version=str(metadata["model_version"]),
            confidence_threshold=confidence_threshold,
        )

    def predict_text(self, title: str, summary: str = "") -> TextPrediction:
        text = f"{title} {summary}".strip()
        if not text:
            raise ValueError("Enter a headline or summary")
        probabilities = self.pipeline.predict_proba([text])[0]
        classes = [str(value) for value in self.pipeline.classes_]
        winner = int(np.argmax(probabilities))
        confidence = float(probabilities[winner])
        probability_map = {
            topic: float(probability)
            for topic, probability in zip(classes, probabilities)
        }
        return TextPrediction(
            topic=classes[winner],
            confidence=confidence,
            needs_review=confidence < self.confidence_threshold,
            probabilities=probability_map,
            model_version=self.model_version,
        )

    def classify(self, articles: list[CollectedArticle]) -> list[ClassifiedArticle]:
        if not articles:
            return []
        texts = [article.model_text for article in articles]
        labels = self.pipeline.predict(texts)
        probabilities = self.pipeline.predict_proba(texts)
        classified: list[ClassifiedArticle] = []
        for article, label, row in zip(articles, labels, probabilities):
            confidence = float(np.max(row))
            classified.append(
                ClassifiedArticle(
                    **article.model_dump(),
                    predicted_topic=label,
                    confidence=confidence,
                    needs_review=confidence < self.confidence_threshold,
                    model_version=self.model_version,
                )
            )
        return classified
