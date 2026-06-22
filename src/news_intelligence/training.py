"""Leakage-aware training and publication-safe evaluation."""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

plt.switch_backend("Agg")

CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
SEED = 42
PUBLISHED_PARAMETER_KEYS = [
    "tfidf__max_features",
    "tfidf__min_df",
    "tfidf__ngram_range",
    "tfidf__strip_accents",
    "tfidf__sublinear_tf",
    "model__loss",
    "model__alpha",
    "model__average",
    "model__max_iter",
    "model__tol",
    "model__random_state",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_ag_news(dataset_zip: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the official train and test splits from the supplied archive."""

    with zipfile.ZipFile(dataset_zip) as archive:
        names = set(archive.namelist())
        required = {"train.csv", "test.csv", "classes.txt", "readme.txt"}
        missing = required - names
        if missing:
            raise ValueError(f"AG News archive is missing: {sorted(missing)}")
        classes = archive.read("classes.txt").decode("utf-8").strip().splitlines()
        if classes != CLASS_NAMES:
            raise ValueError(f"Unexpected AG News classes: {classes}")
        with archive.open("train.csv") as handle:
            train = pd.read_csv(
                handle,
                header=None,
                names=["label", "title", "description"],
            )
        with archive.open("test.csv") as handle:
            test = pd.read_csv(
                handle,
                header=None,
                names=["label", "title", "description"],
            )

    for frame in (train, test):
        frame["topic"] = frame["label"].map(
            {index + 1: name for index, name in enumerate(CLASS_NAMES)}
        )
        if frame["topic"].isna().any():
            raise ValueError("AG News contains an unknown label")
        frame["text"] = (
            frame["title"].fillna("").astype(str)
            + " "
            + frame["description"].fillna("").astype(str)
        ).str.replace(r"\s+", " ", regex=True).str.strip()
    return train, test


def default_candidates(max_features: int = 80_000) -> dict[str, Pipeline]:
    """Return lightweight candidate models suitable for automated deployment."""

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=2,
        max_features=max_features,
        sublinear_tf=True,
    )
    return {
        "sgd_log_loss": Pipeline(
            [
                ("tfidf", clone(vectorizer)),
                (
                    "model",
                    SGDClassifier(
                        loss="log_loss",
                        alpha=1e-5,
                        max_iter=30,
                        tol=1e-3,
                        average=True,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "complement_naive_bayes": Pipeline(
            [
                ("tfidf", clone(vectorizer)),
                ("model", ComplementNB(alpha=0.2)),
            ]
        ),
    }


def _published_parameters(model: Any) -> dict[str, Any]:
    parameters = model.get_params(deep=True)
    published: dict[str, Any] = {}
    for key in PUBLISHED_PARAMETER_KEYS:
        if key not in parameters:
            continue
        value = parameters[key]
        published[key] = list(value) if isinstance(value, tuple) else value
    return published


def train_and_evaluate(
    dataset_zip: Path,
    model_path: Path,
    metrics_dir: Path,
    figures_dir: Path,
    candidates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Select on validation data and evaluate the winner once on the test split."""

    train_frame, test_frame = load_ag_news(dataset_zip)
    development, validation = train_test_split(
        train_frame,
        test_size=0.10,
        random_state=SEED,
        stratify=train_frame["topic"],
    )
    active_candidates = dict(candidates or default_candidates())
    comparison_rows: list[dict[str, Any]] = []

    for name, candidate in active_candidates.items():
        fit_started = time.perf_counter()
        fitted = clone(candidate).fit(development["text"], development["topic"])
        fit_seconds = time.perf_counter() - fit_started
        predictions = fitted.predict(validation["text"])
        comparison_rows.append(
            {
                "model": name,
                "validation_accuracy": accuracy_score(validation["topic"], predictions),
                "validation_macro_f1": f1_score(
                    validation["topic"],
                    predictions,
                    average="macro",
                ),
                "validation_fit_seconds": fit_seconds,
            }
        )

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["validation_macro_f1", "validation_accuracy", "model"],
        ascending=[False, False, True],
    )
    selected_name = str(comparison.iloc[0]["model"])
    final_fit_started = time.perf_counter()
    selected = clone(active_candidates[selected_name]).fit(
        train_frame["text"],
        train_frame["topic"],
    )
    final_fit_seconds = time.perf_counter() - final_fit_started
    prediction_started = time.perf_counter()
    test_predictions = selected.predict(test_frame["text"])
    test_prediction_seconds = time.perf_counter() - prediction_started
    test_accuracy = accuracy_score(test_frame["topic"], test_predictions)
    test_macro_f1 = f1_score(test_frame["topic"], test_predictions, average="macro")
    report = pd.DataFrame(
        classification_report(
            test_frame["topic"],
            test_predictions,
            labels=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )
    ).transpose()

    dataset_hash = _sha256(dataset_zip)
    selected_parameters = _published_parameters(selected)
    parameter_hash = hashlib.sha256(
        json.dumps(selected_parameters, sort_keys=True).encode("utf-8")
    ).hexdigest()
    model_version = f"{selected_name}-{dataset_hash[:8]}-{parameter_hash[:8]}"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected, model_path, compress=3)
    metadata = {
        "model_version": model_version,
        "selected_model": selected_name,
        "classes": CLASS_NAMES,
        "dataset_sha256": dataset_hash,
        "confidence_note": "Raw predict_proba output is used for review routing; it is not calibrated certainty.",
    }
    model_path.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    comparison.to_csv(metrics_dir / "model_comparison.csv", index=False)
    report.to_csv(metrics_dir / "class_report.csv")
    artifact_size_bytes = model_path.stat().st_size

    ConfusionMatrixDisplay.from_predictions(
        test_frame["topic"],
        test_predictions,
        labels=CLASS_NAMES,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
    )
    plt.title("Operational classifier: normalized test confusion matrix")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    summary = {
        "selection_rule": (
            "Highest validation macro F1; accuracy and model name break exact ties. "
            "Only the selected winner is evaluated on the official test split."
        ),
        "selected_model": selected_name,
        "selected_parameters": selected_parameters,
        "model_version": model_version,
        "dataset_sha256": dataset_hash,
        "rows": {
            "development": len(development),
            "validation": len(validation),
            "official_test": len(test_frame),
        },
        "test_metrics": {
            "accuracy": test_accuracy,
            "macro_f1": test_macro_f1,
        },
        "operational_profile": {
            "final_fit_seconds": final_fit_seconds,
            "test_prediction_seconds": test_prediction_seconds,
            "test_articles_per_second": (
                len(test_frame) / test_prediction_seconds
                if test_prediction_seconds
                else None
            ),
            "artifact_size_bytes": artifact_size_bytes,
        },
        "coursework_reference": {
            "selected_model": "Scheduled Multi-Kernel Text CNN",
            "test_macro_f1": 0.917092,
            "purpose": "Historical deep-learning benchmark; not the deployed artifact.",
        },
        "data_terms": (
            "The supplied AG News documentation limits use to research and other "
            "non-commercial activity. Raw data and trained weights are not published."
        ),
    }
    (metrics_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
