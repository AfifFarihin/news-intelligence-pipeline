import zipfile
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from news_intelligence.training import CLASS_NAMES, train_and_evaluate


def write_ag_news_fixture(path: Path) -> None:
    topic_tokens = {
        "World": "government diplomacy country election",
        "Sports": "team match league championship",
        "Business": "market stocks company bank",
        "Sci/Tech": "software computer chip technology",
    }
    train_rows = []
    test_rows = []
    for label, topic in enumerate(CLASS_NAMES, start=1):
        for index in range(20):
            train_rows.append(
                [label, f"{topic} headline {index}", topic_tokens[topic]]
            )
        for index in range(4):
            test_rows.append(
                [label, f"{topic} test {index}", topic_tokens[topic]]
            )

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("classes.txt", "\n".join(CLASS_NAMES) + "\n")
        archive.writestr("readme.txt", "Synthetic AG News-compatible fixture")
        for filename, rows in (("train.csv", train_rows), ("test.csv", test_rows)):
            buffer = []
            for row in rows:
                buffer.append(",".join(f'"{value}"' for value in row))
            archive.writestr(filename, "\n".join(buffer) + "\n")


def test_training_writes_only_selected_model_test_evidence(tmp_path: Path) -> None:
    dataset = tmp_path / "ag_news.zip"
    write_ag_news_fixture(dataset)
    candidate = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("model", ComplementNB()),
        ]
    )

    summary = train_and_evaluate(
        dataset_zip=dataset,
        model_path=tmp_path / "models/topic_classifier.joblib",
        metrics_dir=tmp_path / "metrics",
        figures_dir=tmp_path / "figures",
        candidates={"complement_naive_bayes": candidate},
    )

    assert summary["selected_model"] == "complement_naive_bayes"
    assert summary["test_metrics"]["macro_f1"] == 1.0
    assert (tmp_path / "models/topic_classifier.joblib").exists()
    assert (tmp_path / "models/topic_classifier.metadata.json").exists()
    assert (tmp_path / "metrics/model_comparison.csv").exists()
    assert (tmp_path / "figures/confusion_matrix.png").exists()
