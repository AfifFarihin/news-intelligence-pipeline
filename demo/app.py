"""Streamlit operations dashboard and topic prediction demo."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from news_intelligence.classifier import TopicClassifier
from news_intelligence.config import (
    PROJECT_ROOT,
    PipelinePaths,
    confidence_threshold,
)
from news_intelligence.warehouse import NewsWarehouse

st.set_page_config(
    page_title="News Intelligence Pipeline",
    page_icon=None,
    layout="wide",
)
st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #dde4ee;
        border-radius: 12px;
        padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

paths = PipelinePaths.from_environment(PROJECT_ROOT)
warehouse = NewsWarehouse(paths.warehouse, paths.sql_dir, read_only=True)


@st.cache_resource
def load_model(model_path: Path, metadata_path: Path) -> TopicClassifier:
    return TopicClassifier.load(
        model_path,
        metadata_path,
        confidence_threshold=confidence_threshold(),
    )


st.title("Automated News Intelligence Pipeline")
st.caption(
    "Live RSS metadata collection, topic routing, DuckDB analytics, and "
    "confidence-based review."
)

if not paths.warehouse.exists():
    st.warning("The local warehouse has not been built yet.")
    st.code(
        "uv run news-intelligence train --dataset-zip data/raw/ag_news.zip\n"
        "uv run news-intelligence run"
    )
else:
    latest = warehouse.latest_run()
    sources = warehouse.source_quality()
    articles = warehouse.recent_articles(limit=100)
    left, middle, right, final = st.columns(4)
    left.metric("Stored articles", f"{int(sources['article_count'].sum()):,}")
    middle.metric("Sources", f"{len(sources):,}")
    right.metric(
        "Average confidence",
        f"{sources['average_confidence'].mean():.1%}",
    )
    final.metric(
        "Review rate",
        f"{(sources['review_rate'] * sources['article_count']).sum() / sources['article_count'].sum():.1%}",
    )

    st.subheader("Topic mix")
    topic_counts = (
        articles["predicted_topic"]
        .value_counts()
        .rename_axis("topic")
        .reset_index(name="articles")
    )
    st.bar_chart(
        topic_counts,
        x="topic",
        y="articles",
        horizontal=True,
        sort=False,
        color="#2563eb",
        height=260,
    )

    st.subheader("Source monitoring")
    monitored_sources = sources.dropna(subset=["expected_topic_match_rate"])
    if not monitored_sources.empty:
        weakest_source = monitored_sources.loc[
            monitored_sources["expected_topic_match_rate"].idxmin()
        ]
        st.info(
            f"Monitoring signal: {weakest_source['source_name']} has "
            f"{weakest_source['expected_topic_match_rate']:.1%} agreement with "
            "its configured feed section. Review low-confidence or mixed-topic "
            "articles before using this source for automated routing."
        )
    st.dataframe(
        sources,
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("Recent routed articles")
    st.dataframe(
        articles,
        use_container_width=True,
        hide_index=True,
        column_config={"url": st.column_config.LinkColumn("Article")},
    )
    if not latest.empty:
        st.caption(
            f"Latest pipeline run: {latest.iloc[0]['status']} at "
            f"{latest.iloc[0]['completed_at']}"
        )

st.divider()
st.subheader("Try topic routing")
title = st.text_input(
    "Headline",
    value="Chip maker announces new processor for artificial intelligence systems",
)
summary = st.text_area(
    "Short summary",
    value="The company said the technology will be available to customers next year.",
)

if not paths.model.exists():
    st.info("Train the local operational model to enable predictions.")
else:
    prediction = load_model(paths.model, paths.model_metadata).predict_text(
        title,
        summary,
    )
    label, confidence, review = st.columns(3)
    label.metric("Predicted topic", prediction.topic)
    confidence.metric("Confidence", f"{prediction.confidence:.1%}")
    review.metric("Human review", "Required" if prediction.needs_review else "Not flagged")
    for topic, probability in prediction.probabilities.items():
        st.write(f"{topic}: {probability:.1%}")
        st.progress(probability)

st.caption(
    "Portfolio demonstration only. Predictions are broad routing signals, "
    "not assessments of truthfulness, safety, importance, or political bias."
)
