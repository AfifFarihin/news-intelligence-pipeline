"""Command-line interface for training and operating the pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from news_intelligence.classifier import TopicClassifier
from news_intelligence.config import (
    PROJECT_ROOT,
    PipelinePaths,
    confidence_threshold,
    load_feed_sources,
)
from news_intelligence.pipeline import execute_pipeline
from news_intelligence.training import train_and_evaluate
from news_intelligence.warehouse import NewsWarehouse

app = typer.Typer(
    help="Automated news collection, classification, and analytics.",
    no_args_is_help=True,
)


@app.command()
def train(
    dataset_zip: Path = typer.Option(
        PROJECT_ROOT / "data/raw/ag_news.zip",
        exists=True,
        dir_okay=False,
        help="Path to the original AG News ZIP archive.",
    ),
) -> None:
    """Train, select, and evaluate the operational topic classifier."""

    paths = PipelinePaths.from_environment(PROJECT_ROOT)
    summary = train_and_evaluate(
        dataset_zip=dataset_zip,
        model_path=paths.model,
        metrics_dir=PROJECT_ROOT / "outputs/metrics",
        figures_dir=PROJECT_ROOT / "outputs/figures",
    )
    typer.echo(json.dumps(summary, indent=2))


@app.command()
def run() -> None:
    """Collect live feeds and refresh the local warehouse."""

    paths = PipelinePaths.from_environment(PROJECT_ROOT)
    classifier = TopicClassifier.load(
        paths.model,
        paths.model_metadata,
        confidence_threshold=confidence_threshold(),
    )
    warehouse = NewsWarehouse(paths.warehouse, paths.sql_dir)
    result = execute_pipeline(
        load_feed_sources(paths.feed_config),
        classifier,
        warehouse,
    )
    typer.echo(result.model_dump_json(indent=2))


@app.command()
def orchestrate() -> None:
    """Run the same pipeline with Prefect observability."""

    from news_intelligence.flow import news_intelligence_flow

    news_intelligence_flow()


@app.command()
def status() -> None:
    """Show the most recent recorded pipeline run."""

    paths = PipelinePaths.from_environment(PROJECT_ROOT)
    if not paths.warehouse.exists():
        raise typer.BadParameter("Warehouse has not been built")
    warehouse = NewsWarehouse(paths.warehouse, paths.sql_dir)
    typer.echo(warehouse.latest_run().to_string(index=False))
