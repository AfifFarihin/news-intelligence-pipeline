"""Prefect orchestration entrypoint."""

from __future__ import annotations

from pathlib import Path

from prefect import flow, task

from news_intelligence.classifier import TopicClassifier
from news_intelligence.config import (
    PROJECT_ROOT,
    PipelinePaths,
    confidence_threshold,
    load_feed_sources,
)
from news_intelligence.contracts import PipelineResult
from news_intelligence.pipeline import execute_pipeline
from news_intelligence.warehouse import NewsWarehouse


@task(name="validate-pipeline-configuration")
def validate_configuration(
    config_path: str,
    model_path: str,
) -> dict[str, int | str]:
    sources = load_feed_sources(Path(config_path))
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train the operational classifier first."
        )
    return {"feed_count": len(sources), "model_path": model_path}


@task(name="collect-classify-persist", retries=1, retry_delay_seconds=10)
def execute_pipeline_task(
    config_path: str,
    model_path: str,
    metadata_path: str,
    warehouse_path: str,
    sql_dir: str,
    threshold: float,
) -> PipelineResult:
    sources = load_feed_sources(Path(config_path))
    classifier = TopicClassifier.load(
        Path(model_path),
        Path(metadata_path),
        confidence_threshold=threshold,
    )
    warehouse = NewsWarehouse(Path(warehouse_path), Path(sql_dir))
    return execute_pipeline(sources, classifier, warehouse)


@flow(name="news-intelligence-pipeline", log_prints=True)
def news_intelligence_flow(
    project_root: str = str(PROJECT_ROOT),
) -> PipelineResult:
    """Run the scheduled collection and analytics workflow."""

    paths = PipelinePaths.from_environment(Path(project_root))
    threshold = confidence_threshold()
    validate_configuration(str(paths.feed_config), str(paths.model))
    result = execute_pipeline_task(
        config_path=str(paths.feed_config),
        model_path=str(paths.model),
        metadata_path=str(paths.model_metadata),
        warehouse_path=str(paths.warehouse),
        sql_dir=str(paths.sql_dir),
        threshold=threshold,
    )
    print(result.model_dump_json(indent=2))
    return result


if __name__ == "__main__":
    news_intelligence_flow()
