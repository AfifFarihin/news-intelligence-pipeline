from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_container_context_excludes_local_data_and_models() -> None:
    rules = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "data/raw" in rules
    assert "data/warehouse" in rules
    assert "outputs/models" in rules
    assert ".env" in rules


def test_compose_exposes_api_dashboard_and_pipeline() -> None:
    compose = yaml.safe_load(
        (PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8")
    )

    assert set(compose["services"]) == {"api", "dashboard", "pipeline"}
    assert compose["services"]["api"]["healthcheck"]
    assert compose["services"]["api"]["ports"] == ["127.0.0.1:8000:8000"]
    assert compose["services"]["dashboard"]["ports"] == [
        "127.0.0.1:8501:8501"
    ]
    assert "pipeline" in compose["services"]["pipeline"]["profiles"]
    assert compose["services"]["pipeline"]["environment"] == {
        "PREFECT_SERVER_ANALYTICS_ENABLED": "false",
        "PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS": "120",
    }


def test_prefect_schedule_and_docker_install_order() -> None:
    deployment = yaml.safe_load(
        (PROJECT_ROOT / "prefect.yaml").read_text(encoding="utf-8")
    )["deployments"][0]
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert deployment["schedules"][0]["cron"] == "0 * * * *"
    assert "--no-install-project" in dockerfile
    assert dockerfile.index("COPY src ./src") < dockerfile.rindex("RUN uv sync")
    assert "COPY .streamlit ./.streamlit" in dockerfile
