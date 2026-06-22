from pathlib import Path

from fastapi.testclient import TestClient

from news_intelligence.api import create_app


def test_health_explains_uninitialized_project(tmp_path: Path) -> None:
    response = TestClient(create_app(tmp_path)).get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "setup",
        "model_ready": False,
        "warehouse_ready": False,
    }


def test_classification_returns_service_unavailable_without_model(
    tmp_path: Path,
) -> None:
    response = TestClient(create_app(tmp_path)).post(
        "/classify",
        json={"title": "A valid synthetic headline", "summary": ""},
    )

    assert response.status_code == 503
    assert "Run the training command first" in response.json()["detail"]
