from fastapi.testclient import TestClient

from specialtopics.api import create_app


def test_health_reports_loaded_model_version():
    app = create_app(
        model_loader=lambda: (object(), "2")
    )

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "2",
    }


def test_health_reports_fallback_when_model_is_unavailable():
    def fail_to_load_model():
        raise RuntimeError("MLflow model is unavailable.")

    app = create_app(model_loader=fail_to_load_model)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "fallback",
        "model_version": "v0",
    }