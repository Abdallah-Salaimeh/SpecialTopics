from fastapi.testclient import TestClient

from specialtopics import api
from specialtopics import persistence


def test_successful_rank_response_is_persisted(monkeypatch):
    saved_payloads = []

    monkeypatch.setattr(
        persistence.storage,
        "save_ranked_cves",
        saved_payloads.append,
    )

    app = api.create_app(
        model_loader=lambda: (_ for _ in ()).throw(
            RuntimeError("Test fallback mode.")
        )
    )
    app.add_middleware(persistence.RankingPersistenceMiddleware)

    cves = [
        {
            "cve_id": "CVE-2025-12345",
            "published_at": "2025-01-01T00:00:00Z",
            "cwe_ids": "",
            "description": "A test vulnerability description.",
            "assigner": "test",
            "assigner_group": "test",
            "vendor": "test",
            "product": "test",
        }
    ]

    with TestClient(app) as client:
        response = client.post(
            "/rank",
            json={
                "day": "2025-01-02",
                "capacity": 1,
                "cves": cves,
            },
        )

    assert response.status_code == 200
    assert len(saved_payloads) == 1
    assert saved_payloads[0]["day"] == "2025-01-02"
    assert saved_payloads[0]["fallback"] is True
    assert saved_payloads[0]["model_version"] == "v0"
    assert saved_payloads[0]["ranking"][0]["cve_id"] == "CVE-2025-12345"


def test_invalid_rank_request_is_not_persisted(monkeypatch):
    saved_payloads = []

    monkeypatch.setattr(
        persistence.storage,
        "save_ranked_cves",
        saved_payloads.append,
    )

    app = api.create_app(
        model_loader=lambda: (_ for _ in ()).throw(
            RuntimeError("Test fallback mode.")
        )
    )
    app.add_middleware(persistence.RankingPersistenceMiddleware)

    with TestClient(app) as client:
        response = client.post(
            "/rank",
            json={
                "cves": [],
            },
        )

    assert response.status_code == 422
    assert saved_payloads == []