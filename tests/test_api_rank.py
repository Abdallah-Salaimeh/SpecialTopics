
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from specialtopics import api


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = PROJECT_ROOT / "tests" / "data" / "api_day_sample.csv"

API_COLUMNS = [
    "cve_id",
    "published_at",
    "cwe_ids",
    "description",
    "assigner",
    "assigner_group",
    "vendor",
    "product",
]


def read_api_sample():
    data = pd.read_csv(SAMPLE_PATH).fillna("")
    return data[API_COLUMNS].to_dict(orient="records")


def is_never_wait(record):
    cwe_values = {
        item.strip()
        for item in str(record.get("cwe_ids", "")).split(";")
        if item.strip()
    }
    return bool(cwe_values & api.NEVER_WAIT_CWES)


def make_loaded_client(monkeypatch):
    def fake_predict_probabilities(model, data, config):
        row_count = len(data)
        probabilities = []

        for index in range(row_count):
            critical = 0.40 + (index * 0.01)
            medium = 0.30 - (index * 0.01)
            probabilities.append(
                [0.10, medium, 0.20, critical]
            )

        return (
            np.asarray(probabilities),
            ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        )

    monkeypatch.setattr(
        api,
        "predict_probabilities",
        fake_predict_probabilities,
    )

    app = api.create_app(
        model_loader=lambda: (object(), "2")
    )

    return TestClient(app)


def test_rank_valid_day_returns_every_cve_once_and_never_wait_first(
    monkeypatch,
):
    cves = read_api_sample()
    client = make_loaded_client(monkeypatch)

    with client:
        response = client.post(
            "/rank",
            json={
                "day": "2025-12-04",
                "capacity": 5,
                "cves": cves,
            },
        )

    assert response.status_code == 200

    body = response.json()
    ranking = body["ranking"]
    ranked_ids = [item["cve_id"] for item in ranking]

    never_wait_ids = {
        item["cve_id"]
        for item in cves
        if is_never_wait(item)
    }

    assert body["fallback"] is False
    assert body["model_version"] == "2"
    assert len(ranking) == len(cves)
    assert len(ranked_ids) == len(set(ranked_ids))
    assert set(ranked_ids) == {item["cve_id"] for item in cves}

    assert set(ranked_ids[:len(never_wait_ids)]) == never_wait_ids

    assert [item["rank"] for item in ranking] == list(
        range(1, len(cves) + 1)
    )

    assert sum(item["within_capacity"] for item in ranking) == 5
    assert all(len(item["reasons"]) <= 3 for item in ranking)


def test_rank_keeps_invalid_cves_after_never_wait_group(monkeypatch):
    cves = read_api_sample()

    cves.extend([
        {
            "cve_id": "CVE-2099-000001",
            "published_at": "2026-01-01T00:00:00Z",
            "cwe_ids": "",
            "description": "",
            "assigner": "test",
            "assigner_group": "other",
            "vendor": "test",
            "product": "test",
        },
        {
            "cve_id": "CVE-XYZ",
            "published_at": "2026-01-02T00:00:00Z",
            "cwe_ids": "",
            "description": "A test vulnerability description.",
            "assigner": "test",
            "assigner_group": "other",
            "vendor": "test",
            "product": "test",
        },
    ])

    client = make_loaded_client(monkeypatch)

    with client:
        response = client.post(
            "/rank",
            json={
                "day": "2025-12-04",
                "capacity": 40,
                "cves": cves,
            },
        )

    assert response.status_code == 200

    ranking = response.json()["ranking"]
    never_wait_count = sum(is_never_wait(item) for item in cves)

    invalid_entries = ranking[
        never_wait_count:never_wait_count + 2
    ]

    assert [item["cve_id"] for item in invalid_entries] == [
        "CVE-2099-000001",
        "CVE-XYZ",
    ]

    assert all(item["score"] is None for item in invalid_entries)

    assert all(
        item["reasons"] == ["invalid record"]
        for item in invalid_entries
    )

    assert len(ranking) == len(cves)


def test_rank_missing_cve_id_returns_422(monkeypatch):
    client = make_loaded_client(monkeypatch)

    with client:
        response = client.post(
            "/rank",
            json={
                "day": "2025-12-04",
                "cves": [
                    {"description": "Missing the identifier."}
                ],
            },
        )

    assert response.status_code == 422


def test_rank_missing_day_returns_422(monkeypatch):
    client = make_loaded_client(monkeypatch)

    with client:
        response = client.post(
            "/rank",
            json={
                "capacity": 40,
                "cves": [],
            },
        )

    assert response.status_code == 422


def test_rank_model_unavailable_uses_v0_ordering():
    def fail_to_load_model():
        raise RuntimeError("MLflow model is unavailable.")

    client = TestClient(
        api.create_app(model_loader=fail_to_load_model)
    )

    cves = read_api_sample()

    with client:
        response = client.post(
            "/rank",
            json={
                "day": "2025-12-04",
                "capacity": 40,
                "cves": cves,
            },
        )

    assert response.status_code == 200

    body = response.json()
    ranking = body["ranking"]
    ranked_ids = [item["cve_id"] for item in ranking]

    never_wait_ids = {
        item["cve_id"]
        for item in cves
        if is_never_wait(item)
    }

    assert body["fallback"] is True
    assert body["model_version"] == "v0"

    assert set(ranked_ids[:len(never_wait_ids)]) == never_wait_ids

    ordinary_cves = [
        item for item in cves
        if not is_never_wait(item)
    ]

    expected_ordinary_ids = [
        item["cve_id"]
        for item in sorted(
            ordinary_cves,
            key=lambda item: (
                pd.to_datetime(item["published_at"], utc=True),
                item["cve_id"],
            ),
        )
    ]

    assert ranked_ids[len(never_wait_ids):] == expected_ordinary_ids
    assert all(item["score"] is None for item in ranking)
