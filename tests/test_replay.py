import pandas as pd

from specialtopics.data import load_config
from specialtopics.replay import (
    PROJECT_ROOT,
    build_api_records,
)


def test_replay_api_records_exclude_labels_and_non_features():
    feature_config = load_config(PROJECT_ROOT / "features.yaml")

    frame = pd.DataFrame([
        {
            "cve_id": "CVE-2025-12345",
            "published_at": "2025-01-01T00:00:00Z",
            "cwe_ids": "CWE-78",
            "description": "A test vulnerability.",
            "assigner": "test",
            "assigner_group": "test",
            "vendor": "vendor",
            "product": "product",
            "severity": "CRITICAL",
            "cvss_score": 9.8,
        }
    ])

    records = build_api_records(frame, feature_config)

    assert len(records) == 1
    assert records[0]["cve_id"] == "CVE-2025-12345"
    assert records[0]["cwe_ids"] == "CWE-78"
    assert records[0]["description"] == "A test vulnerability."
    assert "severity" not in records[0]
    assert "cvss_score" not in records[0]
