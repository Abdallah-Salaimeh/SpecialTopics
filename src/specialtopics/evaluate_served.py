from datetime import datetime, timezone
from pathlib import Path
import os

import pandas as pd
import psycopg
from psycopg.rows import dict_row

from .data import load_config
from .features import get_feature_columns
from .ranking import has_never_wait_cwe
from .replay import read_replay_batches


PROJECT_ROOT = Path.cwd()
FEATURES_PATH = PROJECT_ROOT / "features.yaml"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
REPORTS_PATH = PROJECT_ROOT / "reports"
REPORT_PATH = REPORTS_PATH / "served_report.md"
DOCS_PATH = PROJECT_ROOT / "docs"
DOC_REPORT_PATH = DOCS_PATH / "report.md"
MODEL_CARD_PATH = DOCS_PATH / "model_card.md"

MODEL_CARD_MARKER = "## Phase 2 served evaluation"


def _connection_settings():
    """Read PostgreSQL connection settings from the environment."""
    return {
        "host": os.environ.get("PGHOST", "127.0.0.1"),
        "port": int(os.environ.get("PGPORT", "5432")),
        "dbname": os.environ.get("PGDATABASE", "cve_triage"),
        "user": os.environ.get("PGUSER", "triage_app"),
        "password": os.environ.get("PGPASSWORD", ""),
    }


def load_latest_rankings():
    """Read the most recently inserted ranking batch for each day."""
    query = """
        WITH latest_batches AS (
            SELECT day, MAX(created_at) AS created_at
            FROM ranked_cves
            GROUP BY day
        )
        SELECT
            ranked_cves.day,
            ranked_cves.cve_id,
            ranked_cves.rank,
            ranked_cves.score,
            ranked_cves.model_version,
            ranked_cves.fallback,
            ranked_cves.created_at
        FROM ranked_cves
        JOIN latest_batches
          ON ranked_cves.day = latest_batches.day
         AND ranked_cves.created_at = latest_batches.created_at
        ORDER BY ranked_cves.day, ranked_cves.rank, ranked_cves.cve_id
    """

    with psycopg.connect(
        **_connection_settings(),
        row_factory=dict_row,
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()

    return pd.DataFrame(rows)


def _safe_rate(captured, total):
    if total == 0:
        return "N/A"
    return f"{captured / total:.3f} ({captured}/{total})"


def _v0_order(day_frame, feature_config):
    """Order the baseline by never-wait CWE, date, then CVE ID."""
    id_column = feature_config["id"]
    time_column = feature_config["time"]

    baseline = day_frame.copy()
    baseline["_never_wait"] = baseline["cwe_ids"].apply(
        has_never_wait_cwe
    )
    baseline["_published_at"] = pd.to_datetime(
        baseline[time_column],
        errors="coerce",
        utc=True,
    )

    return baseline.sort_values(
        ["_never_wait", "_published_at", id_column],
        ascending=[False, True, True],
        na_position="last",
    ).reset_index(drop=True)


def _labels_by_id(day_frame, feature_config):
    id_column = feature_config["id"]
    label_column = feature_config["label"]

    if day_frame[id_column].duplicated().any():
        raise ValueError(
            f"Duplicate CVE IDs found for replay day "
            f"{day_frame.iloc[0]['_report_day']}."
        )

    labelled = day_frame.dropna(subset=[label_column]).copy()
    return {
        str(row[id_column]): str(row[label_column])
        for _, row in labelled.iterrows()
    }


def calculate_metrics(
    replay_days,
    stored_rankings,
    feature_config,
    capacity,
):
    """Calculate daily and overall capture@K for model and v0."""
    if stored_rankings.empty:
        raise ValueError(
            "ranked_cves has no saved rankings. Run replay first."
        )

    stored_rankings = stored_rankings.copy()
    stored_rankings["day"] = stored_rankings["day"].astype(str)
    ranking_days = set(stored_rankings["day"])

    replay_day_names = {day for day, _ in replay_days}
    missing_days = sorted(replay_day_names - ranking_days)

    if missing_days:
        raise ValueError(
            "No saved API ranking was found for these replay days: "
            + ", ".join(missing_days[:20])
        )

    label_column = feature_config["label"]
    id_column = feature_config["id"]
    daily_rows = []

    total_critical = 0
    total_hc = 0
    model_critical = 0
    model_hc = 0
    v0_critical = 0
    v0_hc = 0
    fallback_days = []

    for day, original_frame in replay_days:
        day_frame = original_frame.copy()
        day_frame["_report_day"] = day

        if label_column not in day_frame.columns:
            raise ValueError(
                f"Replay data for {day} is missing label column "
                f"{label_column!r}."
            )

        if id_column not in day_frame.columns:
            raise ValueError(
                f"Replay data for {day} is missing ID column "
                f"{id_column!r}."
            )

        if "cwe_ids" not in day_frame.columns:
            day_frame["cwe_ids"] = ""

        labels = _labels_by_id(day_frame, feature_config)
        labelled_frame = day_frame[
            day_frame[label_column].notna()
        ].copy()

        day_rankings = stored_rankings[
            stored_rankings["day"] == day
        ].copy()

        if day_rankings["cve_id"].astype(str).duplicated().any():
            raise ValueError(
                f"The latest saved ranking for {day} contains "
                "duplicate CVE IDs."
            )

        missing_ids = set(labels) - set(
            day_rankings["cve_id"].astype(str)
        )

        if missing_ids:
            raise ValueError(
                f"The latest saved ranking for {day} is missing "
                f"{len(missing_ids)} labelled CVEs."
            )

        day_rankings["cve_id"] = day_rankings["cve_id"].astype(str)
        day_rankings = day_rankings.sort_values(
            ["rank", "cve_id"],
            ascending=[True, True],
        )

        model_top_ids = (
            day_rankings.head(capacity)["cve_id"].astype(str).tolist()
        )

        v0_top_ids = (
            _v0_order(day_frame, feature_config)
            .head(capacity)[id_column]
            .astype(str)
            .tolist()
        )

        critical_total_day = int(
            labelled_frame[label_column].eq("CRITICAL").sum()
        )
        hc_total_day = int(
            labelled_frame[label_column].isin(
                ["HIGH", "CRITICAL"]
            ).sum()
        )

        model_critical_day = sum(
            labels.get(cve_id) == "CRITICAL"
            for cve_id in model_top_ids
        )
        model_hc_day = sum(
            labels.get(cve_id) in ["HIGH", "CRITICAL"]
            for cve_id in model_top_ids
        )
        v0_critical_day = sum(
            labels.get(cve_id) == "CRITICAL"
            for cve_id in v0_top_ids
        )
        v0_hc_day = sum(
            labels.get(cve_id) in ["HIGH", "CRITICAL"]
            for cve_id in v0_top_ids
        )

        fallback = bool(day_rankings["fallback"].iloc[0])
        model_versions = sorted(
            day_rankings["model_version"].astype(str).unique().tolist()
        )

        if fallback:
            fallback_days.append(day)

        total_critical += critical_total_day
        total_hc += hc_total_day
        model_critical += model_critical_day
        model_hc += model_hc_day
        v0_critical += v0_critical_day
        v0_hc += v0_hc_day

        daily_rows.append({
            "day": day,
            "cve_count": len(day_frame),
            "fallback": fallback,
            "model_version": ", ".join(model_versions),
            "critical_total": critical_total_day,
            "model_critical": model_critical_day,
            "v0_critical": v0_critical_day,
            "hc_total": hc_total_day,
            "model_hc": model_hc_day,
            "v0_hc": v0_hc_day,
        })

    overall = {
        "critical_total": total_critical,
        "model_critical": model_critical,
        "v0_critical": v0_critical,
        "hc_total": total_hc,
        "model_hc": model_hc,
        "v0_hc": v0_hc,
    }

    return daily_rows, overall, fallback_days


def _markdown_report(
    daily_rows,
    overall,
    fallback_days,
    capacity,
):
    generated = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC"
    )

    lines = [
        "# Served Model Replay Evaluation",
        "",
        f"Generated: {generated}",
        "",
        f"Daily review capacity: K = {capacity}.",
        "",
        "The model results come from the latest saved API ranking "
        "for each replay day. The v0 baseline orders never-wait CWE "
        "records first, then publication time and CVE ID. Capture@K "
        "is the fraction of labelled Critical or High/Critical CVEs "
        "included in the first K records.",
        "",
        "## Overall results",
        "",
        "| Measure | Served model | V0 baseline | Labelled total |",
        "|---|---:|---:|---:|",
        (
            "| Critical capture@K | "
            f"{_safe_rate(overall['model_critical'], overall['critical_total'])} | "
            f"{_safe_rate(overall['v0_critical'], overall['critical_total'])} | "
            f"{overall['critical_total']} |"
        ),
        (
            "| High/Critical capture@K | "
            f"{_safe_rate(overall['model_hc'], overall['hc_total'])} | "
            f"{_safe_rate(overall['v0_hc'], overall['hc_total'])} | "
            f"{overall['hc_total']} |"
        ),
        "",
        "## Per-day results",
        "",
        "| Day | CVEs | Version | Fallback | Critical model | Critical v0 | HC model | HC v0 |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ]

    for row in daily_rows:
        lines.append(
            f"| {row['day']} | {row['cve_count']} | "
            f"{row['model_version']} | {row['fallback']} | "
            f"{_safe_rate(row['model_critical'], row['critical_total'])} | "
            f"{_safe_rate(row['v0_critical'], row['critical_total'])} | "
            f"{_safe_rate(row['model_hc'], row['hc_total'])} | "
            f"{_safe_rate(row['v0_hc'], row['hc_total'])} |"
        )

    lines.extend([
        "",
        "## Fallback days",
        "",
    ])

    if fallback_days:
        lines.append(", ".join(fallback_days))
    else:
        lines.append("None.")

    lines.extend([
        "",
        "## Limitations",
        "",
        "This is a retrospective replay over the supplied labelled "
        "history. Capture@K is a triage measure, not a CVSS score or "
        "a substitute for analyst review. Results depend on the replay "
        "period, labels, capacity, and the model version served at "
        "replay time.",
        "",
    ])

    return "\n".join(lines)


def _update_model_card(report_text, overall, fallback_days):
    if not MODEL_CARD_PATH.exists():
        raise FileNotFoundError(
            f"Model card not found: {MODEL_CARD_PATH}"
        )

    current = MODEL_CARD_PATH.read_text(encoding="utf-8")
    if MODEL_CARD_MARKER in current:
        current = current.split(MODEL_CARD_MARKER, 1)[0].rstrip()

    summary = [
        MODEL_CARD_MARKER,
        "",
        "The served model was evaluated by replaying the supplied "
        "days through the API and comparing the latest PostgreSQL "
        "rankings with the v0 baseline.",
        "",
        "| Measure | Served model | V0 baseline | Labelled total |",
        "|---|---:|---:|---:|",
        (
            "| Critical capture@K | "
            f"{_safe_rate(overall['model_critical'], overall['critical_total'])} | "
            f"{_safe_rate(overall['v0_critical'], overall['critical_total'])} | "
            f"{overall['critical_total']} |"
        ),
        (
            "| High/Critical capture@K | "
            f"{_safe_rate(overall['model_hc'], overall['hc_total'])} | "
            f"{_safe_rate(overall['v0_hc'], overall['hc_total'])} | "
            f"{overall['hc_total']} |"
        ),
        "",
        "Fallback days: "
        + (", ".join(fallback_days) if fallback_days else "None."),
        "",
        "Full per-day results: [served report](../reports/served_report.md).",
        "",
    ]

    MODEL_CARD_PATH.write_text(
        current + "\n\n" + "\n".join(summary),
        encoding="utf-8",
    )


def main():
    feature_config = load_config(FEATURES_PATH)
    pipeline_config = load_config(CONFIG_PATH)
    capacity = int(pipeline_config["capacity"]["k_per_day"])

    replay_days = read_replay_batches(
        feature_config=feature_config
    )
    stored_rankings = load_latest_rankings()

    daily_rows, overall, fallback_days = calculate_metrics(
        replay_days,
        stored_rankings,
        feature_config,
        capacity,
    )

    report_text = _markdown_report(
        daily_rows,
        overall,
        fallback_days,
        capacity,
    )

    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    DOCS_PATH.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(report_text, encoding="utf-8")
    DOC_REPORT_PATH.write_text(report_text, encoding="utf-8")
    _update_model_card(report_text, overall, fallback_days)

    print(f"Saved: {REPORT_PATH}")
    print(f"Saved: {DOC_REPORT_PATH}")
    print(f"Updated: {MODEL_CARD_PATH}")
    print(
        "Overall critical capture@K: "
        f"{_safe_rate(overall['model_critical'], overall['critical_total'])}"
    )
    print(
        "Overall HC capture@K: "
        f"{_safe_rate(overall['model_hc'], overall['hc_total'])}"
    )
    print(
        "Fallback days: "
        + (", ".join(fallback_days) if fallback_days else "none")
    )


if __name__ == "__main__":
    main()
