import os

import psycopg


def _connection_settings():
    """Return PostgreSQL connection settings from the environment."""
    return {
        "host": os.environ.get("PGHOST", "127.0.0.1"),
        "port": int(os.environ.get("PGPORT", "5432")),
        "dbname": os.environ.get("PGDATABASE", "cve_triage"),
        "user": os.environ.get("PGUSER", "triage_app"),
        "password": os.environ.get("PGPASSWORD", ""),
    }


def ensure_schema():
    """Create the ranking table if it does not already exist."""
    with psycopg.connect(**_connection_settings()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS ranked_cves (
                    id BIGSERIAL PRIMARY KEY,
                    day TEXT NOT NULL,
                    cve_id TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    score DOUBLE PRECISION,
                    model_version TEXT NOT NULL,
                    fallback BOOLEAN NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS
                    ranked_cves_day_created_at_idx
                ON ranked_cves (day, created_at DESC)
                """
            )


def save_ranked_cves(response_payload):
    """Persist every CVE in a successful /rank response."""
    day = str(response_payload["day"])
    fallback = bool(response_payload["fallback"])
    response_model_version = str(response_payload["model_version"])

    rows = [
        (
            day,
            str(item["cve_id"]),
            int(item["rank"]),
            item.get("score"),
            str(item.get("model_version", response_model_version)),
            fallback,
        )
        for item in response_payload["ranking"]
    ]

    if not rows:
        return

    with psycopg.connect(**_connection_settings()) as connection:
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO ranked_cves (
                    day,
                    cve_id,
                    rank,
                    score,
                    model_version,
                    fallback
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                rows,
            )