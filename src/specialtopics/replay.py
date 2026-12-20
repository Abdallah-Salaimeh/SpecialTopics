import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .data import load_config
from .features import get_feature_columns


PROJECT_ROOT = Path.cwd()
FEATURES_PATH = PROJECT_ROOT / "features.yaml"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
REPLAY_DAYS_PATH = Path(
    os.environ.get(
        "REPLAY_DAYS_DIR",
        str(PROJECT_ROOT / "replay_days"),
    )
)
DATE_IN_NAME = re.compile(r"\d{4}-\d{2}-\d{2}")


def _json_value(value):
    """Convert a pandas or NumPy scalar into JSON-safe data."""
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, np.generic):
        return value.item()

    return value


def allowed_api_columns(feature_config):
    """Return model inputs plus ID, time, and CWE ranking-rule fields."""
    text_columns, categorical_columns, numeric_columns = get_feature_columns(
        feature_config
    )

    columns = [
        feature_config["id"],
        feature_config["time"],
        "cwe_ids",
        *text_columns,
        *categorical_columns,
        *numeric_columns,
    ]

    return list(dict.fromkeys(columns))


def build_api_records(frame, feature_config):
    """Keep API-allowed columns and exclude labels and other fields."""
    columns = allowed_api_columns(feature_config)
    api_frame = frame.reindex(columns=columns)

    records = []

    for record in api_frame.to_dict(orient="records"):
        records.append(
            {
                name: _json_value(value)
                for name, value in record.items()
            }
        )

    return records


def _day_values(frame, csv_path, time_column):
    """Find a replay day from published_day, published_at, or filename."""
    values = pd.Series(
        pd.NaT,
        index=frame.index,
        dtype="datetime64[ns, UTC]",
    )

    if "published_day" in frame.columns:
        values = pd.to_datetime(
            frame["published_day"],
            errors="coerce",
            utc=True,
        )

    if time_column in frame.columns:
        published = pd.to_datetime(
            frame[time_column],
            errors="coerce",
            utc=True,
        )
        values = values.fillna(published)

    filename_match = DATE_IN_NAME.search(csv_path.stem)

    if filename_match:
        filename_day = pd.to_datetime(
            filename_match.group(0),
            errors="coerce",
            utc=True,
        )
        values = values.fillna(filename_day)

    if values.isna().any():
        bad_rows = values[values.isna()].index.tolist()[:5]
        raise ValueError(
            f"Could not determine a replay day for rows {bad_rows} "
            f"in {csv_path}. Include published_day, valid published_at, "
            "or a YYYY-MM-DD date in the filename."
        )

    return values.dt.strftime("%Y-%m-%d")


def read_replay_batches(directory=REPLAY_DAYS_PATH, feature_config=None):
    """Read CSV files and combine their rows into date-sorted batches."""
    if feature_config is None:
        feature_config = load_config(FEATURES_PATH)

    directory = Path(directory)
    files = sorted(directory.rglob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No replay CSV files were found in {directory}."
        )

    time_column = feature_config["time"]
    batches = {}

    for csv_path in files:
        frame = pd.read_csv(csv_path)

        if frame.empty:
            continue

        frame = frame.copy()
        frame["_replay_day"] = _day_values(
            frame,
            csv_path,
            time_column,
        )

        for day, day_frame in frame.groupby("_replay_day", sort=True):
            day_frame = day_frame.drop(columns=["_replay_day"])
            batches.setdefault(str(day), []).append(day_frame)

    return [
        (
            day,
            pd.concat(day_frames, ignore_index=True),
        )
        for day, day_frames in sorted(batches.items())
    ]


def replay_batches(
    api_url=None,
    directory=REPLAY_DAYS_PATH,
):
    """Post every replay day to the API, oldest day first."""
    api_url = (
        api_url
        or os.environ.get(
            "CVE_TRIAGE_API_URL",
            "http://127.0.0.1:8000",
        )
    ).rstrip("/")

    feature_config = load_config(FEATURES_PATH)
    pipeline_config = load_config(CONFIG_PATH)
    capacity = int(pipeline_config["capacity"]["k_per_day"])

    batches = read_replay_batches(
        directory=directory,
        feature_config=feature_config,
    )

    for day, frame in batches:
        cves = build_api_records(frame, feature_config)
        payload = {
            "day": day,
            "capacity": capacity,
            "cves": cves,
        }

        request = Request(
            f"{api_url}/rank",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=180) as response:
                response_body = response.read()
                status_code = response.status
        except HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"API returned HTTP {error.code} for day {day}: {details}"
            ) from error
        except URLError as error:
            raise RuntimeError(
                f"Could not reach the API for day {day}: {error}"
            ) from error

        if status_code != 200:
            raise RuntimeError(
                f"API returned HTTP {status_code} for day {day}."
            )

        result = json.loads(response_body)

        if str(result.get("day")) != day:
            raise RuntimeError(
                f"API returned day {result.get('day')!r} "
                f"for replay day {day!r}."
            )

        ranking = result.get("ranking")

        if not isinstance(ranking, list) or len(ranking) != len(cves):
            raise RuntimeError(
                f"API returned {len(ranking) if isinstance(ranking, list) else 'no'} "
                f"ranking rows for {len(cves)} CVEs on {day}."
            )

        print(
            f"day={day} "
            f"count={len(ranking)} "
            f"model_version={result.get('model_version')} "
            f"fallback={result.get('fallback')}"
        )


def main():
    replay_batches()


if __name__ == "__main__":
    main()
