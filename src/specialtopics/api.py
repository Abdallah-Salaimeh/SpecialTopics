import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path


import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Request

from .data import load_config
from .features import get_feature_columns
from .model import predict_probabilities
from .ranking import (
    NEVER_WAIT_CWES,
    has_never_wait_cwe,
    rank_predictions,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
FEATURES_PATH = PROJECT_ROOT / "features.yaml"
CVE_ID_PATTERN = re.compile(r"^CVE-\d{4}-\d{4,}$", re.IGNORECASE)


def load_served_model():
    """Load the configured MLflow model using its registered alias."""

    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a YAML mapping.")

    model_name = config.get("model_name")
    model_alias = config.get("model_alias", "production")

    if not model_name:
        raise ValueError("model_name is missing from config.yaml.")

    if not model_alias:
        raise ValueError("model_alias is missing from config.yaml.")

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        "http://mlflow:5000",
    )

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    registered_version = client.get_model_version_by_alias(
        model_name,
        model_alias,
    )

    model_uri = f"models:/{model_name}@{model_alias}"
    model = mlflow.sklearn.load_model(model_uri)

    return model, str(registered_version.version)

def _is_missing(value):
    """Return whether a scalar value is missing."""

    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _load_feature_config():
    """Read the feature-role configuration."""

    return load_config(FEATURES_PATH)


def _allowed_input_columns(feature_config):
    """Return columns the API may pass to the model and ranking rule."""

    text_columns, categorical_columns, numeric_columns = (
        get_feature_columns(feature_config)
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


def _split_valid_and_invalid_records(cves, feature_config):
    """Separate invalid CVE records from valid records for ranking."""

    id_column = feature_config["id"]
    time_column = feature_config["time"]
    text_columns, categorical_columns, numeric_columns = (
        get_feature_columns(feature_config)
    )
    allowed_columns = _allowed_input_columns(feature_config)

    valid_records = []
    invalid_records = []

    for raw_record in cves:
        if not isinstance(raw_record, dict):
            raise HTTPException(
                status_code=422,
                detail="Each CVE must be an object with a cve_id.",
            )

        if (
            id_column not in raw_record
            or _is_missing(raw_record.get(id_column))
            or not str(raw_record.get(id_column)).strip()
        ):
            raise HTTPException(
                status_code=422,
                detail="Each CVE must include a non-empty cve_id.",
            )

        record = {
            column: raw_record.get(column)
            for column in allowed_columns
        }

        record[id_column] = str(raw_record[id_column]).strip()

        published_at = pd.to_datetime(
            raw_record.get(time_column),
            errors="coerce",
            utc=True,
        )

        description = raw_record.get("description")
        description_is_empty = (
            _is_missing(description)
            or not str(description).strip()
        )

        malformed_id = not CVE_ID_PATTERN.fullmatch(record[id_column])
        invalid_time = pd.isna(published_at)

        if malformed_id or description_is_empty or invalid_time:
            record["_published_sort"] = (
                None if invalid_time else published_at
            )
            invalid_records.append(record)
            continue

        record[time_column] = published_at.isoformat()

        for column in text_columns:
            value = record.get(column)
            record[column] = "" if _is_missing(value) else str(value)

        for column in categorical_columns + numeric_columns:
            if _is_missing(record.get(column)):
                record[column] = None

        if _is_missing(record.get("cwe_ids")):
            record["cwe_ids"] = ""

        valid_records.append(record)

    return valid_records, invalid_records


def _invalid_sort_key(record, time_column, id_column):
    """Sort invalid rows by publication time, then CVE ID."""

    published_at = record.get("_published_sort")

    if published_at is None:
        return (1, pd.Timestamp.max.tz_localize("UTC"), record[id_column])

    return (0, published_at, record[id_column])


def _never_wait_reasons(cwe_value):
    """Return short explanations for never-wait CWEs on a CVE."""

    if _is_missing(cwe_value):
        return []

    reasons = []
    seen = set()

    for item in str(cwe_value).split(";"):
        cwe = item.strip()

        if cwe in NEVER_WAIT_CWES and cwe not in seen:
            reasons.append(f"never-wait {cwe}")
            seen.add(cwe)

    return reasons[:3]


def _top_critical_text_terms(model, record, feature_config):
    """Find up to three positive TF-IDF term contributions for CRITICAL."""

    try:
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        classes = list(classifier.classes_)
        critical_index = classes.index("CRITICAL")
        coefficients = classifier.coef_[critical_index]
        output_indices = preprocessor.output_indices_

        text_columns, _, _ = get_feature_columns(feature_config)
        contributions = []

        for column in text_columns:
            transformer_name = f"text_{column}"
            transformer = preprocessor.named_transformers_[transformer_name]
            vectorizer = transformer.named_steps["tfidf"]
            text = record.get(column)

            if _is_missing(text):
                text = ""

            vector = vectorizer.transform([str(text)])
            feature_slice = output_indices[transformer_name]
            weights = coefficients[feature_slice]
            term_contributions = vector.multiply(weights).toarray()[0]
            terms = vectorizer.get_feature_names_out()

            for index, contribution in enumerate(term_contributions):
                if contribution > 0:
                    contributions.append(
                        (float(contribution), str(terms[index]))
                    )

        contributions.sort(reverse=True)

        reasons = []
        seen = set()

        for _, term in contributions:
            if term not in seen:
                reasons.append(f"description term: {term}")
                seen.add(term)

            if len(reasons) == 3:
                break

        return reasons

    except Exception:
        LOGGER.debug(
            "Could not extract text reasons for a model-ranked CVE.",
            exc_info=True,
        )
        return []


def _make_valid_ranking_entry(
    record,
    rank,
    score,
    capacity,
    model_version,
    fallback,
    feature_config,
):
    """Build one valid-CVE ranking response entry."""

    id_column = feature_config["id"]
    never_wait_reasons = _never_wait_reasons(record.get("cwe_ids"))

    if never_wait_reasons:
        reasons = never_wait_reasons

    elif fallback:
        reasons = ["v0 publication order"]

    else:
        reasons = _top_critical_text_terms(
            model_version[1],
            record,
            feature_config,
        )

        if not reasons:
            reasons = ["model critical probability"]

    return {
        "cve_id": str(record[id_column]),
        "rank": rank,
        "score": None if score is None else float(score),
        "model_version": model_version[0],
        "within_capacity": rank <= capacity,
        "reasons": reasons[:3],
    }


def _rank_valid_records_v0(valid_records, feature_config):
    """Order valid CVEs with never-wait priority, then the v0 date rule."""

    if not valid_records:
        return []

    id_column = feature_config["id"]
    time_column = feature_config["time"]
    ranked = pd.DataFrame(valid_records).copy()

    ranked["_never_wait"] = ranked["cwe_ids"].apply(
        has_never_wait_cwe
    )
    ranked[time_column] = pd.to_datetime(
        ranked[time_column],
        errors="coerce",
        utc=True,
    )

    ranked = ranked.sort_values(
        ["_never_wait", time_column, id_column],
        ascending=[False, True, True],
        na_position="last",
    ).reset_index(drop=True)

    return ranked.to_dict(orient="records")


def _rank_valid_records_with_model(
    valid_records,
    model,
    feature_config,
):
    """Rank valid CVEs using the model and shared ranking rule."""

    if not valid_records:
        return []

    data = pd.DataFrame(valid_records)
    probabilities, classes = predict_probabilities(
        model,
        data,
        feature_config,
    )

    probabilities = np.asarray(probabilities, dtype=float)

    if probabilities.ndim != 2:
        raise ValueError("Model probabilities must be two-dimensional.")

    if len(probabilities) != len(data):
        raise ValueError("Model returned the wrong number of predictions.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned invalid probabilities.")

    ranked = rank_predictions(
        data,
        probabilities,
        classes,
        feature_config,
    )

    return ranked.to_dict(orient="records")


def create_app(model_loader=None):
    """Create the API app, loading the model once when the app starts."""

    if model_loader is None:
        model_loader = load_served_model

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        app.state.model_version = "v0"
        app.state.fallback = True

        try:
            model, model_version = model_loader()

            if model is None:
                raise RuntimeError("The model loader returned no model.")

            app.state.model = model
            app.state.model_version = str(model_version)
            app.state.fallback = False

        except Exception:
            LOGGER.exception(
                "Could not load the production model; starting in fallback mode."
            )

        yield

    app = FastAPI(
        title="CVE Triage Assistant API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request):
        """Report whether the production model loaded successfully."""

        if request.app.state.fallback:
            return {
                "status": "fallback",
                "model_version": "v0",
            }

        return {
            "status": "ok",
            "model_version": request.app.state.model_version,
        }

    @app.post("/rank")
    def rank(payload: dict, request: Request):
        """Rank every CVE supplied for one review day."""

        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=422,
                detail="The request body must be a JSON object.",
            )

        if "day" not in payload or _is_missing(payload.get("day")):
            raise HTTPException(
                status_code=422,
                detail="The request must include day.",
            )

        if "cves" not in payload:
            raise HTTPException(
                status_code=422,
                detail="The request must include cves.",
            )

        cves = payload["cves"]

        if not isinstance(cves, list):
            raise HTTPException(
                status_code=422,
                detail="cves must be a list.",
            )

        service_config = yaml.safe_load(
            CONFIG_PATH.read_text(encoding="utf-8")
        )
        feature_config = _load_feature_config()

        default_capacity = int(
            service_config.get("capacity", {}).get("k_per_day", 40)
        )

        try:
            capacity = int(payload.get("capacity", default_capacity))
        except (TypeError, ValueError):
            capacity = default_capacity

        if capacity < 1:
            capacity = default_capacity

        valid_records, invalid_records = (
            _split_valid_and_invalid_records(
                cves,
                feature_config,
            )
        )

        app_state = request.app.state
        fallback = bool(app_state.fallback)
        model = app_state.model
        ranked_valid = []

        if valid_records and not fallback and model is not None:
            try:
                ranked_valid = _rank_valid_records_with_model(
                    valid_records,
                    model,
                    feature_config,
                )
            except Exception:
                LOGGER.exception(
                    "Model ranking failed; switching this and later requests to v0."
                )
                app_state.model = None
                app_state.model_version = "v0"
                app_state.fallback = True
                fallback = True

        if fallback:
            ranked_valid = _rank_valid_records_v0(
                valid_records,
                feature_config,
            )
            response_model_version = "v0"
        else:
            response_model_version = str(app_state.model_version)

        id_column = feature_config["id"]
        time_column = feature_config["time"]

        never_wait_valid = [
            record
            for record in ranked_valid
            if has_never_wait_cwe(record.get("cwe_ids"))
        ]
        ordinary_valid = [
            record
            for record in ranked_valid
            if not has_never_wait_cwe(record.get("cwe_ids"))
        ]

        invalid_records.sort(
            key=lambda record: _invalid_sort_key(
                record,
                time_column,
                id_column,
            )
        )

        ordered_entries = []

        for record in never_wait_valid:
            score = None if fallback else record["score"]

            ordered_entries.append(
                {
                    "record": record,
                    "score": score,
                    "invalid": False,
                }
            )

        for record in invalid_records:
            ordered_entries.append(
                {
                    "record": record,
                    "score": None,
                    "invalid": True,
                }
            )

        for record in ordinary_valid:
            score = None if fallback else record["score"]

            ordered_entries.append(
                {
                    "record": record,
                    "score": score,
                    "invalid": False,
                }
            )

        ranking = []

        for rank_number, entry in enumerate(ordered_entries, start=1):
            record = entry["record"]

            if entry["invalid"]:
                reasons = ["invalid record"]
                score = None
            else:
                reasons = None
                score = entry["score"]

            if reasons is None:
                model_version_info = (
                    response_model_version,
                    model,
                )

                formatted = _make_valid_ranking_entry(
                    record,
                    rank_number,
                    score,
                    capacity,
                    model_version_info,
                    fallback,
                    feature_config,
                )
            else:
                formatted = {
                    "cve_id": str(record[id_column]),
                    "rank": rank_number,
                    "score": None,
                    "model_version": response_model_version,
                    "within_capacity": rank_number <= capacity,
                    "reasons": reasons,
                }

            ranking.append(formatted)

        return {
            "day": str(payload["day"]),
            "model_version": response_model_version,
            "fallback": fallback,
            "ranking": ranking,
        }

    return app


app = create_app()
