import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import mlflow.sklearn
import yaml
from fastapi import FastAPI, Request
from mlflow.tracking import MlflowClient


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_served_model():
    """Load the configured MLflow model using its registered alias."""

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

    return app


app = create_app()