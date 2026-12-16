"""Train the Phase 2 model against the Compose MLflow server and alias it."""

import argparse
import os
from pathlib import Path

from .data import load_config


def find_project_root():
    """Find the project root from the current working directory.

    The package is installed into site-packages in Docker, so deriving the
    project root from __file__ points outside /app. Docker sets WORKDIR /app;
    local instructions run this command from the repository root.
    """
    current = Path.cwd().resolve()

    for candidate in (current, *current.parents):
        if (candidate / "config.yaml").is_file() and (
            candidate / "features.yaml"
        ).is_file():
            return candidate

    raise FileNotFoundError(
        "Could not find the project root containing config.yaml and "
        "features.yaml. Run this command from the SpecialTopics project "
        "directory (or a subdirectory)."
    )


def resolve_training_data(project_root, data_path=None):
    """Resolve the historical CVE CSV without assuming one folder layout."""
    if data_path is not None:
        candidate = Path(data_path).expanduser()
        if not candidate.is_absolute():
            candidate = project_root / candidate
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Training dataset not found: {candidate}")

    candidates = [
        project_root / "data" / "cve_course_data" / "cves_history.csv",
        project_root / "data" / "cves_history.csv",
        project_root / "cves_history.csv",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not locate cves_history.csv. Place it in one of these "
        "locations or pass --data explicitly:\n" + searched
    )


def register_production_alias(model_name, alias, tracking_uri):
    """Point the configured alias to the newest registered model version."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise RuntimeError(
            f"Training completed but MLflow has no registered versions "
            f"for {model_name!r}."
        )

    latest = max(versions, key=lambda version: int(version.version))
    client.set_registered_model_alias(model_name, alias, latest.version)
    return str(latest.version)


def main():
    project_root = find_project_root()
    config_default = project_root / "config.yaml"
    features_default = project_root / "features.yaml"
    reports_default = project_root / "reports"

    parser = argparse.ArgumentParser(
        description="Train and register the CVE triage model in Compose MLflow."
    )
    parser.add_argument("--data", default=None, help="Path to cves_history.csv")
    parser.add_argument("--features", default=str(features_default))
    parser.add_argument("--config", default=str(config_default))
    parser.add_argument("--reports", default=str(reports_default))
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = load_config(config_path)
    model_name = config.get("model_name", "cve-triage")
    alias = config.get("model_alias", "production")
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")

    data_path = resolve_training_data(project_root, args.data)
    features_path = Path(args.features)
    if not features_path.is_absolute():
        features_path = project_root / features_path
    reports_path = Path(args.reports)
    if not reports_path.is_absolute():
        reports_path = project_root / reports_path

    # Import only when the training command is actually executed.
    from .pipeline import run_pipeline

    print(f"Project root: {project_root}", flush=True)
    print(f"Training data: {data_path}", flush=True)
    print(f"MLflow tracking URI: {tracking_uri}", flush=True)

    run_pipeline(
        data_path=data_path,
        features_path=features_path,
        config_path=config_path,
        reports_path=reports_path,
    )

    version = register_production_alias(model_name, alias, tracking_uri)
    print(f"Registered model: {model_name}", flush=True)
    print(f"Production alias: {alias} -> version {version}", flush=True)
    print("Phase 2 training and registration completed successfully.", flush=True)


if __name__ == "__main__":
    main()
