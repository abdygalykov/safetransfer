"""MLflow tracking and model registry."""

from __future__ import annotations

from pathlib import Path

import joblib
import mlflow
import mlflow.pyfunc
import pandas as pd

from . import config
from .features import FEATURES

EXPERIMENT = "safetransfer-fraud"
REGISTERED_NAME = "safetransfer-fraud-scorer"
TRACKING_URI = f"sqlite:///{(config.ROOT / 'mlflow.db').as_posix()}"


class SafeTransferModel(mlflow.pyfunc.PythonModel):
    """Registry wrapper: returns the calibrated fraud probability."""

    def load_context(self, context):
        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        return self.bundle["model"].predict_proba(model_input[FEATURES])[:, 1]


def start(run_name: str):
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(config.ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow.start_run(run_name=run_name)


def log_model_run(name: str, params: dict, metrics: dict) -> None:
    with start(name):
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})


def register_final(bundle_path: Path, params: dict, metrics: dict, figures_dir: Path,
                   example: pd.DataFrame) -> int:
    """Log the final model run with its artifacts, register it and point the
    @champion alias at the new version. Returns the version number."""
    with start("lightgbm-final"):
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(bundle_path), artifact_path="bundle")
        for png in sorted(Path(figures_dir).glob("*.png")):
            mlflow.log_artifact(str(png), artifact_path="figures")
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=SafeTransferModel(),
            artifacts={"bundle": str(bundle_path)},
            code_paths=[str(Path(__file__).resolve().parent)],
            input_example=example[FEATURES],
            pip_requirements=["lightgbm", "scikit-learn", "pandas", "numpy", "joblib", "shap"],
        )
    version = mlflow.register_model(info.model_uri, REGISTERED_NAME).version
    client = mlflow.MlflowClient()
    client.update_registered_model(REGISTERED_NAME, description=(
        "Calibrated LightGBM fraud scorer for P2P transfers and cash-outs (PaySim). "
        "Decision thresholds and Smart Limit settings are stored in the bundle artifact."))
    client.set_registered_model_alias(REGISTERED_NAME, "champion", version)
    return int(version)
