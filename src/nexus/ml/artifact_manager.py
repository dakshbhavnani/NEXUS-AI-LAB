from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib


class ModelArtifactManager:
    """Save and load trained NEXUS ML model artifacts."""

    REQUIRED_RESULT_KEYS = {
        "task",
        "target_column",
        "best_model_name",
        "best_model",
        "preprocessor",
        "results",
    }

    @staticmethod
    def save(
        training_result: dict,
        output_dir: str | Path = "artifacts/models",
    ) -> str:
        missing = (
            ModelArtifactManager.REQUIRED_RESULT_KEYS
            - training_result.keys()
        )

        if missing:
            raise ValueError(
                f"Training result is missing required keys: {sorted(missing)}"
            )

        model = training_result["best_model"]
        preprocessor = training_result["preprocessor"]

        if model is None or preprocessor is None:
            raise ValueError("A trained model and preprocessor are required.")

        task = training_result["task"]
        if task not in ("classification", "regression"):
            raise ValueError(f"Unsupported ML task: {task}")

        model_name = training_result["best_model_name"]
        metrics = training_result["results"].get(model_name, {}).get("metrics")

        if not isinstance(metrics, dict) or not metrics:
            raise ValueError("Metrics for the selected model are missing.")

        feature_columns = list(preprocessor.feature_columns)

        artifact = {
            "metadata": {
                "task": task,
                "target_column": training_result["target_column"],
                "model_name": model_name,
                "metrics": metrics,
                "feature_columns": feature_columns,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            "model": model,
            "preprocessor": preprocessor,
        }

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)

        filename = f"nexus_{task}_{uuid4().hex[:12]}.joblib"
        destination = directory / filename
        temporary = directory / f".{filename}.tmp"

        try:
            joblib.dump(artifact, temporary, compress=3)
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()

        return str(destination)

    @staticmethod
    def load(artifact_path: str | Path) -> dict:
        path = Path(artifact_path)

        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {path}")

        artifact = joblib.load(path)

        required_keys = {"metadata", "model", "preprocessor"}
        if not isinstance(artifact, dict) or not required_keys.issubset(artifact):
            raise ValueError("Invalid NEXUS model artifact.")

        metadata = artifact["metadata"]
        if not isinstance(metadata, dict):
            raise ValueError("Invalid artifact metadata.")

        required_metadata = {
            "task",
            "target_column",
            "model_name",
            "metrics",
            "feature_columns",
            "created_at",
        }

        if not required_metadata.issubset(metadata):
            raise ValueError("Artifact metadata is incomplete.")

        return artifact