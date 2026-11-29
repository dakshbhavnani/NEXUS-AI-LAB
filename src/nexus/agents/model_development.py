
from pathlib import Path
from typing import Any

import numpy as np

from src.nexus.agents.base import BaseAgent
from src.nexus.core.config import get_settings
from src.nexus.ml.workflow import MLWorkflow
from src.nexus.services.dataset_inspector import DatasetInspector
from src.nexus.schemas.agent import AgentName


class ModelDevelopmentAgent(BaseAgent):
    """
    Train, evaluate, and save supervised ML models.

    Responsibilities:
    - Load and validate a local dataset.
    - Execute the existing ML workflow.
    - Optionally optimize hyperparameters.
    - Optionally handle class imbalance.
    - Return JSON-serializable model development results.
    """

    agent_name = AgentName.MODEL_DEVELOPMENT

    supported_task_types = (
        "train_model",
        "develop_model",
    )

    def __init__(
        self,
        inspector: DatasetInspector | None = None,
        workflow: MLWorkflow | None = None,
        output_directory: str | Path | None = None,
    ) -> None:
        settings = get_settings()

        self.inspector = inspector or DatasetInspector(
            allowed_root=settings.DATA_DIR,
        )

        self.workflow = workflow or MLWorkflow()

        self.output_directory = Path(
            output_directory or settings.MODELS_DIR
        ).expanduser().resolve()

    def process(
        self,
        input_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute model development for a supplied dataset."""

        if not isinstance(input_data, dict):
            raise ValueError(
                "Agent input must be a dictionary."
            )

        dataset_path = input_data.get("dataset_path")

        if not dataset_path:
            raise ValueError(
                "A dataset_path is required."
            )

        dataset_path = Path(
            dataset_path
        ).expanduser()

        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

        target_column = input_data.get("target_column")

        if not isinstance(target_column, str) or not target_column.strip():
            raise ValueError(
                "A valid target_column is required."
            )

        task = input_data.get("task")

        if task not in ("classification", "regression"):
            raise ValueError(
                "task must be classification or regression."
            )

        # Load the dataset through the configured security boundary.
        frame = self.inspector.load_dataset(dataset_path)

        if target_column not in frame.columns:
            raise ValueError(
                f"Target column '{target_column}' was not found."
            )

        # Validate optional configuration.
        optimize = input_data.get("optimize", False)

        if not isinstance(optimize, bool):
            raise ValueError(
                "optimize must be a boolean."
            )

        resampling_method = input_data.get(
            "resampling_method"
        )

        if resampling_method is not None and task != "classification":
            raise ValueError(
                "Resampling is supported only for classification."
            )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Run the existing ML development workflow.
        result = self.workflow.run(
            frame=frame,
            target_column=target_column,
            task=task,
            artifact_dir=self.output_directory,
            test_size=input_data.get("test_size", 0.2),
            random_state=input_data.get("random_state", 42),
            resampling_method=resampling_method,
            resampling_strategy=input_data.get(
                "resampling_strategy",
                "auto",
            ),
            smote_k_neighbors=input_data.get(
                "smote_k_neighbors",
                5,
            ),
            optimize=optimize,
            optimization_method=input_data.get(
                "optimization_method",
                "randomized",
            ),
            optimization_splits=input_data.get(
                "optimization_splits",
                5,
            ),
            optimization_iterations=input_data.get(
                "optimization_iterations",
                20,
            ),
        )

        best_model_name = result["best_model_name"]

        selected_model = result["results"][best_model_name]

        # Remove estimator objects before returning agent output.
        model_comparison = {}

        for model_name, model_result in result["results"].items():
            model_comparison[model_name] = {
                "metrics": model_result.get("metrics", {}),
                "error": model_result.get("error"),
            }

        return self._to_json_safe({
            "agent_status": "model_development_completed",
            "dataset_path": str(dataset_path.resolve()),
            "dataset_rows": int(len(frame)),
            "dataset_columns": int(len(frame.columns)),
            "target_column": target_column,
            "task": task,
            "best_model_name": best_model_name,
            "best_model_metrics": selected_model["metrics"],
            "model_comparison": model_comparison,
            "training_rows": result["training_rows"],
            "testing_rows": result["testing_rows"],
            "model_training_rows": result["model_training_rows"],
            "imbalance_analysis": result["imbalance_analysis"],
            "resampling_report": result["resampling_report"],
            "advanced_evaluation": result["advanced_evaluation"],
            "generalization_diagnostics": result[
                "generalization_diagnostics"
            ],
            "explainability": result["explainability"],
            "optimization": result["optimization"],
            "artifact_path": result["artifact_path"],
            "evaluation_data": result["evaluation_data"],
        })

    @classmethod
    def _to_json_safe(cls, value):
        """Convert nested NumPy and Path values to JSON-safe values."""

        if isinstance(value, dict):
            return {
                str(key): cls._to_json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [
                cls._to_json_safe(item)
                for item in value
            ]

        if isinstance(value, np.ndarray):
            return cls._to_json_safe(value.tolist())

        if isinstance(value, np.generic):
            return cls._to_json_safe(value.item())

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, float) and not np.isfinite(value):
            return None

        return value
