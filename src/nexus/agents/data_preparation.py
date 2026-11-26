
from pathlib import Path
from typing import Any
import json

import pandas as pd
from pydantic import ValidationError

from src.nexus.agents.base import BaseAgent
from src.nexus.core.config import get_settings
from src.nexus.schemas.agent import AgentName
from src.nexus.schemas.preparation import PreparationConfig
from src.nexus.schemas.project import ProjectRequest
from src.nexus.services.dataset_inspector import DatasetInspector
from src.nexus.services.data_preprocessor import DatasetPreprocessor


class DataPreparationAgent(BaseAgent):
    """
    Inspects, validates, and prepares a local dataset.

    Responsibilities:
    - Validate project and preparation configuration.
    - Load a dataset through DatasetInspector.
    - Generate a structured quality report.
    - Apply reusable preprocessing transformations.
    - Save prepared data without modifying the original.
    - Return JSON-serializable preparation metadata.

    Model development and evaluation are outside this agent's scope.
    """

    agent_name = AgentName.DATA_PREPARATION
    supported_task_types = ("prepare_dataset",)

    def __init__(
        self,
        inspector: DatasetInspector | None = None,
        preprocessor_class=DatasetPreprocessor,
        output_directory: str | Path | None = None,
    ) -> None:
        settings = get_settings()

        self.inspector = inspector or DatasetInspector(
            allowed_root=settings.RAW_DATA_DIR,
        )

        self.preprocessor_class = preprocessor_class

        self.output_directory = Path(
            output_directory or settings.PROCESSED_DATA_DIR
        ).expanduser().resolve()

    def process(
        self,
        input_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Inspect and prepare a dataset for downstream ML tasks."""

        if not isinstance(input_data, dict):
            raise ValueError(
                "Agent input must be a dictionary."
            )

        project_data = input_data.get("project")

        if not isinstance(project_data, dict):
            raise ValueError(
                "Project information must be a dictionary."
            )

        try:
            project = ProjectRequest.model_validate(
                project_data
            )
        except ValidationError as exc:
            raise ValueError(
                f"Invalid project information: {exc}"
            ) from exc

        dataset_path = input_data.get("dataset_path")

        if dataset_path is None:
            dataset_path = project.dataset_path

        if dataset_path is None:
            raise ValueError(
                "A local dataset path is required for preparation."
            )

        dataset_path = Path(dataset_path).expanduser()

        config_data = input_data.get(
            "preparation_config",
            {},
        )

        if not isinstance(config_data, dict):
            raise ValueError(
                "Preparation configuration must be a dictionary."
            )

        # Use the project target when no explicit target is supplied.
        config_data = dict(config_data)

        if (
            "target_column" not in config_data
            and project.target_column is not None
        ):
            config_data["target_column"] = project.target_column

        try:
            config = PreparationConfig.model_validate(
                config_data
            )
        except ValidationError as exc:
            raise ValueError(
                f"Invalid preparation configuration: {exc}"
            ) from exc

        # Load and inspect the original dataset.
        frame = self.inspector.load_dataset(dataset_path)

        quality_report = self.inspector.inspect(
            frame,
            dataset_name=dataset_path.name,
        )

        # Fit preprocessing only on the supplied training dataset.
        preprocessor = self.preprocessor_class(config)

        prepared_frame = preprocessor.fit_transform(frame)

        if prepared_frame.empty:
            raise ValueError(
                "Prepared dataset contains no rows."
            )

        # Create output directory and a distinct output filename.
        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        
        # Generate a collision-safe output filename.
        output_name = f"{dataset_path.stem}_prepared.csv"

        output_path = (
            self.output_directory / output_name
        ).resolve()

        counter = 1

        while output_path.exists():
            output_name = (
                f"{dataset_path.stem}_prepared_{counter}.csv"
            )

            output_path = (
                self.output_directory / output_name
            ).resolve()

            counter += 1

        # Prevent accidentally overwriting the source dataset.
        if output_path == dataset_path.resolve():
            raise ValueError(
                "Prepared output cannot overwrite the source dataset."
            )


        prepared_frame.to_csv(
            output_path,
            index=False,
        )

        remaining_missing = int(
            prepared_frame.isna().sum().sum()
        )

        warnings = list(quality_report.warnings)

        if remaining_missing:
            warnings.append(
                f"Prepared dataset still contains "
                f"{remaining_missing} missing cells."
            )

        if config.missing_value_strategy.value == "keep":
            warnings.append(
                "Missing values were retained by configuration. "
                "Some downstream ML estimators may not support them."
            )

        if config.scaling_strategy.value == "none":
            warnings.append(
                "Numerical feature scaling was disabled."
            )

        if config.encoding_strategy.value == "none":
            warnings.append(
                "Categorical feature encoding was disabled. "
                "Non-numeric features may require further processing."
            )

        # Preserve target-column information for downstream agents.
        feature_names = [
            str(name)
            for name in prepared_frame.columns
            if name != config.target_column
        ]

        return {
            "agent_status": "data_preparation_completed",
            "project_id": str(project.project_id),
            "project_name": project.project_name,
            "source_dataset": str(dataset_path.resolve()),
            "prepared_dataset": str(output_path),
            "original_shape": {
                "rows": int(frame.shape[0]),
                "columns": int(frame.shape[1]),
            },
            "prepared_shape": {
                "rows": int(prepared_frame.shape[0]),
                "columns": int(prepared_frame.shape[1]),
            },
            "target_column": config.target_column,
            "feature_columns": feature_names,
            "quality_report": quality_report.model_dump(
                mode="json"
            ),
            "preparation_config": config.model_dump(
                mode="json"
            ),
            "preparation_metadata": {
                "numeric_columns": preprocessor.numeric_columns,
                "categorical_columns": preprocessor.categorical_columns,
                "output_columns": [
                    str(column)
                    for column in prepared_frame.columns
                ],
                "remaining_missing_cells": remaining_missing,
                "output_size_bytes": output_path.stat().st_size,
            },
            "warnings": warnings,
            "limitations": [
                "Preprocessing parameters were fitted on the supplied dataset.",
                "A separate train/test split and training-only fitting "
                "must be handled by the downstream model workflow.",
                "Potential outliers are reported, not automatically removed.",
                "Prepared data is not guaranteed to be suitable for every estimator.",
            ],
        }
