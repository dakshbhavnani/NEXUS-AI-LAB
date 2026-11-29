
from typing import Any

from src.nexus.agents.base import BaseAgent
from src.nexus.ml.evaluation import ModelEvaluationService
from src.nexus.schemas.agent import AgentName


class EvaluationAgent(BaseAgent):
    """Evaluate model predictions and generate structured reports."""

    agent_name = AgentName.EVALUATION
    supported_task_types = ("evaluate_model", "evaluate_predictions")

    def __init__(
        self,
        evaluation_service: ModelEvaluationService | None = None,
    ):
        self.evaluation_service = (
            evaluation_service or ModelEvaluationService()
        )

    def process(self, input_data: dict) -> dict:
        if not isinstance(input_data, dict):
            raise ValueError("Evaluation input must be a dictionary.")

        task = input_data.get("task")

        if task not in ModelEvaluationService.SUPPORTED_TASKS:
            raise ValueError(
                "Task must be either 'classification' or 'regression'."
            )

        y_true = input_data.get("y_true")
        y_pred = input_data.get("y_pred")

        if y_true is None or y_pred is None:
            raise ValueError(
                "Both y_true and y_pred are required."
            )

        if task == "classification":
            report = self.evaluation_service.evaluate_classification(
                y_true=y_true,
                y_pred=y_pred,
                y_proba=input_data.get("y_proba"),
                class_labels=input_data.get("class_labels"),
            )
        else:
            report = self.evaluation_service.evaluate_regression(
                y_true=y_true,
                y_pred=y_pred,
            )

        generalization_report = None

        train_y_true = input_data.get("train_y_true")
        train_y_pred = input_data.get("train_y_pred")

        if train_y_true is not None or train_y_pred is not None:
            if train_y_true is None or train_y_pred is None:
                raise ValueError(
                    "Both train_y_true and train_y_pred are required "
                    "for generalization analysis."
                )

            if task == "classification":
                train_report = (
                    self.evaluation_service.evaluate_classification(
                        y_true=train_y_true,
                        y_pred=train_y_pred,
                        class_labels=input_data.get("class_labels"),
                    )
                )
            else:
                train_report = (
                    self.evaluation_service.evaluate_regression(
                        y_true=train_y_true,
                        y_pred=train_y_pred,
                    )
                )

            generalization_report = (
                self.evaluation_service.compare_generalization(
                    train_report=train_report,
                    test_report=report,
                    task=task,
                )
            )

        return {
            "agent_status": "evaluation_completed",
            "task": task,
            "evaluation_report": report,
            "generalization_report": generalization_report,
            "evaluation_rows": report["evaluation_rows"],
        }
