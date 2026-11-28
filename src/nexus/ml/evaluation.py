
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    matthews_corrcoef,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


class ModelEvaluationService:
    """Generate detailed classification and regression evaluation reports."""

    SUPPORTED_TASKS = ("classification", "regression")

    def evaluate_classification(
        self,
        y_true,
        y_pred,
        y_proba=None,
        class_labels=None,
    ) -> dict:
        """Calculate classification metrics and optional probability diagnostics."""

        # Validate and initialize arrays.
        actual, predicted = self._validate_arrays(y_true, y_pred)

        # Preserve all known model classes in the confusion matrix.
        if class_labels is not None:
            labels = list(class_labels)

            if len(set(labels)) != len(labels):
                raise ValueError("Class labels must be unique.")

            observed_labels = set(
                np.concatenate([actual, predicted])
            )

            if not observed_labels.issubset(set(labels)):
                raise ValueError(
                    "Actual and predicted labels must exist in class_labels."
                )
        else:
            labels = pd.unique(
                np.concatenate([actual, predicted])
            ).tolist()

        # Generate confusion matrix.
        matrix = confusion_matrix(
            actual,
            predicted,
            labels=labels,
        )

        # Calculate per-class metrics.
        precision, recall, f1, support = precision_recall_fscore_support(
            actual,
            predicted,
            labels=labels,
            zero_division=0,
        )

        total = int(matrix.sum())
        per_class = []

        for index, label in enumerate(labels):
            true_positive = int(matrix[index, index])
            false_positive = int(matrix[:, index].sum()) - true_positive
            false_negative = int(matrix[index, :].sum()) - true_positive
            true_negative = (
                total
                - true_positive
                - false_positive
                - false_negative
            )

            specificity_denominator = true_negative + false_positive

            specificity = (
                true_negative / specificity_denominator
                if specificity_denominator
                else 0.0
            )

            per_class.append({
                "class": self._python_value(label),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1_score": float(f1[index]),
                "specificity": float(specificity),
                "support": int(support[index]),
            })

        probability_metrics = self._evaluate_probability_metrics(
            actual,
            y_proba,
            class_labels,
        )

        return {
            "task": "classification",
            "metrics": {
                "accuracy": float(
                    accuracy_score(actual, predicted)
                ),
                "balanced_accuracy": float(
                    balanced_accuracy_score(actual, predicted)
                ),
                "precision_weighted": float(
                    precision_score(
                        actual,
                        predicted,
                        average="weighted",
                        zero_division=0,
                    )
                ),
                "recall_weighted": float(
                    recall_score(
                        actual,
                        predicted,
                        average="weighted",
                        zero_division=0,
                    )
                ),
                "f1_weighted": float(
                    f1_score(
                        actual,
                        predicted,
                        average="weighted",
                        zero_division=0,
                    )
                ),
                "matthews_correlation": float(
                    matthews_corrcoef(actual, predicted)
                ),
            },
            "confusion_matrix": {
                "labels": [
                    self._python_value(label)
                    for label in labels
                ],
                "values": matrix.tolist(),
            },
            "per_class_metrics": per_class,
            "probability_metrics": probability_metrics,
            "evaluation_rows": len(actual),
        }

    def evaluate_regression(
        self,
        y_true,
        y_pred,
    ) -> dict:
        """Calculate regression metrics and residual diagnostics."""

        actual, predicted = self._validate_arrays(y_true, y_pred)

        if not np.issubdtype(actual.dtype, np.number):
            raise ValueError("Regression targets must be numeric.")

        if not np.issubdtype(predicted.dtype, np.number):
            raise ValueError("Regression predictions must be numeric.")

        actual = actual.astype(float)
        predicted = predicted.astype(float)

        if not np.isfinite(actual).all():
            raise ValueError(
                "Regression targets contain non-finite values."
            )

        if not np.isfinite(predicted).all():
            raise ValueError(
                "Regression predictions contain non-finite values."
            )

        residuals = actual - predicted
        mse = mean_squared_error(actual, predicted)

        return {
            "task": "regression",
            "metrics": {
                "mae": float(
                    mean_absolute_error(actual, predicted)
                ),
                "mse": float(mse),
                "rmse": float(np.sqrt(mse)),
                "r2_score": float(
                    r2_score(actual, predicted)
                ),
                "explained_variance": float(
                    explained_variance_score(actual, predicted)
                ),
                "median_absolute_error": float(
                    median_absolute_error(actual, predicted)
                ),
                "max_error": float(
                    max_error(actual, predicted)
                ),
            },
            "residual_diagnostics": {
                "mean_residual": float(
                    np.mean(residuals)
                ),
                "median_residual": float(
                    np.median(residuals)
                ),
                "residual_std": float(
                    np.std(residuals)
                ),
                "mean_absolute_residual": float(
                    np.mean(np.abs(residuals))
                ),
                "maximum_absolute_residual": float(
                    np.max(np.abs(residuals))
                ),
            },
            "evaluation_rows": len(actual),
        }

    def compare_generalization(
        self,
        train_report: dict,
        test_report: dict,
        task: str,
    ) -> dict:
        """Compare training and test metrics to assess generalization."""

        if task not in self.SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported task '{task}'. "
                f"Supported tasks: {self.SUPPORTED_TASKS}"
            )

        if train_report.get("task") != task:
            raise ValueError("Training report task does not match.")

        if test_report.get("task") != task:
            raise ValueError("Test report task does not match.")

        if task == "classification":
            metric_names = (
                "accuracy",
                "balanced_accuracy",
                "f1_weighted",
            )
            higher_is_better = True

        else:
            metric_names = (
                "mae",
                "rmse",
                "r2_score",
            )

        train_metrics = train_report.get("metrics", {})
        test_metrics = test_report.get("metrics", {})

        comparisons = {}

        for metric_name in metric_names:
            if metric_name not in train_metrics:
                raise ValueError(
                    f"Training report is missing '{metric_name}'."
                )

            if metric_name not in test_metrics:
                raise ValueError(
                    f"Test report is missing '{metric_name}'."
                )

            train_value = float(train_metrics[metric_name])
            test_value = float(test_metrics[metric_name])

            if not np.isfinite(train_value) or not np.isfinite(test_value):
                raise ValueError(
                    f"Metric '{metric_name}' contains non-finite values."
                )

            if task == "classification":
                gap = train_value - test_value
            else:
                # For error metrics, larger test values indicate degradation.
                if metric_name == "r2_score":
                    gap = train_value - test_value
                else:
                    gap = test_value - train_value

            comparisons[metric_name] = {
                "train": train_value,
                "test": test_value,
                "generalization_gap": float(gap),
                "interpretation": (
                    "Positive values indicate better training "
                    "performance than test performance."
                ),
            }

        return {
            "task": task,
            "training_rows": train_report.get("evaluation_rows"),
            "test_rows": test_report.get("evaluation_rows"),
            "metrics": comparisons,
            "note": (
                "Training metrics are in-sample and may be optimistic. "
                "A positive generalization gap indicates weaker test "
                "performance for the compared metric. Interpret gaps "
                "in the context of dataset size and variability."
            ),
        }
    
    def _evaluate_probability_metrics(
        self,
        actual,
        y_proba,
        class_labels,
    ) -> dict:
        """Calculate ROC-AUC and average precision when probabilities exist."""

        if y_proba is None:
            return {
                "status": "unavailable",
                "reason": "Predicted probabilities were not provided.",
                "metrics": {},
            }

        probabilities = np.asarray(y_proba)

        if probabilities.ndim != 2:
            raise ValueError(
                "Predicted probabilities must be a two-dimensional array."
            )

        if probabilities.shape[0] != len(actual):
            raise ValueError(
                "Probability rows must match the number of evaluation rows."
            )

        if not np.issubdtype(probabilities.dtype, np.number):
            raise ValueError(
                "Predicted probabilities must be numeric."
            )

        probabilities = probabilities.astype(float)

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Predicted probabilities contain non-finite values."
            )

        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError(
                "Predicted probabilities must be between 0 and 1."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-5,
        ):
            raise ValueError(
                "Each probability row must sum to approximately 1."
            )

        if class_labels is None:
            class_labels = pd.unique(actual).tolist()
        else:
            class_labels = list(class_labels)

        if len(class_labels) != probabilities.shape[1]:
            raise ValueError(
                "The number of class labels must match probability columns."
            )

        if len(set(class_labels)) != len(class_labels):
            raise ValueError("Class labels must be unique.")

        if not set(pd.unique(actual)).issubset(set(class_labels)):
            raise ValueError(
                "Every actual target label must exist in class_labels."
            )

        if len(class_labels) < 2:
            raise ValueError("At least two class labels are required.")

        actual_classes = set(pd.unique(actual))

        # Binary classification.
        if len(class_labels) == 2:
            if len(actual_classes) != 2:
                return {
                    "status": "unavailable",
                    "reason": (
                        "Binary ROC-AUC requires both classes in "
                        "the evaluation targets."
                    ),
                    "metrics": {},
                }

            positive_label = class_labels[1]
            binary_actual = (
                actual == positive_label
            ).astype(int)

            positive_probabilities = probabilities[:, 1]

            roc_auc = roc_auc_score(
                binary_actual,
                positive_probabilities,
            )

            average_precision = average_precision_score(
                binary_actual,
                positive_probabilities,
            )

            return {
                "status": "available",
                "method": "binary",
                "positive_class": self._python_value(
                    positive_label
                ),
                "metrics": {
                    "roc_auc": float(roc_auc),
                    "average_precision": float(
                        average_precision
                    ),
                },
            }

        # Multiclass classification.
        if actual_classes != set(class_labels):
            return {
                "status": "unavailable",
                "reason": (
                    "Multiclass ROC-AUC requires every model class "
                    "to be present in the evaluation targets."
                ),
                "metrics": {},
            }

        try:
            roc_auc = roc_auc_score(
                actual,
                probabilities,
                labels=class_labels,
                multi_class="ovr",
                average="macro",
            )

            class_average_precisions = []

            for index, label in enumerate(class_labels):
                binary_actual = (
                    actual == label
                ).astype(int)

                class_average_precisions.append(
                    average_precision_score(
                        binary_actual,
                        probabilities[:, index],
                    )
                )

            macro_average_precision = float(
                np.mean(class_average_precisions)
            )

            return {
                "status": "available",
                "method": "multiclass_ovr",
                "metrics": {
                    "roc_auc_macro_ovr": float(roc_auc),
                    "average_precision_macro": (
                        macro_average_precision
                    ),
                },
                "per_class_average_precision": {
                    str(self._python_value(label)): float(score)
                    for label, score in zip(
                        class_labels,
                        class_average_precisions,
                    )
                },
            }

        except ValueError as exc:
            return {
                "status": "unavailable",
                "reason": str(exc),
                "metrics": {},
            }

    @staticmethod
    def _validate_arrays(y_true, y_pred):
        """Validate target and prediction arrays."""

        if isinstance(y_true, pd.DataFrame) or isinstance(
            y_pred, pd.DataFrame
        ):
            raise TypeError(
                "Targets and predictions must be one-dimensional."
            )

        actual = np.asarray(y_true)
        predicted = np.asarray(y_pred)

        if actual.ndim != 1 or predicted.ndim != 1:
            raise ValueError(
                "Targets and predictions must be one-dimensional."
            )

        if len(actual) != len(predicted):
            raise ValueError(
                "Target and prediction lengths must match."
            )

        if len(actual) < 2:
            raise ValueError(
                "At least two evaluation rows are required."
            )

        if pd.isna(actual).any() or pd.isna(predicted).any():
            raise ValueError(
                "Targets and predictions cannot contain missing values."
            )

        return actual, predicted

    @staticmethod
    def _python_value(value):
        """Convert NumPy scalar values into native Python values."""

        if isinstance(value, np.generic):
            return value.item()

        return value
