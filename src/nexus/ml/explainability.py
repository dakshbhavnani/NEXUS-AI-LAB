from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.utils.validation import check_is_fitted


class ExplainabilityService:
    """
    Explain fitted supervised ML models.

    Provides:
    - Native model feature importance.
    - Model-agnostic permutation importance.
    - Classification and regression support.
    """

    SUPPORTED_TASKS = ("classification", "regression")

    def analyze(
        self,
        model,
        features: pd.DataFrame,
        target,
        task: str,
        n_repeats: int = 10,
        random_state: int = 42,
    ) -> dict:
        """Generate global feature-importance explanations."""

        self._validate_inputs(
            model=model,
            features=features,
            target=target,
            task=task,
            n_repeats=n_repeats,
        )

        check_is_fitted(model)

        if task == "classification":
            scoring = "f1_weighted"
            scoring_metric = "weighted_f1"
        else:
            scoring = "r2"
            scoring_metric = "r2"

        native_importance = self._native_importance(
            model=model,
            feature_names=list(features.columns),
        )

        permutation_result = permutation_importance(
            estimator=model,
            X=features,
            y=target,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
        )

        permutation_importance_data = []

        for index, feature_name in enumerate(features.columns):
            permutation_importance_data.append({
                "feature": feature_name,
                "importance_mean": float(
                    permutation_result.importances_mean[index]
                ),
                "importance_std": float(
                    permutation_result.importances_std[index]
                ),
            })

        permutation_importance_data.sort(
            key=lambda item: item["importance_mean"],
            reverse=True,
        )

        for rank, item in enumerate(
            permutation_importance_data,
            start=1,
        ):
            item["rank"] = rank

        return {
            "task": task,
            "scoring_metric": scoring_metric,
            "feature_count": len(features.columns),
            "native_importance": native_importance,
            "permutation_importance": permutation_importance_data,
            "n_repeats": n_repeats,
            "random_state": random_state,
        }

    @staticmethod
    def _native_importance(
        model,
        feature_names: list[str],
    ) -> list[dict] | None:
        """Extract native importance or coefficient magnitudes."""

        if hasattr(model, "feature_importances_"):
            values = np.asarray(
                model.feature_importances_,
                dtype=float,
            )

            importance_type = "feature_importances"

        elif hasattr(model, "coef_"):
            coefficients = np.asarray(
                model.coef_,
                dtype=float,
            )

            if coefficients.ndim == 1:
                values = np.abs(coefficients)
            else:
                values = np.mean(
                    np.abs(coefficients),
                    axis=0,
                )

            importance_type = "absolute_coefficients"

        else:
            return None

        if values.ndim != 1 or len(values) != len(feature_names):
            raise ValueError(
                "Model importance dimensions do not match feature names."
            )

        results = [
            {
                "feature": feature_name,
                "importance": float(value),
            }
            for feature_name, value in zip(feature_names, values)
        ]

        results.sort(
            key=lambda item: item["importance"],
            reverse=True,
        )

        for rank, item in enumerate(results, start=1):
            item["rank"] = rank

        return {
            "type": importance_type,
            "features": results,
        }

    @classmethod
    def _validate_inputs(
        cls,
        model,
        features,
        target,
        task,
        n_repeats,
    ):
        if not isinstance(features, pd.DataFrame):
            raise TypeError(
                "Evaluation features must be a pandas DataFrame."
            )

        if model is None:
            raise ValueError("A fitted model is required.")

        if features.empty or features.shape[1] == 0:
            raise ValueError(
                "Evaluation features cannot be empty."
            )

        if not features.columns.is_unique:
            raise ValueError(
                "Duplicate feature names are not supported."
            )

        if not all(
            isinstance(column, str)
            for column in features.columns
        ):
            raise ValueError(
                "All feature names must be strings."
            )

        if task not in cls.SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported ML task: {task}"
            )

        if isinstance(target, pd.DataFrame):
            raise TypeError(
                "Target must be a one-dimensional array or Series."
            )

        target_values = np.asarray(target)

        if target_values.ndim != 1:
            raise ValueError(
                "Target must contain one-dimensional values."
            )

        if len(target_values) != len(features):
            raise ValueError(
                "Evaluation features and target lengths must match."
            )

        if len(target_values) < 2:
            raise ValueError(
                "At least two evaluation rows are required."
            )

        if pd.isna(target_values).any():
            raise ValueError(
                "Evaluation target contains missing values."
            )

        if task == "classification":
            if len(np.unique(target_values)) < 2:
                raise ValueError(
                    "Classification evaluation requires at least "
                    "two target classes."
                )

        elif not np.issubdtype(
            target_values.dtype,
            np.number,
        ):
            raise ValueError(
                "Regression target must be numeric."
            )

        elif not np.isfinite(
            target_values.astype(float)
        ).all():
            raise ValueError(
                "Regression target contains infinite values."
            )

        if (
            not isinstance(n_repeats, int)
            or isinstance(n_repeats, bool)
        ):
            raise TypeError(
                "n_repeats must be an integer."
            )

        if n_repeats < 1:
            raise ValueError(
                "n_repeats must be at least 1."
            )