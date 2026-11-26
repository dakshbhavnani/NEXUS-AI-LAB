
from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)


class ModelRegistry:
    """
    Central registry of supported machine learning models.

    Supports:
    - Classification
    - Regression
    """

    SUPPORTED_TASKS = ("classification", "regression")

    @staticmethod
    def get_models(
        task: str,
        random_state: int = 42,
    ) -> dict[str, BaseEstimator]:
        """
        Return fresh model instances for the requested ML task.
        """

        if task == "classification":
            return {
                "logistic_regression": LogisticRegression(
                    max_iter=1000,
                    random_state=random_state,
                ),
                "decision_tree": DecisionTreeClassifier(
                    random_state=random_state,
                ),
                "random_forest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            }

        if task == "regression":
            return {
                "linear_regression": LinearRegression(),
                "decision_tree": DecisionTreeRegressor(
                    random_state=random_state,
                ),
                "random_forest": RandomForestRegressor(
                    n_estimators=100,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            }

        raise ValueError(
            f"Unsupported ML task: {task}. "
            f"Supported tasks: {ModelRegistry.SUPPORTED_TASKS}"
        )
