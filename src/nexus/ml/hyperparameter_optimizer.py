from __future__ import annotations
from collections.abc import Mapping

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    KFold,
    ParameterGrid,
    ParameterSampler,
    StratifiedKFold,
)

from src.nexus.ml.model_registry import ModelRegistry
from src.nexus.schemas.preparation import PreparationConfig
from src.nexus.services.data_preprocessor import DatasetPreprocessor


class HyperparameterOptimizer:
    """
    Optimize registered ML models using leakage-safe cross-validation.

    Preprocessing is fitted independently inside each training fold.
    """

    PARAMETER_SPACES = {
        "classification": {
            "logistic_regression": {
                "C": [0.01, 0.1, 1.0, 10.0],
            },
            "decision_tree": {
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "criterion": ["gini", "entropy"],
            },
            "random_forest": {
                "n_estimators": [100, 200],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt", "log2"],
            },
        },
        "regression": {
            "linear_regression": {
                "fit_intercept": [True, False],
            },
            "decision_tree": {
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "criterion": [
                    "squared_error",
                    "friedman_mse",
                    "absolute_error",
                ],
            },
            "random_forest": {
                "n_estimators": [100, 200],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
                "max_features": [1.0, "sqrt", "log2"],
            },
        },
    }

    def optimize(
        self,
        frame: pd.DataFrame,
        target_column: str,
        task: str,
        method: str = "randomized",
        n_splits: int = 5,
        n_iter: int = 20,
        random_state: int = 42,
        preparation_config: PreparationConfig | None = None,
        parameter_spaces: dict | None = None,
    ) -> dict:
        """Search model configurations and rank them by CV performance."""

        self._validate_inputs(
            frame=frame,
            target_column=target_column,
            task=task,
            method=method,
            n_splits=n_splits,
            n_iter=n_iter,
        )

        data = frame.copy().reset_index(drop=True)
        data = data.dropna(subset=[target_column])

        X = data.drop(columns=[target_column])
        y = data[target_column]

        if X.empty or X.shape[1] == 0:
            raise ValueError("The dataset has no feature columns.")

        if len(data) < 2 * n_splits:
            raise ValueError(
                "At least 2 * n_splits usable rows are required."
            )

        if task == "classification":
            if y.nunique() < 2:
                raise ValueError(
                    "Classification requires at least two target classes."
                )

            if y.value_counts().min() < n_splits:
                raise ValueError(
                    "Each target class must contain at least n_splits "
                    "samples."
                )

            splitter = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )
            splits = list(splitter.split(X, y))
            scoring_metric = "f1_score"

        else:
            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError("Regression target must be numeric.")

            if not np.isfinite(y.to_numpy(dtype=float)).all():
                raise ValueError(
                    "Regression target contains infinite values."
                )

            splitter = KFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )
            splits = list(splitter.split(X))
            scoring_metric = "r2_score"

        X = X.replace([np.inf, -np.inf], np.nan)

        # Prepare each fold once. Candidate models share the same
        # leakage-safe transformed data.
        prepared_folds = []

        for fold_number, (train_indices, validation_indices) in enumerate(
            splits,
            start=1,
        ):
            X_train = X.iloc[train_indices]
            X_validation = X.iloc[validation_indices]

            y_train = y.iloc[train_indices]
            y_validation = y.iloc[validation_indices]

            fold_config = (
                preparation_config.model_copy(deep=True)
                if preparation_config is not None
                else PreparationConfig()
            )
            fold_config.target_column = None

            preprocessor = DatasetPreprocessor(config=fold_config)
            preprocessor.fit(X_train)

            X_train_processed = preprocessor.transform(X_train)
            X_validation_processed = preprocessor.transform(X_validation)

            y_train_aligned = y_train.loc[X_train_processed.index]
            y_validation_aligned = y_validation.loc[
                X_validation_processed.index
            ]

            if X_train_processed.empty or X_validation_processed.empty:
                raise ValueError(
                    f"Preprocessing left an empty partition in fold "
                    f"{fold_number}."
                )

            if (
                task == "classification"
                and y_train_aligned.nunique() < 2
            ):
                raise ValueError(
                    f"Training fold {fold_number} contains fewer than "
                    "two classes after preprocessing."
                )

            prepared_folds.append({
                "fold": fold_number,
                "X_train": X_train_processed,
                "X_validation": X_validation_processed,
                "y_train": y_train_aligned,
                "y_validation": y_validation_aligned,
            })

        models = ModelRegistry.get_models(
            task=task,
            random_state=random_state,
        )

        if parameter_spaces is None:
            search_spaces = self.PARAMETER_SPACES[task]
        else:
            if not isinstance(parameter_spaces, Mapping):
                raise TypeError(
                    "parameter_spaces must be a dictionary-like mapping."
                )

            if not parameter_spaces:
                raise ValueError(
                    "parameter_spaces cannot be empty."
                )

            search_spaces = parameter_spaces

        if not isinstance(search_spaces, Mapping):
            raise TypeError("Model parameter spaces must be a mapping.")

        unknown_models = set(search_spaces) - set(models)

        if unknown_models:
            raise ValueError(
                f"Unsupported models in parameter spaces: "
                f"{sorted(unknown_models)}"
            )

        for model_name, space in search_spaces.items():
            if not isinstance(space, Mapping):
                raise TypeError(
                    f"Parameter space for '{model_name}' must be a mapping."
                )

            if not space:
                raise ValueError(
                    f"Parameter space for '{model_name}' cannot be empty."
                )

            for parameter_name, values in space.items():
                if not isinstance(parameter_name, str) or not parameter_name:
                    raise ValueError("Parameter names must be non-empty strings.")

                if values is None or isinstance(values, (str, bytes)):
                    raise ValueError(
                        f"Invalid candidate values for parameter '{parameter_name}'."
                    )

                if hasattr(values, "__len__") and len(values) == 0:
                    raise ValueError(
                        f"Candidate values for '{parameter_name}' cannot be empty."
                    )

        if unknown_models:
            raise ValueError(
                f"Unsupported models in parameter spaces: "
                f"{sorted(unknown_models)}"
            )

        results = {}

        for model_name, base_model in models.items():
            space = search_spaces.get(model_name)

            if not space:
                continue

            if method == "grid":
                candidates = list(ParameterGrid(space))
            else:
                candidates = list(
                    ParameterSampler(
                        space,
                        n_iter=n_iter,
                        random_state=random_state,
                    )
                )

            model_candidates = []

            for candidate_number, parameters in enumerate(
                candidates,
                start=1,
            ):
                fold_scores = []
                error = None

                try:
                    # Validate parameter names before evaluation.
                    base_model.set_params(**parameters)

                    for fold in prepared_folds:
                        model = ModelRegistry.get_models(
                            task=task,
                            random_state=random_state,
                        )[model_name]

                        model.set_params(**parameters)

                        model.fit(
                            fold["X_train"],
                            fold["y_train"],
                        )

                        predictions = model.predict(
                            fold["X_validation"]
                        )

                        if task == "classification":
                            from sklearn.metrics import f1_score

                            score = f1_score(
                                fold["y_validation"],
                                predictions,
                                average="weighted",
                                zero_division=0,
                            )
                        else:
                            from sklearn.metrics import r2_score

                            score = r2_score(
                                fold["y_validation"],
                                predictions,
                            )

                        if not np.isfinite(score):
                            raise ValueError(
                                "Model produced a non-finite score."
                            )

                        fold_scores.append(float(score))

                except Exception as exc:
                    error = str(exc)

                completed = len(fold_scores) == n_splits

                model_candidates.append({
                    "candidate": candidate_number,
                    "parameters": parameters,
                    "fold_scores": fold_scores,
                    "mean_score": (
                        float(np.mean(fold_scores))
                        if completed else None
                    ),
                    "std_score": (
                        float(np.std(fold_scores, ddof=0))
                        if completed else None
                    ),
                    "error": error,
                })

            successful = [
                item
                for item in model_candidates
                if item["mean_score"] is not None
            ]

            successful.sort(
                key=lambda item: item["mean_score"],
                reverse=True,
            )

            results[model_name] = {
                "candidate_count": len(model_candidates),
                "successful_candidates": len(successful),
                "best_parameters": (
                    successful[0]["parameters"] if successful else None
                ),
                "best_score": (
                    successful[0]["mean_score"] if successful else None
                ),
                "best_score_std": (
                    successful[0]["std_score"] if successful else None
                ),
                "ranking": successful,
                "failures": [
                    item for item in model_candidates
                    if item["error"] is not None
                ],
            }

        successful_models = {
            name: result
            for name, result in results.items()
            if result["best_score"] is not None
        }

        if not successful_models:
            raise RuntimeError(
                "All optimization candidates failed."
            )

        best_model_name = max(
            successful_models,
            key=lambda name: successful_models[name]["best_score"],
        )

        return {
            "task": task,
            "target_column": target_column,
            "method": method,
            "n_splits": n_splits,
            "n_iter": n_iter if method == "randomized" else None,
            "random_state": random_state,
            "scoring_metric": scoring_metric,
            "best_model_name": best_model_name,
            "best_parameters": successful_models[
                best_model_name
            ]["best_parameters"],
            "best_score": successful_models[
                best_model_name
            ]["best_score"],
            "results": results,
        }

    @staticmethod
    def _validate_inputs(
        frame,
        target_column,
        task,
        method,
        n_splits,
        n_iter,
    ):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        if frame.empty:
            raise ValueError("Input dataset is empty.")

        if target_column not in frame.columns:
            raise ValueError(
                f"Target column '{target_column}' was not found."
            )

        if task not in ModelRegistry.SUPPORTED_TASKS:
            raise ValueError(f"Unsupported ML task: {task}")

        if method not in ("grid", "randomized"):
            raise ValueError(
                "method must be either 'grid' or 'randomized'."
            )

        if (
            not isinstance(n_splits, int)
            or isinstance(n_splits, bool)
        ):
            raise TypeError("n_splits must be an integer.")

        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")

        if (
            not isinstance(n_iter, int)
            or isinstance(n_iter, bool)
        ):
            raise TypeError("n_iter must be an integer.")

        if n_iter < 1:
            raise ValueError("n_iter must be at least 1.")