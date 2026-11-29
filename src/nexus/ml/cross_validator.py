
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    explained_variance_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    matthews_corrcoef,
    precision_score,
    r2_score,
    recall_score,
)

from sklearn.model_selection import KFold, StratifiedKFold

from src.nexus.ml.model_registry import ModelRegistry
from src.nexus.ml.imbalance import ImbalanceHandlingService
from src.nexus.schemas.preparation import PreparationConfig
from src.nexus.services.data_preprocessor import DatasetPreprocessor


class CrossValidator:
    """Evaluate registered supervised models using cross-validation."""

    def evaluate(
        self,
        frame: pd.DataFrame,
        target_column: str,
        task: str,
        n_splits: int = 5,
        random_state: int = 42,
        preparation_config: PreparationConfig | None = None,
        resampling_method: str | None = None,
        resampling_strategy="auto",
        smote_k_neighbors: int = 5,
    ) -> dict:
        """Compare models using identical folds and fold-local preprocessing."""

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

        if not isinstance(n_splits, int) or isinstance(n_splits, bool):
            raise TypeError("n_splits must be an integer.")

        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")

        if resampling_method is not None:
            if task != "classification":
                raise ValueError(
                    "Resampling is supported only for classification tasks."
                )

            if (
                resampling_method
                not in ImbalanceHandlingService.SUPPORTED_METHODS
            ):
                raise ValueError(
                    f"Unsupported resampling method: {resampling_method}"
                )

        data = frame.copy().reset_index(drop=True)
        data = data.dropna(subset=[target_column])

        if data.empty:
            raise ValueError(
                "No rows remain after removing missing target values."
            )

        X = data.drop(columns=[target_column])
        y = data[target_column]

        if X.empty or X.shape[1] == 0:
            raise ValueError("The dataset has no feature columns.")

        if len(data) < 2 * n_splits:
            raise ValueError(
                "At least 2 * n_splits usable rows are required "
                "so every validation fold contains at least two rows."
            )

        # Configure cross-validation based on the ML task.
        if task == "classification":
            class_counts = y.value_counts()

            if len(class_counts) < 2:
                raise ValueError(
                    "Classification requires at least two target classes."
                )

            if class_counts.min() < n_splits:
                raise ValueError(
                    "Each target class must contain at least "
                    f"{n_splits} samples for stratified cross-validation."
                )

            splitter = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )

            scoring_metric = "f1_score"

        else:
            try:
                y_numeric = pd.to_numeric(y)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Regression target must be numeric."
                ) from exc

            if not np.isfinite(y_numeric.to_numpy(dtype=float)).all():
                raise ValueError(
                    "Regression target must not contain infinite values."
                )

            splitter = KFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )

            scoring_metric = "r2_score"

        splits = splitter.split(X, y)

        # Convert infinite feature values into missing values.
        X = X.replace([np.inf, -np.inf], np.nan)

        results = {}
        fold_details = []

        for fold_number, (train_indices, validation_indices) in enumerate(
            splits,
            start=1,
        ):
            X_train = X.iloc[train_indices]
            X_validation = X.iloc[validation_indices]

            y_train = y.iloc[train_indices]
            y_validation = y.iloc[validation_indices]

            # Every fold receives an independent configuration and
            # a fresh preprocessor fitted only on its training rows.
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

            # Preserve feature/target alignment after row-level preparation.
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
                    "two target classes after preprocessing."
                )

            # Resample only the preprocessed training partition.
            X_model_train = X_train_processed
            y_model_train = y_train_aligned
            resampling_report = None

            if resampling_method is not None:
                imbalance_service = ImbalanceHandlingService()

                (
                    X_model_train,
                    y_model_train,
                    resampling_report,
                ) = imbalance_service.resample(
                    X=X_train_processed,
                    y=y_train_aligned,
                    method=resampling_method,
                    random_state=random_state,
                    sampling_strategy=resampling_strategy,
                    k_neighbors=smote_k_neighbors,
                )

            fold_details.append({
                "fold": fold_number,
                "training_rows": len(y_train_aligned),
                "resampled_training_rows": len(y_model_train),
                "validation_rows": len(y_validation_aligned),
                "resampling_report": resampling_report,
            })

            # get_models() returns fresh estimators for this fold.
            models = ModelRegistry.get_models(
                task=task,
                random_state=random_state,
            )

            for model_name, model in models.items():
                model_result = results.setdefault(
                    model_name,
                    {
                        "fold_metrics": [],
                        "mean_metrics": {},
                        "std_metrics": {},
                        "error": None,
                    },
                )

                # Once a model fails, it is not evaluated further.
                if model_result["error"] is not None:
                    continue

                try:
                    model.fit(X_model_train, y_model_train)
                    predictions = model.predict(X_validation_processed)

                    if task == "classification":
                        metrics = {
                            "accuracy": float(
                                accuracy_score(
                                    y_validation_aligned,
                                    predictions,
                                )
                            ),
                            "balanced_accuracy": float(
                                balanced_accuracy_score(
                                    y_validation_aligned,
                                    predictions,
                                )
                            ),
                            "precision": float(
                                precision_score(
                                    y_validation_aligned,
                                    predictions,
                                    average="weighted",
                                    zero_division=0,
                                )
                            ),
                            "recall": float(
                                recall_score(
                                    y_validation_aligned,
                                    predictions,
                                    average="weighted",
                                    zero_division=0,
                                )
                            ),
                            "f1_score": float(
                                f1_score(
                                    y_validation_aligned,
                                    predictions,
                                    average="weighted",
                                    zero_division=0,
                                )
                            ),
                            "matthews_corrcoef": float(
                                matthews_corrcoef(
                                    y_validation_aligned,
                                    predictions,
                                )
                            ),
                        }

                    else:
                        mse = mean_squared_error(
                            y_validation_aligned,
                            predictions,
                        )

                        metrics = {
                            "mae": float(
                                mean_absolute_error(
                                    y_validation_aligned,
                                    predictions,
                                )
                            ),
                            "mse": float(mse),
                            "rmse": float(np.sqrt(mse)),
                            "r2_score": float(
                                r2_score(
                                    y_validation_aligned,
                                    predictions,
                                )
                            ),
                            "explained_variance": float(
                                explained_variance_score(
                                    y_validation_aligned,
                                    predictions,
                                )
                            ),
                        }

                    model_result["fold_metrics"].append({
                        "fold": fold_number,
                        **metrics,
                    })

                except Exception as exc:
                    model_result["error"] = (
                        f"Fold {fold_number} failed: {exc}"
                    )

        # Aggregate only models that succeeded on every fold.
        successful = {}

        for model_name, model_result in results.items():
            if (
                model_result["error"] is not None
                or len(model_result["fold_metrics"]) != n_splits
            ):
                if model_result["error"] is None:
                    model_result["error"] = (
                        "Model did not complete every cross-validation fold."
                    )
                continue

            metric_names = [
                name
                for name in model_result["fold_metrics"][0]
                if name != "fold"
            ]

            for metric_name in metric_names:
                values = [
                    fold[metric_name]
                    for fold in model_result["fold_metrics"]
                ]

                model_result["mean_metrics"][metric_name] = float(
                    np.mean(values)
                )
                model_result["std_metrics"][metric_name] = float(
                    np.std(values, ddof=0)
                )

            successful[model_name] = model_result

        if not successful:
            errors = {
                name: result["error"]
                for name, result in results.items()
            }
            raise RuntimeError(
                f"All models failed cross-validation: {errors}"
            )

        # Preserve the existing model-selection criteria.
        if task == "classification":
            best_model_name = max(
                successful,
                key=lambda name: successful[name]["mean_metrics"][
                    "f1_score"
                ],
            )
        else:
            best_model_name = max(
                successful,
                key=lambda name: successful[name]["mean_metrics"][
                    "r2_score"
                ],
            )

        return {
            "task": task,
            "target_column": target_column,
            "n_splits": n_splits,
            "random_state": random_state,
            "scoring_metric": scoring_metric,
            "best_model_name": best_model_name,
            "folds": fold_details,
            "results": results,
        }
