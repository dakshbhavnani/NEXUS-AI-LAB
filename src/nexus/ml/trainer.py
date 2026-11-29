from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.nexus.ml.explainability import ExplainabilityService
from src.nexus.ml.model_registry import ModelRegistry
from src.nexus.services.data_preprocessor import DatasetPreprocessor
from src.nexus.ml.evaluation import ModelEvaluationService
from src.nexus.ml.imbalance import ImbalanceHandlingService


class MLTrainer:
    """Train and compare multiple supervised ML models."""

    def train(
        self,
        frame: pd.DataFrame,
        target_column: str,
        task: str,
        test_size: float = 0.2,
        random_state: int = 42,
        resampling_method: str | None = None,
        resampling_strategy="auto",
        smote_k_neighbors: int = 5,
    ) -> dict:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        if frame.empty:
            raise ValueError("Input dataset is empty.")

        if target_column not in frame.columns:
            raise ValueError(f"Target column '{target_column}' was not found.")

        if task not in ModelRegistry.SUPPORTED_TASKS:
            raise ValueError(f"Unsupported ML task: {task}")

        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")

        # Reset indexes so feature and target rows remain aligned.
        data = frame.copy().reset_index(drop=True)
        data = data.dropna(subset=[target_column])

        if data.empty:
            raise ValueError("No rows remain after removing missing target values.")

        X = data.drop(columns=[target_column])
        y = data[target_column]

        if X.empty or X.shape[1] == 0:
            raise ValueError("The dataset has no feature columns.")

        if task == "classification" and y.nunique() < 2:
            raise ValueError("Classification requires at least two target classes.")

        if task == "regression":
            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError("Regression target must be numeric.")

            if not np.isfinite(y.to_numpy(dtype=float)).all():
                raise ValueError("Regression target contains infinite values.")

        if len(data) < 5:
            raise ValueError("At least 5 usable rows are required for training.")

        # Convert infinite feature values to missing values so the
        # existing preprocessing pipeline can handle them.
        X = X.replace([np.inf, -np.inf], np.nan)

        # Stratify only when both partitions can contain every class.
        stratify = None
        if task == "classification":
            class_counts = y.value_counts()
            number_of_classes = len(class_counts)
            test_count = int(np.ceil(len(y) * test_size))
            train_count = len(y) - test_count

            if (
                class_counts.min() >= 2
                and test_count >= number_of_classes
                and train_count >= number_of_classes
            ):
                stratify = y

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )

        # Fit preprocessing on training data only.
        preprocessor = DatasetPreprocessor()
        preprocessor.fit(X_train)

        X_train_processed = preprocessor.transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        # Keep labels aligned if the preprocessor removes any rows.
        y_train = y_train.loc[X_train_processed.index]
        y_test = y_test.loc[X_test_processed.index]

        if X_train_processed.empty or X_test_processed.empty:
            raise ValueError("Preprocessing left an empty training or test partition.")

        if y_train.nunique() < 2 and task == "classification":
            raise ValueError("Training data contains fewer than two target classes.")

        # Preserve the original training partition for evaluation.
        X_model_train = X_train_processed
        y_model_train = y_train

        imbalance_analysis = None
        resampling_report = None

        if task == "classification":
            imbalance_service = ImbalanceHandlingService()

            # Analyze the original training class distribution.
            imbalance_analysis = imbalance_service.detect_imbalance(
                y_train
            )

            if resampling_method is not None:
                X_model_train, y_model_train, resampling_report = (
                    imbalance_service.resample(
                        X=X_train_processed,
                        y=y_train,
                        method=resampling_method,
                        random_state=random_state,
                        sampling_strategy=resampling_strategy,
                        k_neighbors=smote_k_neighbors,
                    )
                )

        elif resampling_method is not None:
            raise ValueError(
                "Resampling is supported only for classification tasks."
            )

        models = ModelRegistry.get_models(
            task=task,
            random_state=random_state,
        )

        results = {}

        for model_name, model in models.items():
            try:
                model.fit(X_model_train, y_model_train)
                predictions = model.predict(X_test_processed)

                if task == "classification":
                    metrics = {
                        "accuracy": float(accuracy_score(y_test, predictions)),
                        "precision": float(
                            precision_score(
                                y_test,
                                predictions,
                                average="weighted",
                                zero_division=0,
                            )
                        ),
                        "recall": float(
                            recall_score(
                                y_test,
                                predictions,
                                average="weighted",
                                zero_division=0,
                            )
                        ),
                        "f1_score": float(
                            f1_score(
                                y_test,
                                predictions,
                                average="weighted",
                                zero_division=0,
                            )
                        ),
                    }
                else:
                    mse = mean_squared_error(y_test, predictions)
                    metrics = {
                        "mae": float(mean_absolute_error(y_test, predictions)),
                        "mse": float(mse),
                        "rmse": float(np.sqrt(mse)),
                        "r2_score": (
                            float(r2_score(y_test, predictions))
                            if len(y_test) >= 2
                            else None
                        ),
                    }

                results[model_name] = {
                    "model": model,
                    "metrics": metrics,
                }

            except Exception as exc:
                # Keep other models running if one model fails.
                results[model_name] = {
                    "model": None,
                    "metrics": {},
                    "error": str(exc),
                }

        successful = {
            name: result
            for name, result in results.items()
            if result["model"] is not None
        }

        if not successful:
            errors = {
                name: result.get("error", "Unknown error")
                for name, result in results.items()
            }
            raise RuntimeError(f"All model training attempts failed: {errors}")

        if task == "classification":
            best_model_name = max(
                successful,
                key=lambda name: successful[name]["metrics"]["f1_score"],
            )
        else:
            # Prefer R² when it can be calculated; otherwise use lower RMSE.
            has_r2 = any(
                result["metrics"]["r2_score"] is not None
                for result in successful.values()
            )

            if has_r2:
                best_model_name = max(
                    successful,
                    key=lambda name: (
                        successful[name]["metrics"]["r2_score"]
                        if successful[name]["metrics"]["r2_score"] is not None
                        else float("-inf")
                    ),
                )
            else:
                best_model_name = min(
                    successful,
                    key=lambda name: successful[name]["metrics"]["rmse"],
                )

        # Explain the selected model using held-out test data only.
        explainability = ExplainabilityService().analyze(
            model=successful[best_model_name]["model"],
            features=X_test_processed,
            target=y_test,
            task=task,
            n_repeats=5,
            random_state=random_state,
        )


        # Generate advanced evaluation for the selected model.
                # Generate advanced evaluation for the selected model.
        evaluation = ModelEvaluationService()

        best_model = successful[best_model_name]["model"]

        # Generate predictions using the same trained model.
        y_train_predictions = best_model.predict(X_train_processed)
        y_test_predictions = best_model.predict(X_test_processed)

        if task == "classification":
            model_classes = getattr(best_model, "classes_", None)

            predict_proba = getattr(best_model, "predict_proba", None)

            y_test_probabilities = None

            if callable(predict_proba) and model_classes is not None:
                y_test_probabilities = predict_proba(X_test_processed)

            # Evaluate training performance.
            training_evaluation = evaluation.evaluate_classification(
                y_true=y_train,
                y_pred=y_train_predictions,
                class_labels=model_classes,
            )

            # Evaluate test performance, including probability metrics.
            advanced_evaluation = evaluation.evaluate_classification(
                y_true=y_test,
                y_pred=y_test_predictions,
                y_proba=y_test_probabilities,
                class_labels=model_classes,
            )

        else:
            # Evaluate training performance.
            training_evaluation = evaluation.evaluate_regression(
                y_true=y_train,
                y_pred=y_train_predictions,
            )

            # Evaluate test performance.
            advanced_evaluation = evaluation.evaluate_regression(
                y_true=y_test,
                y_pred=y_test_predictions,
            )

        # Compare training and test performance.
        generalization_diagnostics = evaluation.compare_generalization(
            train_report=training_evaluation,
            test_report=advanced_evaluation,
            task=task,
        )

                # Preserve genuine held-out predictions for downstream evaluation.
        evaluation_data = {
            "y_true": y_test.tolist(),
            "y_pred": np.asarray(y_test_predictions).tolist(),
            "train_y_true": y_train.tolist(),
            "train_y_pred": np.asarray(y_train_predictions).tolist(),
        }

        if task == "classification":
            evaluation_data["class_labels"] = (
                np.asarray(model_classes).tolist()
                if model_classes is not None
                else None
            )

            evaluation_data["y_proba"] = (
                np.asarray(y_test_probabilities).tolist()
                if y_test_probabilities is not None
                else None
            )


        return {
            "task": task,
            "target_column": target_column,
            "best_model_name": best_model_name,
            "best_model": successful[best_model_name]["model"],
            "preprocessor": preprocessor,
            "results": results,
            "training_rows": len(y_train),
            "testing_rows": len(y_test),
            "explainability": explainability,
            "advanced_evaluation": advanced_evaluation,
            "generalization_diagnostics": generalization_diagnostics,
            "imbalance_analysis": imbalance_analysis,
            "resampling_report": resampling_report,
            "model_training_rows": len(y_model_train),
            "evaluation_data": evaluation_data,
        }
