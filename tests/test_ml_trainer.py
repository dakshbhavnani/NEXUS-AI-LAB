import numpy as np
import pandas as pd
import pytest

from src.nexus.ml.trainer import MLTrainer


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(42)
    rows = 120

    feature_a = rng.normal(size=rows)
    feature_b = rng.normal(size=rows)

    target = np.where(
        feature_a + feature_b > 0,
        "positive",
        "negative",
    )

    return pd.DataFrame({
        "feature_a": feature_a,
        "feature_b": feature_b,
        "target": target,
    })


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(42)
    rows = 120

    feature_a = rng.normal(size=rows)
    feature_b = rng.normal(size=rows)

    target = 5 * feature_a + 2 * feature_b + rng.normal(
        scale=0.2,
        size=rows,
    )

    return pd.DataFrame({
        "feature_a": feature_a,
        "feature_b": feature_b,
        "target": target,
    })


def test_classification_training(classification_data):
    trainer = MLTrainer()

    result = trainer.train(
        frame=classification_data,
        target_column="target",
        task="classification",
    )

    assert result["task"] == "classification"
    assert result["best_model"] is not None
    assert result["best_model_name"] in result["results"]
    assert result["training_rows"] > 0
    assert result["testing_rows"] > 0
    explanation = result["explainability"]

    assert explanation["task"] == "classification"
    assert explanation["feature_count"] > 0
    assert explanation["n_repeats"] == 5
    assert len(explanation["permutation_importance"]) > 0
    evaluation = result["advanced_evaluation"]

    assert evaluation["task"] == "classification"
    assert "accuracy" in evaluation["metrics"]
    assert "balanced_accuracy" in evaluation["metrics"]
    assert "matthews_correlation" in evaluation["metrics"]
    assert evaluation["confusion_matrix"]["values"]
    assert evaluation["per_class_metrics"]

    probability_metrics = evaluation["probability_metrics"]

    assert probability_metrics["status"] == "available"
    assert "roc_auc" in probability_metrics["metrics"]
    assert "average_precision" in probability_metrics["metrics"]


def test_regression_training(regression_data):
    trainer = MLTrainer()

    result = trainer.train(
        frame=regression_data,
        target_column="target",
        task="regression",
    )

    assert result["task"] == "regression"
    assert result["best_model"] is not None
    assert result["best_model_name"] in result["results"]
    assert result["results"][result["best_model_name"]]["metrics"]["rmse"] >= 0
    explanation = result["explainability"]

    assert explanation["task"] == "regression"
    assert explanation["feature_count"] > 0
    assert explanation["n_repeats"] == 5
    assert len(explanation["permutation_importance"]) > 0
    evaluation = result["advanced_evaluation"]

    assert evaluation["task"] == "regression"
    assert "mae" in evaluation["metrics"]
    assert "rmse" in evaluation["metrics"]
    assert "r2_score" in evaluation["metrics"]
    assert "mean_residual" in evaluation["residual_diagnostics"]


def test_missing_target_column_is_rejected(classification_data):
    trainer = MLTrainer()

    with pytest.raises(ValueError, match="Target column"):
        trainer.train(
            frame=classification_data,
            target_column="missing_target",
            task="classification",
        )


def test_unsupported_task_is_rejected(classification_data):
    trainer = MLTrainer()

    with pytest.raises(ValueError, match="Unsupported ML task"):
        trainer.train(
            frame=classification_data,
            target_column="target",
            task="clustering",
        )


def test_target_is_not_used_as_a_feature(classification_data):
    trainer = MLTrainer()

    result = trainer.train(
        frame=classification_data,
        target_column="target",
        task="classification",
    )

    assert "target" not in result["preprocessor"].feature_columns


def test_classification_training_without_resampling_reports_distribution(
    classification_data,
):
    result = MLTrainer().train(
        frame=classification_data,
        target_column="target",
        task="classification",
    )

    assert result["imbalance_analysis"] is not None
    assert result["resampling_report"] is None
    assert result["model_training_rows"] == result["training_rows"]


@pytest.mark.parametrize(
    "method",
    ["random_over", "random_under", "smote"],
)
def test_classification_training_with_resampling(
    classification_data,
    method,
):
    result = MLTrainer().train(
        frame=classification_data,
        target_column="target",
        task="classification",
        resampling_method=method,
    )

    report = result["resampling_report"]

    assert report is not None
    assert report["method"] == method
    assert result["model_training_rows"] == report["resampled_samples"]
    assert result["training_rows"] == report["original_samples"]
    assert result["testing_rows"] > 0

    # Evaluation must use the original training partition.
    assert (
        result["generalization_diagnostics"]["training_rows"]
        == result["training_rows"]
    )


def test_regression_training_rejects_resampling(regression_data):
    with pytest.raises(
        ValueError,
        match="only for classification",
    ):
        MLTrainer().train(
            frame=regression_data,
            target_column="target",
            task="regression",
            resampling_method="random_over",
        )


def test_invalid_resampling_method_is_rejected(classification_data):
    with pytest.raises(
        ValueError,
        match="Unsupported resampling method",
    ):
        MLTrainer().train(
            frame=classification_data,
            target_column="target",
            task="classification",
            resampling_method="invalid",
        )
