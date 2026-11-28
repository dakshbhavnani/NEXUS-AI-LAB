
import json

import numpy as np
import pytest

from src.nexus.ml.evaluation import ModelEvaluationService


@pytest.fixture
def service():
    return ModelEvaluationService()


def test_classification_metrics(service):
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]

    result = service.evaluate_classification(y_true, y_pred)

    assert result["task"] == "classification"
    assert result["evaluation_rows"] == 4

    metrics = result["metrics"]

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["f1_weighted"] > 0
    assert -1 <= metrics["matthews_correlation"] <= 1


def test_classification_confusion_matrix(service):
    result = service.evaluate_classification(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
    )

    matrix = result["confusion_matrix"]

    assert matrix["labels"] == [0, 1]
    assert matrix["values"] == [
        [1, 1],
        [0, 2],
    ]


def test_classification_per_class_metrics(service):
    result = service.evaluate_classification(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
    )

    classes = result["per_class_metrics"]

    assert len(classes) == 2
    assert classes[0]["class"] == 0
    assert classes[0]["specificity"] == pytest.approx(1.0)
    assert classes[1]["specificity"] == pytest.approx(0.5)


def test_classification_supports_string_labels(service):
    result = service.evaluate_classification(
        ["cat", "dog", "cat", "dog"],
        ["cat", "dog", "dog", "dog"],
    )

    assert result["confusion_matrix"]["labels"] == ["cat", "dog"]
    assert result["evaluation_rows"] == 4


def test_regression_metrics(service):
    y_true = [3.0, -0.5, 2.0, 7.0]
    y_pred = [2.5, 0.0, 2.0, 8.0]

    result = service.evaluate_regression(y_true, y_pred)

    metrics = result["metrics"]

    assert result["task"] == "regression"
    assert metrics["mae"] == pytest.approx(0.5)
    assert metrics["mse"] == pytest.approx(0.375)
    assert metrics["rmse"] == pytest.approx(np.sqrt(0.375))
    assert metrics["r2_score"] == pytest.approx(
        1 - 1.5 / 29.1875
    )


def test_regression_residual_diagnostics(service):
    result = service.evaluate_regression(
        [3.0, -0.5, 2.0, 7.0],
        [2.5, 0.0, 2.0, 8.0],
    )

    diagnostics = result["residual_diagnostics"]

    assert diagnostics["mean_residual"] == pytest.approx(-0.25)
    assert diagnostics["median_residual"] == pytest.approx(-0.25)
    assert diagnostics["maximum_absolute_residual"] == pytest.approx(1.0)


def test_regression_additional_metrics(service):
    result = service.evaluate_regression(
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 2.0, 5.0],
    )

    metrics = result["metrics"]

    assert "explained_variance" in metrics
    assert "median_absolute_error" in metrics
    assert "max_error" in metrics


def test_mismatched_lengths_are_rejected(service):
    with pytest.raises(ValueError, match="lengths must match"):
        service.evaluate_classification(
            [0, 1, 0],
            [0, 1],
        )


def test_two_dimensional_arrays_are_rejected(service):
    with pytest.raises(ValueError, match="one-dimensional"):
        service.evaluate_classification(
            [[0], [1]],
            [[0], [1]],
        )


def test_dataframe_targets_are_rejected(service):
    import pandas as pd

    with pytest.raises(TypeError, match="one-dimensional"):
        service.evaluate_classification(
            pd.DataFrame({"target": [0, 1]}),
            [0, 1],
        )


def test_missing_values_are_rejected(service):
    with pytest.raises(ValueError, match="missing values"):
        service.evaluate_classification(
            [0, 1, np.nan],
            [0, 1, 1],
        )


def test_insufficient_rows_are_rejected(service):
    with pytest.raises(ValueError, match="At least two"):
        service.evaluate_regression([1.0], [1.0])


def test_non_numeric_regression_target_is_rejected(service):
    with pytest.raises(ValueError, match="numeric"):
        service.evaluate_regression(
            ["low", "high"],
            [1.0, 2.0],
        )


def test_infinite_regression_values_are_rejected(service):
    with pytest.raises(ValueError, match="non-finite"):
        service.evaluate_regression(
            [1.0, np.inf],
            [1.0, 2.0],
        )


def test_infinite_regression_predictions_are_rejected(service):
    with pytest.raises(ValueError, match="non-finite"):
        service.evaluate_regression(
            [1.0, 2.0],
            [1.0, np.inf],
        )


def test_classification_report_is_json_serializable(service):
    result = service.evaluate_classification(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
    )

    serialized = json.dumps(result)

    assert isinstance(serialized, str)


def test_regression_report_is_json_serializable(service):
    result = service.evaluate_regression(
        [1.0, 2.0, 3.0],
        [1.1, 1.9, 3.2],
    )

    serialized = json.dumps(result)

    assert isinstance(serialized, str)


def test_binary_probability_metrics():
    service = ModelEvaluationService()

    result = service.evaluate_classification(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 0, 1, 1],
        y_proba=[
            [0.90, 0.10],
            [0.80, 0.20],
            [0.20, 0.80],
            [0.10, 0.90],
        ],
        class_labels=[0, 1],
    )

    probability_metrics = result["probability_metrics"]

    assert probability_metrics["status"] == "available"
    assert probability_metrics["method"] == "binary"
    assert probability_metrics["metrics"]["roc_auc"] == pytest.approx(1.0)
    assert probability_metrics["metrics"]["average_precision"] == pytest.approx(1.0)


def test_binary_probability_metrics_support_string_labels():
    service = ModelEvaluationService()

    result = service.evaluate_classification(
        y_true=["cat", "dog", "cat", "dog"],
        y_pred=["cat", "dog", "cat", "dog"],
        y_proba=[
            [0.90, 0.10],
            [0.20, 0.80],
            [0.85, 0.15],
            [0.10, 0.90],
        ],
        class_labels=["cat", "dog"],
    )

    probability_metrics = result["probability_metrics"]

    assert probability_metrics["status"] == "available"
    assert probability_metrics["positive_class"] == "dog"
    assert probability_metrics["metrics"]["roc_auc"] == pytest.approx(1.0)


def test_multiclass_probability_metrics():
    service = ModelEvaluationService()

    result = service.evaluate_classification(
        y_true=["A", "B", "C", "A", "B", "C"],
        y_pred=["A", "B", "C", "A", "B", "C"],
        y_proba=[
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.05, 0.05, 0.90],
            [0.80, 0.10, 0.10],
            [0.10, 0.80, 0.10],
            [0.10, 0.10, 0.80],
        ],
        class_labels=["A", "B", "C"],
    )

    probability_metrics = result["probability_metrics"]

    assert probability_metrics["status"] == "available"
    assert probability_metrics["method"] == "multiclass_ovr"
    assert probability_metrics["metrics"]["roc_auc_macro_ovr"] == pytest.approx(1.0)
    assert probability_metrics["metrics"]["average_precision_macro"] == pytest.approx(1.0)
    assert len(probability_metrics["per_class_average_precision"]) == 3


def test_probability_metrics_are_unavailable_without_probabilities():
    service = ModelEvaluationService()

    result = service.evaluate_classification(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 0, 1],
    )

    assert result["probability_metrics"]["status"] == "unavailable"
    assert result["probability_metrics"]["metrics"] == {}


def test_binary_auc_unavailable_when_test_data_has_one_class():
    service = ModelEvaluationService()

    result = service.evaluate_classification(
        y_true=[0, 0, 0],
        y_pred=[0, 0, 0],
        y_proba=[
            [0.90, 0.10],
            [0.80, 0.20],
            [0.70, 0.30],
        ],
        class_labels=[0, 1],
    )

    assert result["probability_metrics"]["status"] == "unavailable"


def test_multiclass_auc_unavailable_when_a_class_is_missing():
    service = ModelEvaluationService()

    result = service.evaluate_classification(
        y_true=["A", "B", "A", "B"],
        y_pred=["A", "B", "A", "B"],
        y_proba=[
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.80, 0.10, 0.10],
            [0.10, 0.80, 0.10],
        ],
        class_labels=["A", "B", "C"],
    )

    assert result["probability_metrics"]["status"] == "unavailable"


@pytest.mark.parametrize(
    "probabilities",
    [
        [[0.8, 0.8], [0.2, 0.8]],
        [[1.2, -0.2], [0.2, 0.8]],
        [[0.8, 0.2], [np.nan, 0.8]],
        [[0.8, 0.2]],
        [[0.8, 0.2, 0.0], [0.2, 0.8, 0.0]],
    ],
)
def test_invalid_probability_inputs_are_rejected(probabilities):
    service = ModelEvaluationService()

    with pytest.raises(ValueError):
        service.evaluate_classification(
            y_true=[0, 1],
            y_pred=[0, 1],
            y_proba=probabilities,
            class_labels=[0, 1],
        )


def test_probability_report_is_json_serializable():
    import json

    service = ModelEvaluationService()

    result = service.evaluate_classification(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 0, 1, 1],
        y_proba=[
            [0.90, 0.10],
            [0.80, 0.20],
            [0.20, 0.80],
            [0.10, 0.90],
        ],
        class_labels=[0, 1],
    )

    json.dumps(result)


def test_classification_generalization_comparison():
    service = ModelEvaluationService()

    train_report = {
        "task": "classification",
        "evaluation_rows": 100,
        "metrics": {
            "accuracy": 0.98,
            "balanced_accuracy": 0.97,
            "f1_weighted": 0.98,
        },
    }

    test_report = {
        "task": "classification",
        "evaluation_rows": 30,
        "metrics": {
            "accuracy": 0.90,
            "balanced_accuracy": 0.89,
            "f1_weighted": 0.90,
        },
    }

    result = service.compare_generalization(
        train_report,
        test_report,
        "classification",
    )

    assert result["task"] == "classification"
    assert result["training_rows"] == 100
    assert result["test_rows"] == 30

    assert result["metrics"]["accuracy"]["train"] == 0.98
    assert result["metrics"]["accuracy"]["test"] == 0.90
    assert np.isclose(
        result["metrics"]["accuracy"]["generalization_gap"],
        0.08,
    )


def test_regression_generalization_comparison():
    service = ModelEvaluationService()

    train_report = {
        "task": "regression",
        "evaluation_rows": 100,
        "metrics": {
            "mae": 2.0,
            "rmse": 3.0,
            "r2_score": 0.95,
        },
    }

    test_report = {
        "task": "regression",
        "evaluation_rows": 30,
        "metrics": {
            "mae": 4.0,
            "rmse": 5.0,
            "r2_score": 0.80,
        },
    }

    result = service.compare_generalization(
        train_report,
        test_report,
        "regression",
    )

    assert result["task"] == "regression"

    assert result["metrics"]["mae"]["generalization_gap"] == 2.0
    assert result["metrics"]["rmse"]["generalization_gap"] == 2.0
    assert np.isclose(
        result["metrics"]["r2_score"]["generalization_gap"],
        0.15,
    )


def test_generalization_supports_negative_performance_gap():
    service = ModelEvaluationService()

    train_report = {
        "task": "classification",
        "evaluation_rows": 100,
        "metrics": {
            "accuracy": 0.85,
            "balanced_accuracy": 0.84,
            "f1_weighted": 0.85,
        },
    }

    test_report = {
        "task": "classification",
        "evaluation_rows": 30,
        "metrics": {
            "accuracy": 0.90,
            "balanced_accuracy": 0.91,
            "f1_weighted": 0.90,
        },
    }

    result = service.compare_generalization(
        train_report,
        test_report,
        "classification",
    )

    assert np.isclose(
        result["metrics"]["accuracy"]["generalization_gap"],
        -0.05,
    )


def test_generalization_rejects_unsupported_task():
    service = ModelEvaluationService()

    with pytest.raises(ValueError, match="Unsupported task"):
        service.compare_generalization({}, {}, "clustering")


def test_generalization_rejects_mismatched_training_task():
    service = ModelEvaluationService()

    train_report = {
        "task": "regression",
        "metrics": {},
    }

    test_report = {
        "task": "classification",
        "metrics": {},
    }

    with pytest.raises(
        ValueError,
        match="Training report task does not match",
    ):
        service.compare_generalization(
            train_report,
            test_report,
            "classification",
        )


def test_generalization_rejects_mismatched_test_task():
    service = ModelEvaluationService()

    train_report = {
        "task": "classification",
        "metrics": {},
    }

    test_report = {
        "task": "regression",
        "metrics": {},
    }

    with pytest.raises(
        ValueError,
        match="Test report task does not match",
    ):
        service.compare_generalization(
            train_report,
            test_report,
            "classification",
        )


def test_generalization_rejects_missing_metrics():
    service = ModelEvaluationService()

    train_report = {
        "task": "classification",
        "metrics": {
            "accuracy": 0.95,
        },
    }

    test_report = {
        "task": "classification",
        "metrics": {
            "accuracy": 0.90,
        },
    }

    with pytest.raises(ValueError, match="balanced_accuracy"):
        service.compare_generalization(
            train_report,
            test_report,
            "classification",
        )


def test_generalization_report_is_json_serializable():
    service = ModelEvaluationService()

    train_report = {
        "task": "regression",
        "evaluation_rows": 100,
        "metrics": {
            "mae": 2.0,
            "rmse": 3.0,
            "r2_score": 0.95,
        },
    }

    test_report = {
        "task": "regression",
        "evaluation_rows": 30,
        "metrics": {
            "mae": 4.0,
            "rmse": 5.0,
            "r2_score": 0.80,
        },
    }

    result = service.compare_generalization(
        train_report,
        test_report,
        "regression",
    )

    serialized = json.dumps(result)

    assert isinstance(serialized, str)
    assert "generalization_gap" in serialized
