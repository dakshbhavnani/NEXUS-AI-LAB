import pytest

from sklearn.datasets import load_wine, load_diabetes

from src.nexus.ml.hyperparameter_optimizer import (
    HyperparameterOptimizer,
)


@pytest.fixture
def optimizer():
    return HyperparameterOptimizer()


@pytest.fixture
def wine_frame():
    return load_wine(as_frame=True).frame


@pytest.fixture
def diabetes_frame():
    return load_diabetes(as_frame=True).frame


def test_classification_randomized_search(
    optimizer,
    wine_frame,
):
    result = optimizer.optimize(
        frame=wine_frame,
        target_column="target",
        task="classification",
        method="randomized",
        n_splits=3,
        n_iter=2,
        parameter_spaces={
            "logistic_regression": {
                "C": [0.1, 1.0],
            },
        },
    )

    assert result["task"] == "classification"
    assert result["best_model_name"] == "logistic_regression"
    assert result["scoring_metric"] == "f1_score"
    assert result["best_score"] > 0
    assert len(
        result["results"]["logistic_regression"]["ranking"]
    ) == 2


def test_regression_grid_search(
    optimizer,
    diabetes_frame,
):
    result = optimizer.optimize(
        frame=diabetes_frame,
        target_column="target",
        task="regression",
        method="grid",
        n_splits=3,
        parameter_spaces={
            "linear_regression": {
                "fit_intercept": [True, False],
            },
        },
    )

    assert result["task"] == "regression"
    assert result["best_model_name"] == "linear_regression"
    assert result["scoring_metric"] == "r2_score"
    assert len(
        result["results"]["linear_regression"]["ranking"]
    ) == 2


def test_randomized_search_is_reproducible(
    optimizer,
    wine_frame,
):
    options = {
        "frame": wine_frame,
        "target_column": "target",
        "task": "classification",
        "method": "randomized",
        "n_splits": 3,
        "n_iter": 2,
        "random_state": 42,
        "parameter_spaces": {
            "logistic_regression": {
                "C": [0.01, 0.1, 1.0, 10.0],
            },
        },
    }

    first = optimizer.optimize(**options)
    second = optimizer.optimize(**options)

    assert first["best_parameters"] == second["best_parameters"]
    assert first["best_score"] == pytest.approx(
        second["best_score"]
    )


def test_invalid_method_is_rejected(
    optimizer,
    wine_frame,
):
    with pytest.raises(ValueError, match="method"):
        optimizer.optimize(
            frame=wine_frame,
            target_column="target",
            task="classification",
            method="invalid",
        )


def test_invalid_task_is_rejected(
    optimizer,
    wine_frame,
):
    with pytest.raises(ValueError, match="Unsupported ML task"):
        optimizer.optimize(
            frame=wine_frame,
            target_column="target",
            task="clustering",
        )


def test_missing_target_column_is_rejected(optimizer):
    import pandas as pd

    frame = pd.DataFrame({"feature": [1, 2, 3, 4]})

    with pytest.raises(ValueError, match="Target column"):
        optimizer.optimize(
            frame=frame,
            target_column="target",
            task="classification",
        )


def test_invalid_fold_count_is_rejected(
    optimizer,
    wine_frame,
):
    with pytest.raises(ValueError, match="at least 2"):
        optimizer.optimize(
            frame=wine_frame,
            target_column="target",
            task="classification",
            n_splits=1,
        )


def test_invalid_iteration_count_is_rejected(
    optimizer,
    wine_frame,
):
    with pytest.raises(ValueError, match="at least 1"):
        optimizer.optimize(
            frame=wine_frame,
            target_column="target",
            task="classification",
            n_iter=0,
        )

def test_empty_parameter_spaces_are_rejected(
    optimizer,
    wine_frame,
):
    with pytest.raises(ValueError, match="cannot be empty"):
        optimizer.optimize(
            frame=wine_frame,
            target_column="target",
            task="classification",
            parameter_spaces={},
        )


def test_unsupported_model_in_parameter_spaces_is_rejected(
    optimizer,
    wine_frame,
):
    with pytest.raises(ValueError, match="Unsupported models"):
        optimizer.optimize(
            frame=wine_frame,
            target_column="target",
            task="classification",
            parameter_spaces={
                "unsupported_model": {
                    "some_parameter": [1, 2],
                },
            },
        )


def test_empty_candidate_values_are_rejected(
    optimizer,
    wine_frame,
):
    with pytest.raises(ValueError, match="cannot be empty"):
        optimizer.optimize(
            frame=wine_frame,
            target_column="target",
            task="classification",
            parameter_spaces={
                "logistic_regression": {
                    "C": [],
                },
            },
        )