
import numpy as np
import pandas as pd
import pytest

from sklearn.model_selection import StratifiedKFold

from src.nexus.ml.cross_validator import CrossValidator
from src.nexus.schemas.preparation import (
    PreparationConfig,
    ScalingStrategy,
)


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

    target = (
        5 * feature_a
        + 2 * feature_b
        + rng.normal(scale=0.2, size=rows)
    )

    return pd.DataFrame({
        "feature_a": feature_a,
        "feature_b": feature_b,
        "target": target,
    })


def test_classification_cross_validation(classification_data):
    validator = CrossValidator()

    result = validator.evaluate(
        frame=classification_data,
        target_column="target",
        task="classification",
        n_splits=5,
    )

    assert result["task"] == "classification"
    assert result["target_column"] == "target"
    assert result["n_splits"] == 5
    assert result["scoring_metric"] == "f1_score"
    assert result["best_model_name"] in result["results"]
    assert len(result["folds"]) == 5

    for model_result in result["results"].values():
        assert len(model_result["fold_metrics"]) == 5
        assert 0 <= model_result["mean_metrics"]["accuracy"] <= 1
        assert 0 <= model_result["mean_metrics"]["f1_score"] <= 1
        assert model_result["std_metrics"]["f1_score"] >= 0


def test_regression_cross_validation(regression_data):
    validator = CrossValidator()

    result = validator.evaluate(
        frame=regression_data,
        target_column="target",
        task="regression",
        n_splits=5,
    )

    assert result["task"] == "regression"
    assert result["scoring_metric"] == "r2_score"
    assert result["best_model_name"] in result["results"]
    assert len(result["folds"]) == 5

    for model_result in result["results"].values():
        metrics = model_result["mean_metrics"]

        assert metrics["mae"] >= 0
        assert metrics["mse"] >= 0
        assert metrics["rmse"] >= 0
        assert np.isfinite(metrics["r2_score"])
        assert model_result["std_metrics"]["rmse"] >= 0


def test_missing_target_column_is_rejected(classification_data):
    with pytest.raises(ValueError, match="Target column"):
        CrossValidator().evaluate(
            classification_data,
            "missing_target",
            "classification",
        )


def test_unsupported_task_is_rejected(classification_data):
    with pytest.raises(ValueError, match="Unsupported ML task"):
        CrossValidator().evaluate(
            classification_data,
            "target",
            "clustering",
        )


@pytest.mark.parametrize("n_splits", [0, 1, -1])
def test_invalid_number_of_splits_is_rejected(
    classification_data,
    n_splits,
):
    with pytest.raises(ValueError, match="at least 2"):
        CrossValidator().evaluate(
            classification_data,
            "target",
            "classification",
            n_splits=n_splits,
        )


@pytest.mark.parametrize("n_splits", [2.5, "5", True])
def test_non_integer_number_of_splits_is_rejected(
    classification_data,
    n_splits,
):
    with pytest.raises(TypeError, match="must be an integer"):
        CrossValidator().evaluate(
            classification_data,
            "target",
            "classification",
            n_splits=n_splits,
        )


def test_insufficient_class_samples_are_rejected():
    frame = pd.DataFrame({
        "feature": range(12),
        "target": ["A"] * 10 + ["B"] * 2,
    })

    with pytest.raises(ValueError, match="(?i)each target class"):
        CrossValidator().evaluate(
            frame,
            "target",
            "classification",
            n_splits=3,
        )


def test_single_class_is_rejected():
    frame = pd.DataFrame({
        "feature": range(12),
        "target": ["A"] * 12,
    })

    with pytest.raises(ValueError, match="at least two target classes"):
        CrossValidator().evaluate(
            frame,
            "target",
            "classification",
            n_splits=3,
        )


def test_non_numeric_regression_target_is_rejected():
    frame = pd.DataFrame({
        "feature": range(12),
        "target": ["invalid"] * 12,
    })

    with pytest.raises(ValueError, match="must be numeric"):
        CrossValidator().evaluate(
            frame,
            "target",
            "regression",
            n_splits=3,
        )


def test_infinite_regression_target_is_rejected():
    frame = pd.DataFrame({
        "feature": range(12),
        "target": [float(i) for i in range(11)] + [np.inf],
    })

    with pytest.raises(ValueError, match="infinite"):
        CrossValidator().evaluate(
            frame,
            "target",
            "regression",
            n_splits=3,
        )


def test_missing_target_rows_are_removed(classification_data):
    frame = classification_data.copy()
    frame.loc[0, "target"] = None

    result = CrossValidator().evaluate(
        frame,
        "target",
        "classification",
        n_splits=5,
    )

    assert sum(
        fold["training_rows"] + fold["validation_rows"]
        for fold in result["folds"]
    ) > 0


def test_preprocessing_is_fitted_only_on_training_folds(
    classification_data,
    monkeypatch,
):
    import src.nexus.ml.cross_validator as cross_validator_module

    original_preprocessor = cross_validator_module.DatasetPreprocessor

    fit_indices = []
    transform_indices = []

    class RecordingPreprocessor:
        def __init__(self, config=None):
            self.inner = original_preprocessor(config=config)

        def fit(self, frame):
            fit_indices.append(set(frame.index))
            self.inner.fit(frame)
            return self

        def transform(self, frame):
            transform_indices.append(set(frame.index))
            return self.inner.transform(frame)

    monkeypatch.setattr(
        cross_validator_module,
        "DatasetPreprocessor",
        RecordingPreprocessor,
    )

    n_splits = 3

    CrossValidator().evaluate(
        classification_data,
        "target",
        "classification",
        n_splits=n_splits,
        random_state=42,
    )

    data = classification_data.reset_index(drop=True)
    X = data.drop(columns=["target"])
    y = data["target"]

    expected_splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42,
    )

    expected_folds = list(expected_splitter.split(X, y))

    assert len(fit_indices) == n_splits
    assert len(transform_indices) == n_splits * 2

    for fold_number, (train_indices, validation_indices) in enumerate(
        expected_folds
    ):
        expected_train = set(train_indices)
        expected_validation = set(validation_indices)

        assert fit_indices[fold_number] == expected_train

        train_transform = transform_indices[fold_number * 2]
        validation_transform = transform_indices[fold_number * 2 + 1]

        assert train_transform == expected_train
        assert validation_transform == expected_validation

        assert fit_indices[fold_number].isdisjoint(
            expected_validation
        )


def test_preparation_configuration_is_supported(classification_data):
    config = PreparationConfig(
        scaling_strategy=ScalingStrategy.MINMAX,
    )

    result = CrossValidator().evaluate(
        classification_data,
        "target",
        "classification",
        n_splits=3,
        preparation_config=config,
    )

    assert result["best_model_name"] in result["results"]

    # Evaluation must not modify the caller's configuration.
    assert config.target_column is None
    assert config.scaling_strategy == ScalingStrategy.MINMAX



def test_classification_cv_without_resampling_reports_original_counts(
    classification_data,
):
    result = CrossValidator().evaluate(
        classification_data,
        "target",
        "classification",
        n_splits=5,
    )

    assert len(result["folds"]) == 5

    for fold in result["folds"]:
        assert fold["training_rows"] == 96
        assert fold["resampled_training_rows"] == 96
        assert fold["validation_rows"] == 24
        assert fold["resampling_report"] is None


@pytest.mark.parametrize(
    "resampling_method",
    ["random_over", "random_under", "smote"],
)
def test_classification_cv_with_resampling_preserves_validation_data(
    classification_data,
    resampling_method,
    monkeypatch,
):
    import src.nexus.ml.imbalance as imbalance_module

    original_resample = imbalance_module.ImbalanceHandlingService.resample
    resampled_inputs = []

    def recording_resample(self, X, y, **kwargs):
        resampled_inputs.append({
            "X_indices": set(X.index),
            "y_indices": set(y.index),
        })
        return original_resample(self, X, y, **kwargs)

    monkeypatch.setattr(
        imbalance_module.ImbalanceHandlingService,
        "resample",
        recording_resample,
    )

    n_splits = 5
    random_state = 42

    result = CrossValidator().evaluate(
        classification_data,
        "target",
        "classification",
        n_splits=n_splits,
        random_state=random_state,
        resampling_method=resampling_method,
    )

    data = classification_data.reset_index(drop=True)
    X = data.drop(columns=["target"])
    y = data["target"]

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    expected_folds = list(splitter.split(X, y))

    assert len(resampled_inputs) == n_splits
    assert len(result["folds"]) == n_splits

    for fold_number, (train_indices, validation_indices) in enumerate(
        expected_folds
    ):
        expected_train = set(train_indices)
        expected_validation = set(validation_indices)

        recorded = resampled_inputs[fold_number]
        fold_report = result["folds"][fold_number]

        # Only training-fold rows may enter the resampling service.
        assert recorded["X_indices"] == expected_train
        assert recorded["y_indices"] == expected_train
        assert recorded["X_indices"].isdisjoint(expected_validation)

        # Validation data must retain its original size.
        assert fold_report["training_rows"] == len(expected_train)
        assert fold_report["validation_rows"] == len(expected_validation)
        assert fold_report["resampled_training_rows"] > 0
        assert fold_report["resampling_report"] is not None


def test_cross_validation_rejects_resampling_for_regression(
    regression_data,
):
    with pytest.raises(ValueError, match="only for classification"):
        CrossValidator().evaluate(
            regression_data,
            "target",
            "regression",
            n_splits=5,
            resampling_method="random_over",
        )


def test_cross_validation_rejects_unsupported_resampling_method(
    classification_data,
):
    with pytest.raises(ValueError, match="Unsupported resampling method"):
        CrossValidator().evaluate(
            classification_data,
            "target",
            "classification",
            n_splits=5,
            resampling_method="invalid_method",
        )
