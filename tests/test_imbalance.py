
import json

import numpy as np
import pandas as pd
import pytest

from src.nexus.ml.imbalance import ImbalanceHandlingService


@pytest.fixture
def service():
    return ImbalanceHandlingService()


@pytest.fixture
def imbalanced_data():
    X = pd.DataFrame({
        "feature_1": np.arange(110, dtype=float),
        "feature_2": np.arange(110, dtype=float) * 2,
    })

    y = np.array([0] * 100 + [1] * 10)

    return X, y


def test_class_distribution_analysis(service):
    y = np.array([0] * 80 + [1] * 20)

    report = service.analyze_class_distribution(y)

    assert report["total_samples"] == 100
    assert report["number_of_classes"] == 2
    assert report["majority_class"] == 0
    assert report["minority_class"] == 1
    assert report["imbalance_ratio"] == 4.0
    assert report["class_distribution"][0]["percentage"] == 80.0
    assert report["class_distribution"][1]["percentage"] == 20.0


def test_balanced_distribution_detection(service):
    y = np.array([0] * 50 + [1] * 50)

    report = service.detect_imbalance(y)

    assert report["is_imbalanced"] is False
    assert report["severity"] == "balanced"


def test_mild_imbalance_detection(service):
    y = np.array([0] * 60 + [1] * 40)

    report = service.detect_imbalance(y)

    assert report["severity"] == "balanced"


def test_moderate_imbalance_detection(service):
    y = np.array([0] * 80 + [1] * 20)

    report = service.detect_imbalance(y)

    assert report["is_imbalanced"] is True
    assert report["severity"] == "moderate"


def test_severe_imbalance_detection(service):
    y = np.array([0] * 100 + [1] * 5)

    report = service.detect_imbalance(y)

    assert report["severity"] == "severe"


def test_random_oversampling( service, imbalanced_data):
    X, y = imbalanced_data

    X_resampled, y_resampled, report = service.resample(
        X,
        y,
        method="random_over",
    )

    assert len(X_resampled) == 200
    assert len(y_resampled) == 200
    assert report["samples_added"] == 90
    assert report["resampled_distribution"]["imbalance_ratio"] == 1.0
    assert list(X_resampled.columns) == list(X.columns)


def test_random_undersampling(service, imbalanced_data):
    X, y = imbalanced_data

    X_resampled, y_resampled, report = service.resample(
        X,
        y,
        method="random_under",
    )

    assert len(X_resampled) == 20
    assert len(y_resampled) == 20
    assert report["resampled_distribution"]["imbalance_ratio"] == 1.0


def test_smote_resampling(service, imbalanced_data):
    X, y = imbalanced_data

    X_resampled, y_resampled, report = service.resample(
        X,
        y,
        method="smote",
        k_neighbors=5,
    )

    assert len(X_resampled) == 200
    assert len(y_resampled) == 200
    assert report["resampled_distribution"]["imbalance_ratio"] == 1.0


def test_resampling_is_reproducible(service, imbalanced_data):
    X, y = imbalanced_data

    first_X, first_y, _ = service.resample(
        X,
        y,
        method="smote",
        random_state=42,
    )

    second_X, second_y, _ = service.resample(
        X,
        y,
        method="smote",
        random_state=42,
    )

    pd.testing.assert_frame_equal(first_X, second_X)
    np.testing.assert_array_equal(first_y, second_y)


def test_unsupported_method_rejected(service, imbalanced_data):
    X, y = imbalanced_data

    with pytest.raises(ValueError, match="Unsupported resampling method"):
        service.resample(X, y, method="invalid")


def test_invalid_target_dimensions_rejected(service):
    y = np.array([[0, 1], [0, 1]])

    with pytest.raises(ValueError, match="one-dimensional"):
        service.analyze_class_distribution(y)


def test_single_class_target_rejected(service):
    y = np.array([0, 0, 0, 0])

    with pytest.raises(ValueError, match="at least two classes"):
        service.analyze_class_distribution(y)


def test_missing_target_values_rejected(service):
    y = np.array([0, 0, 1, np.nan])

    with pytest.raises(ValueError, match="missing values"):
        service.analyze_class_distribution(y)


def test_mismatched_feature_and_target_rows_rejected(service):
    X = np.array([[1, 2], [3, 4]])
    y = np.array([0, 1, 0])

    with pytest.raises(ValueError, match="same number of rows"):
        service.resample(X, y)


def test_smote_insufficient_minority_samples_rejected(service):
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.array([0, 0, 0, 0, 0, 1])

    with pytest.raises(ValueError, match="SMOTE requires at least"):
        service.resample(X, y, method="smote", k_neighbors=5)


def test_detection_threshold_validation(service):
    y = np.array([0] * 80 + [1] * 20)

    with pytest.raises(ValueError, match="at least 1"):
        service.detect_imbalance(y, threshold=0.5)


def test_report_is_json_serializable(service, imbalanced_data):
    X, y = imbalanced_data

    _, _, report = service.resample(
        X,
        y,
        method="random_over",
    )

    serialized = json.dumps(report)

    assert isinstance(serialized, str)
