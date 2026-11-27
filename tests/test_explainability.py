import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import load_diabetes, load_wine
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from src.nexus.ml.explainability import ExplainabilityService


@pytest.fixture
def service():
    return ExplainabilityService()


@pytest.fixture
def classification_data():
    dataset = load_wine(as_frame=True)

    features = pd.DataFrame(
        StandardScaler().fit_transform(dataset.data),
        columns=dataset.data.columns,
        index=dataset.data.index,
    )
    target = dataset.target

    model = LogisticRegression(
        max_iter=2000,
        random_state=42,
    )
    model.fit(features, target)

    return model, features, target


@pytest.fixture
def regression_data():
    dataset = load_diabetes(as_frame=True)

    features = dataset.data
    target = dataset.target

    model = LinearRegression()
    model.fit(features, target)

    return model, features, target


def test_classification_explainability(
    service,
    classification_data,
):
    model, features, target = classification_data

    result = service.analyze(
        model=model,
        features=features,
        target=target,
        task="classification",
        n_repeats=3,
    )

    assert result["task"] == "classification"
    assert result["scoring_metric"] == "weighted_f1"
    assert result["feature_count"] == features.shape[1]
    assert result["native_importance"]["type"] == "absolute_coefficients"
    assert len(result["permutation_importance"]) == features.shape[1]


def test_regression_explainability(
    service,
    regression_data,
):
    model, features, target = regression_data

    result = service.analyze(
        model=model,
        features=features,
        target=target,
        task="regression",
        n_repeats=3,
    )

    assert result["task"] == "regression"
    assert result["scoring_metric"] == "r2"
    assert result["native_importance"]["type"] == "absolute_coefficients"
    assert len(result["permutation_importance"]) == features.shape[1]


def test_tree_model_native_importance(service):
    dataset = load_wine(as_frame=True)

    model = RandomForestClassifier(
        n_estimators=20,
        random_state=42,
    )
    model.fit(dataset.data, dataset.target)

    result = service.analyze(
        model=model,
        features=dataset.data,
        target=dataset.target,
        task="classification",
        n_repeats=2,
    )

    assert (
        result["native_importance"]["type"]
        == "feature_importances"
    )


def test_importance_is_ranked(service, regression_data):
    model, features, target = regression_data

    result = service.analyze(
        model=model,
        features=features,
        target=target,
        task="regression",
        n_repeats=3,
    )

    rankings = result["permutation_importance"]

    assert rankings[0]["rank"] == 1

    values = [
        item["importance_mean"]
        for item in rankings
    ]

    assert values == sorted(values, reverse=True)


def test_missing_model_is_rejected(service, regression_data):
    _, features, target = regression_data

    with pytest.raises(ValueError, match="fitted model"):
        service.analyze(
            model=None,
            features=features,
            target=target,
            task="regression",
        )


def test_unsupported_task_is_rejected(service, regression_data):
    model, features, target = regression_data

    with pytest.raises(ValueError, match="Unsupported ML task"):
        service.analyze(
            model=model,
            features=features,
            target=target,
            task="clustering",
        )


def test_non_dataframe_features_are_rejected(service):
    with pytest.raises(TypeError, match="pandas DataFrame"):
        service.analyze(
            model=None,
            features=np.array([[1, 2], [3, 4]]),
            target=[0, 1],
            task="classification",
        )


def test_mismatched_target_length_is_rejected(
    service,
    regression_data,
):
    model, features, target = regression_data

    with pytest.raises(ValueError, match="lengths must match"):
        service.analyze(
            model=model,
            features=features,
            target=target.iloc[:-1],
            task="regression",
        )


def test_invalid_repeat_count_is_rejected(
    service,
    regression_data,
):
    model, features, target = regression_data

    with pytest.raises(ValueError, match="at least 1"):
        service.analyze(
            model=model,
            features=features,
            target=target,
            task="regression",
            n_repeats=0,
        )


def test_unfitted_model_is_rejected(service, regression_data):
    _, features, target = regression_data

    model = LinearRegression()

    with pytest.raises(Exception):
        service.analyze(
            model=model,
            features=features,
            target=target,
            task="regression",
        )


def test_classification_single_class_is_rejected(
    service,
    classification_data,
):
    model, features, _ = classification_data

    target = np.zeros(len(features))

    with pytest.raises(ValueError, match="two target classes"):
        service.analyze(
            model=model,
            features=features,
            target=target,
            task="classification",
        )