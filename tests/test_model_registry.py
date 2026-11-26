
import pytest

from src.nexus.ml.model_registry import ModelRegistry


def test_classification_models():
    models = ModelRegistry.get_models("classification")

    assert len(models) == 3
    assert "logistic_regression" in models
    assert "decision_tree" in models
    assert "random_forest" in models


def test_regression_models():
    models = ModelRegistry.get_models("regression")

    assert len(models) == 3
    assert "linear_regression" in models
    assert "decision_tree" in models
    assert "random_forest" in models


def test_unsupported_task():
    with pytest.raises(ValueError, match="Unsupported ML task"):
        ModelRegistry.get_models("clustering")


def test_model_instances_are_independent():
    first = ModelRegistry.get_models("classification")
    second = ModelRegistry.get_models("classification")

    assert first["random_forest"] is not second["random_forest"]
