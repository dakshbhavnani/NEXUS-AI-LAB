
import numpy as np
import pytest

from src.nexus.agents.evaluation import EvaluationAgent


@pytest.fixture
def agent():
    return EvaluationAgent()


def test_classification_evaluation(agent):
    result = agent.process({
        "task": "classification",
        "y_true": ["yes", "no", "yes", "no"],
        "y_pred": ["yes", "no", "no", "no"],
        "class_labels": ["no", "yes"],
        "y_proba": [
            [0.1, 0.9],
            [0.8, 0.2],
            [0.6, 0.4],
            [0.9, 0.1],
        ],
    })

    assert result["agent_status"] == "evaluation_completed"
    assert result["task"] == "classification"
    assert result["evaluation_rows"] == 4
    assert "accuracy" in result["evaluation_report"]["metrics"]
    assert result["evaluation_report"]["probability_metrics"]["status"] == "available"


def test_regression_evaluation(agent):
    result = agent.process({
        "task": "regression",
        "y_true": [10.0, 20.0, 30.0],
        "y_pred": [12.0, 18.0, 29.0],
    })

    assert result["agent_status"] == "evaluation_completed"
    assert result["task"] == "regression"
    assert "rmse" in result["evaluation_report"]["metrics"]
    assert "residual_diagnostics" in result["evaluation_report"]


def test_classification_generalization(agent):
    result = agent.process({
        "task": "classification",
        "y_true": ["yes", "no", "yes", "no"],
        "y_pred": ["yes", "no", "no", "no"],
        "class_labels": ["no", "yes"],
        "train_y_true": ["yes", "no", "yes", "no"],
        "train_y_pred": ["yes", "no", "yes", "no"],
    })

    assert result["generalization_report"] is not None
    assert "f1_weighted" in (
        result["generalization_report"]["metrics"]
    )


def test_regression_generalization(agent):
    result = agent.process({
        "task": "regression",
        "y_true": [10.0, 20.0, 30.0],
        "y_pred": [12.0, 18.0, 29.0],
        "train_y_true": [10.0, 20.0, 30.0],
        "train_y_pred": [10.5, 19.5, 30.5],
    })

    assert result["generalization_report"] is not None
    assert "rmse" in result["generalization_report"]["metrics"]


def test_missing_targets_rejected(agent):
    with pytest.raises(ValueError, match="y_true and y_pred"):
        agent.process({
            "task": "classification",
            "y_true": [1, 0],
        })


def test_invalid_task_rejected(agent):
    with pytest.raises(ValueError, match="Task must be"):
        agent.process({
            "task": "clustering",
            "y_true": [1, 0],
            "y_pred": [1, 0],
        })


def test_incomplete_generalization_inputs_rejected(agent):
    with pytest.raises(ValueError, match="Both train_y_true"):
        agent.process({
            "task": "regression",
            "y_true": [1.0, 2.0],
            "y_pred": [1.1, 2.1],
            "train_y_true": [1.0, 2.0],
        })


def test_invalid_probability_data_rejected(agent):
    with pytest.raises(ValueError, match="sum to approximately 1"):
        agent.process({
            "task": "classification",
            "y_true": [0, 1],
            "y_pred": [0, 1],
            "class_labels": [0, 1],
            "y_proba": [
                [0.2, 0.2],
                [0.3, 0.3],
            ],
        })
