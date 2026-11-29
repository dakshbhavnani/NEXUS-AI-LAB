
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.nexus.agents.model_development import ModelDevelopmentAgent
from src.nexus.ml.workflow import MLWorkflow
from src.nexus.services.dataset_inspector import DatasetInspector


def create_classification_dataset(path, rows=120):
    rng = np.random.default_rng(42)

    feature_a = rng.normal(size=rows)
    feature_b = rng.normal(size=rows)

    target = np.where(
        feature_a + feature_b > 0,
        "positive",
        "negative",
    )

    frame = pd.DataFrame({
        "feature_a": feature_a,
        "feature_b": feature_b,
        "target": target,
    })

    frame.to_csv(path, index=False)

    return frame


def create_agent(tmp_path, workflow=None):
    return ModelDevelopmentAgent(
        inspector=DatasetInspector(
            allowed_root=tmp_path,
        ),
        workflow=workflow or MLWorkflow(),
        output_directory=tmp_path / "models",
    )


def test_model_development_agent_trains_and_saves_artifact(tmp_path):
    dataset_path = tmp_path / "classification.csv"

    create_classification_dataset(dataset_path)

    agent = create_agent(tmp_path)

    result = agent.process({
        "dataset_path": str(dataset_path),
        "target_column": "target",
        "task": "classification",
    })

    assert result["agent_status"] == "model_development_completed"
    assert result["task"] == "classification"
    assert result["target_column"] == "target"

    assert result["dataset_rows"] == 120
    assert result["dataset_columns"] == 3

    assert result["best_model_name"]
    assert result["best_model_metrics"]

    assert result["training_rows"] > 0
    assert result["testing_rows"] > 0

    assert result["explainability"]["feature_count"] > 0
    assert result["advanced_evaluation"]["task"] == "classification"

    assert Path(result["artifact_path"]).is_file()

    assert json.dumps(result)


def test_model_development_agent_supports_resampling(tmp_path):
    dataset_path = tmp_path / "imbalanced.csv"

    rng = np.random.default_rng(42)
    rows = 120

    feature_a = rng.normal(size=rows)
    feature_b = rng.normal(size=rows)

    target = np.array(
        ["majority"] * 100 + ["minority"] * 20
    )

    rng.shuffle(target)

    frame = pd.DataFrame({
        "feature_a": feature_a,
        "feature_b": feature_b,
        "target": target,
    })

    frame.to_csv(dataset_path, index=False)

    agent = create_agent(tmp_path)

    result = agent.process({
        "dataset_path": str(dataset_path),
        "target_column": "target",
        "task": "classification",
        "resampling_method": "random_over",
    })

    assert result["resampling_report"] is not None
    assert result["model_training_rows"] >= result["training_rows"]


def test_model_development_agent_rejects_missing_dataset(tmp_path):
    agent = create_agent(tmp_path)

    with pytest.raises(FileNotFoundError):
        agent.process({
            "dataset_path": str(tmp_path / "missing.csv"),
            "target_column": "target",
            "task": "classification",
        })


def test_model_development_agent_rejects_missing_target(tmp_path):
    dataset_path = tmp_path / "classification.csv"

    create_classification_dataset(dataset_path)

    agent = create_agent(tmp_path)

    with pytest.raises(ValueError, match="Target column"):
        agent.process({
            "dataset_path": str(dataset_path),
            "target_column": "unknown",
            "task": "classification",
        })


def test_model_development_agent_rejects_invalid_task(tmp_path):
    dataset_path = tmp_path / "classification.csv"

    create_classification_dataset(dataset_path)

    agent = create_agent(tmp_path)

    with pytest.raises(ValueError, match="classification or regression"):
        agent.process({
            "dataset_path": str(dataset_path),
            "target_column": "target",
            "task": "clustering",
        })


def test_model_development_agent_rejects_invalid_optimization_flag(
    tmp_path,
):
    dataset_path = tmp_path / "classification.csv"

    create_classification_dataset(dataset_path)

    agent = create_agent(tmp_path)

    with pytest.raises(ValueError, match="optimize must be a boolean"):
        agent.process({
            "dataset_path": str(dataset_path),
            "target_column": "target",
            "task": "classification",
            "optimize": "yes",
        })


def test_model_development_agent_rejects_regression_resampling(tmp_path):
    dataset_path = tmp_path / "regression.csv"

    rng = np.random.default_rng(42)

    frame = pd.DataFrame({
        "feature": rng.normal(size=100),
        "target": rng.normal(size=100),
    })

    frame.to_csv(dataset_path, index=False)

    agent = create_agent(tmp_path)

    with pytest.raises(ValueError, match="classification"):
        agent.process({
            "dataset_path": str(dataset_path),
            "target_column": "target",
            "task": "regression",
            "resampling_method": "random_over",
        })


def test_model_development_agent_rejects_dataset_outside_allowed_root(
    tmp_path,
):
    allowed_directory = tmp_path / "allowed"
    outside_directory = tmp_path / "outside"

    allowed_directory.mkdir()
    outside_directory.mkdir()

    dataset_path = outside_directory / "classification.csv"

    create_classification_dataset(dataset_path)

    agent = ModelDevelopmentAgent(
        inspector=DatasetInspector(
            allowed_root=allowed_directory,
        ),
        output_directory=tmp_path / "models",
    )

    with pytest.raises(ValueError, match="outside the allowed directory"):
        agent.process({
            "dataset_path": str(dataset_path),
            "target_column": "target",
            "task": "classification",
        })
