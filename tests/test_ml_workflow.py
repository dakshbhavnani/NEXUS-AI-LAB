import numpy as np
import pandas as pd
from pathlib import Path

from src.nexus.ml.workflow import MLWorkflow
from src.nexus.ml.artifact_manager import ModelArtifactManager


def test_complete_classification_workflow(tmp_path):
    rng = np.random.default_rng(42)
    rows = 120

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

    workflow = MLWorkflow()

    result = workflow.run(
        frame=frame,
        target_column="target",
        task="classification",
        artifact_dir=tmp_path,
    )

    assert result["best_model"] is not None
    assert result["best_model_name"] in result["results"]
    assert Path(result["artifact_path"]).is_file()

    artifact = ModelArtifactManager.load(result["artifact_path"])

    assert artifact["metadata"]["target_column"] == "target"
    assert artifact["metadata"]["task"] == "classification"
    explanation = result["explainability"]

    assert explanation["task"] == "classification"
    assert explanation["feature_count"] > 0
    assert explanation["permutation_importance"]


def test_workflow_returns_model_metrics(tmp_path):
    rng = np.random.default_rng(42)
    rows = 100

    feature = rng.normal(size=rows)
    target = 3 * feature + rng.normal(scale=0.2, size=rows)

    frame = pd.DataFrame({
        "feature": feature,
        "target": target,
    })

    result = MLWorkflow().run(
        frame=frame,
        target_column="target",
        task="regression",
        artifact_dir=tmp_path,
    )

    metrics = result["results"][result["best_model_name"]]["metrics"]

    assert "mae" in metrics
    assert "rmse" in metrics
    assert "artifact_path" in result
    explanation = result["explainability"]

    assert explanation["task"] == "regression"
    assert explanation["feature_count"] > 0
    assert explanation["permutation_importance"]
