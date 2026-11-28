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
    evaluation = result["advanced_evaluation"]

    assert evaluation["task"] == "classification"
    assert evaluation["metrics"]["balanced_accuracy"] >= 0
    assert evaluation["confusion_matrix"]["values"]

    probability_metrics = evaluation["probability_metrics"]

    assert probability_metrics["status"] == "available"
    assert "roc_auc" in probability_metrics["metrics"]
    assert "average_precision" in probability_metrics["metrics"]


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
    evaluation = result["advanced_evaluation"]

    assert evaluation["task"] == "regression"
    assert "explained_variance" in evaluation["metrics"]
    assert "residual_diagnostics" in evaluation

    assert "generalization_diagnostics" in result

    generalization = result["generalization_diagnostics"]

    assert generalization["task"] == "regression"

    assert "mae" in generalization["metrics"]
    assert "rmse" in generalization["metrics"]
    assert "r2_score" in generalization["metrics"]

    assert generalization["training_rows"] > 0
    assert generalization["test_rows"] > 0