import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.nexus.ml.trainer import MLTrainer
from src.nexus.ml.artifact_manager import ModelArtifactManager


@pytest.fixture
def trained_result():
    rng = np.random.default_rng(42)
    rows = 100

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

    return MLTrainer().train(
        frame=frame,
        target_column="target",
        task="classification",
    ), frame


def test_save_model_artifact(tmp_path, trained_result):
    result, _ = trained_result

    artifact_path = ModelArtifactManager.save(
        result,
        output_dir=tmp_path,
    )

    assert artifact_path.endswith(".joblib")
    assert Path(artifact_path).is_file()


def test_load_saved_artifact(tmp_path, trained_result):
    result, _ = trained_result

    artifact_path = ModelArtifactManager.save(
        result,
        output_dir=tmp_path,
    )

    artifact = ModelArtifactManager.load(artifact_path)

    assert artifact["metadata"]["task"] == "classification"
    assert artifact["metadata"]["target_column"] == "target"
    assert artifact["model"] is not None
    assert artifact["preprocessor"] is not None


def test_loaded_model_can_predict(tmp_path, trained_result):
    result, frame = trained_result

    artifact_path = ModelArtifactManager.save(
        result,
        output_dir=tmp_path,
    )

    artifact = ModelArtifactManager.load(artifact_path)

    sample = frame.drop(columns=["target"]).iloc[:5]
    processed = artifact["preprocessor"].transform(sample)
    predictions = artifact["model"].predict(processed)

    assert len(predictions) == 5


def test_missing_artifact_is_rejected(tmp_path):
    missing_path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):
        ModelArtifactManager.load(missing_path)


def test_incomplete_training_result_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="missing required keys"):
        ModelArtifactManager.save(
            {"task": "classification"},
            output_dir=tmp_path,
        )