from pathlib import Path

from src.nexus.ml.trainer import MLTrainer
from src.nexus.ml.artifact_manager import ModelArtifactManager


class MLWorkflow:
    """Orchestrate model training, comparison, and artifact saving."""

    def __init__(self):
        self.trainer = MLTrainer()

    def run(
        self,
        frame,
        target_column: str,
        task: str,
        artifact_dir: str | Path = "artifacts/models",
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> dict:
        training_result = self.trainer.train(
            frame=frame,
            target_column=target_column,
            task=task,
            test_size=test_size,
            random_state=random_state,
        )

        artifact_path = ModelArtifactManager.save(
            training_result=training_result,
            output_dir=artifact_dir,
        )

        return {
            **training_result,
            "artifact_path": artifact_path,
        }