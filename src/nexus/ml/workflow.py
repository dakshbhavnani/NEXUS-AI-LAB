
from pathlib import Path

from src.nexus.ml.trainer import MLTrainer
from src.nexus.ml.artifact_manager import ModelArtifactManager
from src.nexus.ml.hyperparameter_optimizer import HyperparameterOptimizer


class MLWorkflow:
    """Orchestrate model training, optimization, and artifact saving."""

    def __init__(
        self,
        trainer=None,
        optimizer=None,
    ):
        self.trainer = trainer or MLTrainer()
        self.optimizer = optimizer or HyperparameterOptimizer()

    def run(
        self,
        frame,
        target_column: str,
        task: str,
        artifact_dir: str | Path = "artifacts/models",
        test_size: float = 0.2,
        random_state: int = 42,
        resampling_method: str | None = None,
        resampling_strategy="auto",
        smote_k_neighbors: int = 5,
        optimize: bool = False,
        optimization_method: str = "randomized",
        optimization_splits: int = 5,
        optimization_iterations: int = 20,
    ) -> dict:
        training_result = self.trainer.train(
            frame=frame,
            target_column=target_column,
            task=task,
            test_size=test_size,
            random_state=random_state,
            resampling_method=resampling_method,
            resampling_strategy=resampling_strategy,
            smote_k_neighbors=smote_k_neighbors,
        )

        artifact_path = ModelArtifactManager.save(
            training_result=training_result,
            output_dir=artifact_dir,
        )

        optimization_result = None

        if optimize:
            optimization_result = self.optimizer.optimize(
                frame=frame,
                target_column=target_column,
                task=task,
                method=optimization_method,
                n_splits=optimization_splits,
                n_iter=optimization_iterations,
                random_state=random_state,
            )

        return {
            **training_result,
            "artifact_path": artifact_path,
            "optimization": optimization_result,
        }
