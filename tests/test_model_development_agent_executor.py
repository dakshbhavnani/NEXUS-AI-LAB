
import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from src.nexus.agents.model_development import ModelDevelopmentAgent
from src.nexus.agents.research import ResearchAgent
from src.nexus.orchestrator.engine import OrchestrationEngine
from src.nexus.orchestrator.task_manager import TaskManager
from src.nexus.schemas.agent import AgentName, TaskStatus
from src.nexus.schemas.project import ProjectRequest
from src.nexus.services.agent_executor import AgentExecutor
from src.nexus.services.dataset_inspector import DatasetInspector


@pytest.fixture
def execution_environment(tmp_path):
    """Create a complete model-development execution environment."""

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

    dataset_path = tmp_path / "classification.csv"
    frame.to_csv(dataset_path, index=False)

    project = ProjectRequest(
        project_name="Classification Model Development",
        description=(
            "Develop a supervised machine learning classification model."
        ),
        objective="Train and evaluate a reliable classification model.",
        problem_type="classification",
        dataset_path=dataset_path,
        target_column="target",
    )

    engine = OrchestrationEngine()
    workflow = engine.create_workflow(project)

    manager = TaskManager()

    task = manager.create_task(
        workflow=workflow,
        agent=AgentName.MODEL_DEVELOPMENT,
        task_type="develop_model",
        input_data={
            "dataset_path": str(dataset_path),
            "target_column": "target",
            "task": "classification",
        },
    )

    executor = AgentExecutor(manager)

    agent = ModelDevelopmentAgent(
        inspector=DatasetInspector(
            allowed_root=tmp_path,
        ),
        output_directory=tmp_path / "models",
    )

    return manager, task, executor, agent, dataset_path


def test_model_development_executor_success(
    execution_environment,
):
    manager, task, executor, agent, dataset_path = (
        execution_environment
    )

    result = executor.execute(task.task_id, agent)

    execution = manager.get_execution(task.task_id)

    assert result.status == TaskStatus.COMPLETED
    assert result.agent == AgentName.MODEL_DEVELOPMENT

    assert result.output_data["agent_status"] == (
        "model_development_completed"
    )

    assert result.output_data["task"] == "classification"
    assert result.output_data["target_column"] == "target"

    artifact_path = result.output_data["artifact_path"]

    assert Path(artifact_path).is_file()
    assert dataset_path.exists()

    assert task.status == TaskStatus.COMPLETED
    assert execution.status == TaskStatus.COMPLETED

    assert execution.started_at is not None
    assert execution.completed_at is not None
    assert execution.error_message is None


def test_model_development_executor_failure(
    execution_environment,
):
    manager, task, executor, agent, _ = (
        execution_environment
    )

    task.input_data = {
        "dataset_path": task.input_data["dataset_path"],
        "target_column": "missing_target",
        "task": "classification",
    }

    result = executor.execute(task.task_id, agent)

    execution = manager.get_execution(task.task_id)

    assert result.status == TaskStatus.FAILED

    assert result.error_message is not None
    assert "missing_target" in result.error_message

    assert task.status == TaskStatus.FAILED
    assert execution.status == TaskStatus.FAILED

    assert execution.started_at is not None
    assert execution.completed_at is not None
    assert execution.error_message is not None


def test_model_development_executor_rejects_wrong_task_type(
    execution_environment,
):
    manager, task, executor, agent, _ = (
        execution_environment
    )

    task.task_type = "prepare_dataset"

    with pytest.raises(
        ValueError,
        match="Unsupported task type",
    ):
        executor.execute(task.task_id, agent)

    execution = manager.get_execution(task.task_id)

    assert task.status == TaskStatus.FAILED
    assert execution.status == TaskStatus.FAILED

    assert execution.started_at is not None
    assert execution.completed_at is not None

    assert "Unsupported task type" in execution.error_message


def test_model_development_executor_rejects_wrong_agent(
    execution_environment,
):
    manager, task, executor, _, _ = (
        execution_environment
    )

    with pytest.raises(
        ValueError,
        match="Task assigned to model_development",
    ):
        executor.execute(task.task_id, ResearchAgent())

    execution = manager.get_execution(task.task_id)

    assert task.status == TaskStatus.PENDING
    assert execution.status == TaskStatus.PENDING

    assert execution.started_at is None
    assert execution.completed_at is None
