
import pandas as pd
import pytest

from src.nexus.agents.evaluation import EvaluationAgent
from src.nexus.agents.research import ResearchAgent
from src.nexus.orchestrator.engine import OrchestrationEngine
from src.nexus.orchestrator.task_manager import TaskManager
from src.nexus.schemas.agent import AgentName, TaskStatus
from src.nexus.schemas.project import ProjectRequest
from src.nexus.services.agent_executor import AgentExecutor


@pytest.fixture
def execution_environment(tmp_path):
    dataset_path = tmp_path / "evaluation_dataset.csv"

    pd.DataFrame({
        "feature": [1, 2, 3, 4],
        "target": [0, 1, 0, 1],
    }).to_csv(dataset_path, index=False)

    project = ProjectRequest(
        project_name="Evaluation Agent Integration",
        description="Test evaluation agent orchestration.",
        objective="Evaluate classification predictions.",
        problem_type="classification",
        dataset_path=dataset_path,
        target_column="target",
    )

    workflow = OrchestrationEngine().create_workflow(project)
    manager = TaskManager()

    task = manager.create_task(
        workflow=workflow,
        agent=AgentName.EVALUATION,
        task_type="evaluate_model",
        input_data={
            "task": "classification",
            "y_true": [0, 1, 0, 1],
            "y_pred": [0, 1, 1, 1],
            "class_labels": [0, 1],
        },
    )

    executor = AgentExecutor(manager)
    agent = EvaluationAgent()

    return manager, task, executor, agent


def test_evaluation_agent_executor_success(execution_environment):
    manager, task, executor, agent = execution_environment

    result = executor.execute(task.task_id, agent)
    execution = manager.get_execution(task.task_id)

    assert result.status == TaskStatus.COMPLETED
    assert result.agent == AgentName.EVALUATION

    assert result.output_data["agent_status"] == "evaluation_completed"
    assert result.output_data["task"] == "classification"
    assert result.output_data["evaluation_rows"] == 4

    assert "accuracy" in (
        result.output_data["evaluation_report"]["metrics"]
    )

    assert task.status == TaskStatus.COMPLETED
    assert execution.status == TaskStatus.COMPLETED
    assert execution.started_at is not None
    assert execution.completed_at is not None
    assert execution.error_message is None


def test_evaluation_agent_executor_failure(execution_environment):
    manager, task, executor, agent = execution_environment

    task.input_data = {
        "task": "classification",
        "y_true": [0, 1, 0, 1],
    }

    result = executor.execute(task.task_id, agent)
    execution = manager.get_execution(task.task_id)

    assert result.status == TaskStatus.FAILED
    assert "y_true and y_pred" in result.error_message

    assert task.status == TaskStatus.FAILED
    assert execution.status == TaskStatus.FAILED
    assert execution.started_at is not None
    assert execution.completed_at is not None
    assert execution.error_message is not None


def test_evaluation_agent_executor_rejects_wrong_task_type(
    execution_environment,
):
    manager, task, executor, agent = execution_environment

    task.task_type = "prepare_dataset"

    with pytest.raises(ValueError, match="Unsupported task type"):
        executor.execute(task.task_id, agent)

    execution = manager.get_execution(task.task_id)

    assert task.status == TaskStatus.FAILED
    assert execution.status == TaskStatus.FAILED
    assert execution.started_at is not None
    assert execution.completed_at is not None
    assert "Unsupported task type" in execution.error_message


def test_evaluation_agent_executor_rejects_wrong_agent(
    execution_environment,
):
    manager, task, executor, agent = execution_environment

    with pytest.raises(ValueError, match="Task assigned to evaluation"):
        executor.execute(task.task_id, ResearchAgent())

    execution = manager.get_execution(task.task_id)

    assert task.status == TaskStatus.PENDING
    assert execution.status == TaskStatus.PENDING
    assert execution.started_at is None
    assert execution.completed_at is None
