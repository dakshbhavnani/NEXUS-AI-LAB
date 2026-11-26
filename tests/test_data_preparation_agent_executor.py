
import pandas as pd
import pytest

from src.nexus.agents.data_preparation import DataPreparationAgent
from src.nexus.orchestrator.engine import OrchestrationEngine
from src.nexus.orchestrator.task_manager import TaskManager
from src.nexus.schemas.agent import AgentName, TaskStatus
from src.nexus.schemas.project import ProjectRequest
from src.nexus.services.agent_executor import AgentExecutor
from src.nexus.services.dataset_inspector import DatasetInspector


@pytest.fixture
def execution_environment(tmp_path):
    """Create a complete data preparation execution environment."""

    # Create a small local dataset.
    frame = pd.DataFrame({
        "age": [22, 25, 30, 35, 40],
        "salary": [25000, 35000, None, 45000, 60000],
        "department": ["IT", "HR", "IT", "Finance", None],
        "target": [0, 1, 0, 1, 1],
    })

    dataset_path = tmp_path / "employees.csv"
    frame.to_csv(dataset_path, index=False)

    # Define the project.
    project = ProjectRequest(
        project_name="Employee Attrition Prediction",
        description=(
            "Predict employee attrition using employee information."
        ),
        objective=(
            "Prepare employee records for attrition prediction."
        ),
        problem_type="classification",
        dataset_path=dataset_path,
        target_column="target",
    )

    # Create the workflow and task manager.
    engine = OrchestrationEngine()
    workflow = engine.create_workflow(project)

    manager = TaskManager()

    task = manager.create_task(
        workflow=workflow,
        agent=AgentName.DATA_PREPARATION,
        task_type="prepare_dataset",
        input_data={
            "project": project.model_dump(mode="json")
        },
    )

    # Create the executor.
    executor = AgentExecutor(manager)

    # Inject a test-specific dataset security boundary.
    agent = DataPreparationAgent(
        inspector=DatasetInspector(
            allowed_root=tmp_path,
        ),
        output_directory=tmp_path / "processed",
    )

    return manager, task, executor, agent, dataset_path


def test_data_preparation_executor_success(
    execution_environment,
):
    manager, task, executor, agent, dataset_path = (
        execution_environment
    )

    result = executor.execute(task.task_id, agent)

    execution = manager.get_execution(task.task_id)

    assert result.status == TaskStatus.COMPLETED

    assert result.agent == AgentName.DATA_PREPARATION

    assert result.output_data["agent_status"] == (
        "data_preparation_completed"
    )

    assert result.output_data["project_name"] == (
        "Employee Attrition Prediction"
    )

    prepared_path = result.output_data["prepared_dataset"]

    assert prepared_path is not None
    assert pd.io.common.file_exists(prepared_path)

    assert task.status == TaskStatus.COMPLETED
    assert execution.status == TaskStatus.COMPLETED

    assert execution.started_at is not None
    assert execution.completed_at is not None
    assert execution.error_message is None

    assert dataset_path.exists()


def test_data_preparation_executor_failure(
    execution_environment,
):
    manager, task, executor, agent, _ = (
        execution_environment
    )

    # Deliberately provide invalid project information.
    task.input_data = {
        "project": {
            "project_name": "Invalid Project",
        }
    }

    result = executor.execute(task.task_id, agent)

    execution = manager.get_execution(task.task_id)

    assert result.status == TaskStatus.FAILED

    assert result.error_message is not None
    assert "Invalid project information" in result.error_message

    assert task.status == TaskStatus.FAILED
    assert execution.status == TaskStatus.FAILED

    assert execution.started_at is not None
    assert execution.completed_at is not None

    assert execution.error_message is not None


def test_data_preparation_executor_rejects_wrong_task_type(
    execution_environment,
):
    manager, task, executor, agent, _ = (
        execution_environment
    )

    task.task_type = "discover_datasets"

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


def test_data_preparation_executor_rejects_wrong_agent(
    execution_environment,
):
    from src.nexus.agents.research import ResearchAgent

    manager, task, executor, agent, _ = (
        execution_environment
    )

    with pytest.raises(
        ValueError,
        match="Task assigned to data_preparation",
    ):
        executor.execute(task.task_id, ResearchAgent())

    execution = manager.get_execution(task.task_id)

    # Assignment validation occurs before execution begins.
    assert task.status == TaskStatus.PENDING
    assert execution.status == TaskStatus.PENDING

    assert execution.started_at is None
    assert execution.completed_at is None
