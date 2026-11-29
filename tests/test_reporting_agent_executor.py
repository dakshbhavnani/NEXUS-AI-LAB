
import json

import pytest

from src.nexus.agents.reporting import ReportingAgent
from src.nexus.agents.research import ResearchAgent
from src.nexus.orchestrator.engine import OrchestrationEngine
from src.nexus.orchestrator.task_manager import TaskManager
from src.nexus.schemas.agent import AgentName, TaskStatus
from src.nexus.schemas.project import ProjectRequest
from src.nexus.services.agent_executor import AgentExecutor


@pytest.fixture
def execution_environment(tmp_path):
    dataset_path = tmp_path / "reporting_dataset.csv"
    dataset_path.write_text(
        "feature,target\n1,0\n2,1\n3,0\n4,1\n",
        encoding="utf-8",
    )

    project = ProjectRequest(
        project_name="Reporting Agent Integration",
        description="Test reporting agent orchestration.",
        objective="Generate structured workflow reports.",
        problem_type="classification",
        dataset_path=dataset_path,
        target_column="target",
    )

    workflow = OrchestrationEngine().create_workflow(project)
    manager = TaskManager()

    task = manager.create_task(
        workflow=workflow,
        agent=AgentName.REPORTING,
        task_type="generate_report",
        input_data={
            "workflow_results": {
                "research": {
                    "summary": "Research completed."
                },
                "model": {
                    "best_model": "RandomForestClassifier",
                    "accuracy": 0.95,
                },
                "evaluation": {
                    "f1_weighted": 0.94,
                },
            },
        },
    )

    executor = AgentExecutor(manager)
    agent = ReportingAgent(output_directory=tmp_path / "reports")

    return manager, task, executor, agent


def test_reporting_agent_executor_success(execution_environment):
    manager, task, executor, agent = execution_environment

    result = executor.execute(task.task_id, agent)
    execution = manager.get_execution(task.task_id)

    assert result.status == TaskStatus.COMPLETED
    assert result.agent == AgentName.REPORTING

    assert result.output_data["agent_status"] == "reporting_completed"
    assert set(result.output_data["formats"]) == {"json", "markdown"}

    json_path = result.output_data["report_paths"]["json"]
    markdown_path = result.output_data["report_paths"]["markdown"]

    with open(json_path, encoding="utf-8") as file:
        report = json.load(file)

    assert report["workflow_results"]["model"]["accuracy"] == 0.95

    assert "NEXUS Workflow Report" in open(
        markdown_path,
        encoding="utf-8",
    ).read()

    assert task.status == TaskStatus.COMPLETED
    assert execution.status == TaskStatus.COMPLETED
    assert execution.started_at is not None
    assert execution.completed_at is not None
    assert execution.error_message is None


def test_reporting_agent_executor_failure(execution_environment):
    manager, task, executor, agent = execution_environment

    task.input_data = {}

    result = executor.execute(task.task_id, agent)
    execution = manager.get_execution(task.task_id)

    assert result.status == TaskStatus.FAILED
    assert "workflow_results" in result.error_message

    assert task.status == TaskStatus.FAILED
    assert execution.status == TaskStatus.FAILED
    assert execution.started_at is not None
    assert execution.completed_at is not None
    assert execution.error_message is not None


def test_reporting_agent_executor_rejects_wrong_task_type(
    execution_environment,
):
    manager, task, executor, agent = execution_environment

    task.task_type = "evaluate_model"

    with pytest.raises(ValueError, match="Unsupported task type"):
        executor.execute(task.task_id, agent)

    execution = manager.get_execution(task.task_id)

    assert task.status == TaskStatus.FAILED
    assert execution.status == TaskStatus.FAILED
    assert execution.started_at is not None
    assert execution.completed_at is not None
    assert "Unsupported task type" in execution.error_message


def test_reporting_agent_executor_rejects_wrong_agent(
    execution_environment,
):
    manager, task, executor, agent = execution_environment

    with pytest.raises(ValueError, match="Task assigned to reporting"):
        executor.execute(task.task_id, ResearchAgent())

    execution = manager.get_execution(task.task_id)

    assert task.status == TaskStatus.PENDING
    assert execution.status == TaskStatus.PENDING
    assert execution.started_at is None
    assert execution.completed_at is None
