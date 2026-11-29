
import numpy as np
import pandas as pd
import pytest

from src.nexus.agents.research import ResearchAgent
from src.nexus.agents.data_preparation import DataPreparationAgent
from src.nexus.agents.model_development import ModelDevelopmentAgent
from src.nexus.agents.evaluation import EvaluationAgent
from src.nexus.agents.reporting import ReportingAgent

from src.nexus.orchestrator.engine import OrchestrationEngine
from src.nexus.orchestrator.models import WorkflowStatus
from src.nexus.schemas.agent import AgentName, TaskStatus
from src.nexus.schemas.project import ProjectRequest, ProblemType
from src.nexus.services.dataset_inspector import DatasetInspector


class FakeAgent:
    def __init__(self, agent_name, output):
        self.agent_name = agent_name
        self.supported_task_types = (
            "research_project",
            "discover_datasets",
            "prepare_dataset",
            "develop_model",
            "evaluate_model",
            "generate_report",
        )
        self.output = output

    def execute(self, task):
        from src.nexus.schemas.agent import AgentResult

        return AgentResult(
            task_id=task.task_id,
            agent=self.agent_name,
            status=TaskStatus.COMPLETED,
            output_data=self.output,
        )


def make_project(dataset_path=None):
    return ProjectRequest(
        project_name="Workflow Test",
        description="Testing the complete NEXUS workflow.",
        objective="Validate workflow orchestration and agent handoffs.",
        problem_type=ProblemType.CLASSIFICATION,
        dataset_path=dataset_path,
        target_column="target" if dataset_path else None,
    )


def test_workflow_runner_rejects_project_id_mismatch():
    engine = OrchestrationEngine()
    project = make_project()
    workflow = engine.create_workflow(project)

    other_project = make_project()

    with pytest.raises(ValueError, match="Project ID"):
        engine.run_workflow(workflow, other_project)


def test_workflow_runner_rejects_non_created_workflow():
    engine = OrchestrationEngine()
    project = make_project()
    workflow = engine.create_workflow(project)

    workflow.status = WorkflowStatus.COMPLETED

    with pytest.raises(ValueError, match="newly created"):
        engine.run_workflow(workflow, project)


def test_workflow_runner_fails_cleanly_without_local_dataset():
    engine = OrchestrationEngine()
    project = make_project()
    workflow = engine.create_workflow(project)

    agents = {
        AgentName.RESEARCH: FakeAgent(
            AgentName.RESEARCH,
            {"problem_type": "classification"},
        ),
        AgentName.DATASET_DISCOVERY: FakeAgent(
            AgentName.DATASET_DISCOVERY,
            {"candidates": []},
        ),
    }

    with pytest.raises(ValueError, match="no dataset was downloaded"):
        engine.run_workflow(workflow, project, agents=agents)

    assert workflow.status == WorkflowStatus.FAILED
    assert workflow.completed_at is not None

    tasks = engine.get_workflow_tasks(workflow)

    assert tasks[0].status == TaskStatus.COMPLETED
    assert tasks[1].status == TaskStatus.COMPLETED

    assert all(
        task.status == TaskStatus.CANCELLED
        for task in tasks[2:]
    )


def test_workflow_runner_rejects_unsupported_problem_type():
    engine = OrchestrationEngine()
    project = make_project("dataset.csv")
    project.problem_type = ProblemType.CLUSTERING

    workflow = engine.create_workflow(project)

    agents = {
        AgentName.RESEARCH: FakeAgent(
            AgentName.RESEARCH,
            {"problem_type": "clustering"},
        ),
        AgentName.DATA_PREPARATION: FakeAgent(
            AgentName.DATA_PREPARATION,
            {"prepared_dataset": "prepared.csv"},
        ),
        AgentName.MODEL_DEVELOPMENT: FakeAgent(
            AgentName.MODEL_DEVELOPMENT,
            {},
        ),
    }

    with pytest.raises(ValueError, match="supports classification"):
        engine.run_workflow(workflow, project, agents=agents)

    assert workflow.status == WorkflowStatus.FAILED


def test_complete_real_agent_workflow(tmp_path):
    rng = np.random.default_rng(42)
    rows = 160

    feature_a = rng.normal(size=rows)
    feature_b = rng.normal(size=rows)
    feature_c = rng.normal(size=rows)

    target = (
        (feature_a * 1.5 + feature_b - feature_c * 0.5) > 0
    ).astype(int)

    dataset_path = tmp_path / "classification.csv"

    pd.DataFrame({
        "feature_a": feature_a,
        "feature_b": feature_b,
        "feature_c": feature_c,
        "target": target,
    }).to_csv(dataset_path, index=False)

    project = ProjectRequest(
        project_name="NEXUS Integration Test",
        description="Test the complete real-agent workflow.",
        objective="Train and evaluate a classification model.",
        problem_type=ProblemType.CLASSIFICATION,
        dataset_path=dataset_path,
        target_column="target",
    )

    engine = OrchestrationEngine()
    workflow = engine.create_workflow(project)

    agents = {
        AgentName.RESEARCH: ResearchAgent(),
        AgentName.DATA_PREPARATION: DataPreparationAgent(
            inspector=DatasetInspector(allowed_root=tmp_path),
            output_directory=tmp_path / "processed",
        ),
        AgentName.MODEL_DEVELOPMENT: ModelDevelopmentAgent(
            inspector=DatasetInspector(allowed_root=tmp_path),
            output_directory=tmp_path / "models",
        ),
        AgentName.EVALUATION: EvaluationAgent(),
        AgentName.REPORTING: ReportingAgent(
            output_directory=tmp_path / "reports",
        ),
    }

    result = engine.run_workflow(
        workflow,
        project,
        agents=agents,
    )

    assert workflow.status == WorkflowStatus.COMPLETED
    assert workflow.started_at is not None
    assert workflow.completed_at is not None

    assert list(result["results"]) == [
        "research",
        "data_preparation",
        "model_development",
        "evaluation",
        "reporting",
    ]

    model_result = result["results"]["model_development"]

    assert model_result["dataset_path"] == str(dataset_path.resolve())
    assert model_result["best_model_name"]
    assert model_result["evaluation_data"]["y_true"]
    assert model_result["evaluation_data"]["y_pred"]

    evaluation_result = result["results"]["evaluation"]
    assert evaluation_result

    tasks = engine.get_workflow_tasks(workflow)

    assert len(tasks) == 5
    assert all(
        task.status == TaskStatus.COMPLETED
        for task in tasks
    )

    assert list((tmp_path / "reports").glob("nexus_report_*.json"))
    assert list((tmp_path / "reports").glob("nexus_report_*.md"))
