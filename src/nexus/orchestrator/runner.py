
from datetime import datetime, timezone
from typing import Any

from src.nexus.agents.research import ResearchAgent
from src.nexus.agents.dataset_discovery import DatasetDiscoveryAgent
from src.nexus.agents.data_preparation import DataPreparationAgent
from src.nexus.agents.model_development import ModelDevelopmentAgent
from src.nexus.agents.evaluation import EvaluationAgent
from src.nexus.agents.reporting import ReportingAgent

from src.nexus.orchestrator.models import (
    WorkflowRun,
    WorkflowStage,
    WorkflowStatus,
)
from src.nexus.orchestrator.task_manager import TaskManager
from src.nexus.schemas.agent import (
    AgentName,
    AgentResult,
    TaskStatus,
)
from src.nexus.schemas.project import ProjectRequest
from src.nexus.services.agent_executor import AgentExecutor


class WorkflowRunner:
    """Execute a complete NEXUS workflow using specialist agents."""

    def __init__(
        self,
        task_manager: TaskManager,
        agents: dict[AgentName, Any] | None = None,
        executor: AgentExecutor | None = None,
    ) -> None:
        self.task_manager = task_manager
        self.executor = executor or AgentExecutor(task_manager)

        self.agents = agents or {
            AgentName.RESEARCH: ResearchAgent(),
            AgentName.DATASET_DISCOVERY: DatasetDiscoveryAgent(),
            AgentName.DATA_PREPARATION: DataPreparationAgent(),
            AgentName.MODEL_DEVELOPMENT: ModelDevelopmentAgent(),
            AgentName.EVALUATION: EvaluationAgent(),
            AgentName.REPORTING: ReportingAgent(),
        }

    def run(
        self,
        workflow: WorkflowRun,
        project: ProjectRequest,
    ) -> dict[str, Any]:
        """Run planned workflow stages sequentially."""

        if workflow.status != WorkflowStatus.CREATED:
            raise ValueError(
                "Only newly created workflows can be executed."
            )

        if workflow.project_id != project.project_id:
            raise ValueError(
                "Project ID does not match the workflow."
            )

        tasks = self.task_manager.list_tasks(workflow.run_id)

        if not tasks:
            raise ValueError("Workflow contains no tasks.")

        project_data = project.model_dump(mode="json")
        workflow_results: dict[str, Any] = {}

        workflow.status = WorkflowStatus.RUNNING
        workflow.started_at = datetime.now(timezone.utc)

        try:
            for task in tasks:
                stage = WorkflowStage(
                    task.input_data["stage"]
                )
                workflow.current_stage = stage

                agent = self.agents.get(task.assigned_to)

                if agent is None:
                    raise ValueError(
                        f"No agent registered for "
                        f"{task.assigned_to.value}."
                    )

                task_input = {
                    "project": project_data,
                    "stage": stage.value,
                }

                # Research
                if stage == WorkflowStage.RESEARCH:
                    pass

                # Dataset discovery
                elif stage == WorkflowStage.DATASET_DISCOVERY:
                    task_input["project"] = project_data

                # Data preparation
                elif stage == WorkflowStage.DATA_PREPARATION:
                    if project.dataset_path is None:
                        raise ValueError(
                            "Dataset discovery does not download datasets. "
                            "Provide a local dataset_path before continuing."
                        )

                    task_input["dataset_path"] = str(
                        project.dataset_path
                    )

                # Model development
                elif stage == WorkflowStage.MODEL_DEVELOPMENT:
                    if project.dataset_path is None:
                        raise ValueError(
                            "A local dataset is required for model development."
                        )

                    if not project.target_column:
                        raise ValueError(
                            "A target_column is required for supervised "
                            "model development."
                        )

                    task_type = project.problem_type.value

                    if task_type == "auto_detect":
                        task_type = workflow_results.get(
                            "research", {}
                        ).get("problem_type")

                    if task_type not in (
                        "classification",
                        "regression",
                    ):
                        raise ValueError(
                            "NEXUS supervised training currently supports "
                            "classification and regression only. Specify "
                            "project.problem_type explicitly."
                        )

                    task_input.update({
                        "dataset_path": str(project.dataset_path),
                        "target_column": project.target_column,
                        "task": task_type,
                    })

                    model_options = project.constraints.get(
                        "model_development", {}
                    )

                    if not isinstance(model_options, dict):
                        raise ValueError(
                            "constraints.model_development must be a dictionary."
                        )

                    task_input.update(model_options)

                # Evaluation
                elif stage == WorkflowStage.EVALUATION:
                    model_result = workflow_results.get(
                        "model_development", {}
                    )
                    evaluation_data = model_result.get(
                        "evaluation_data"
                    )

                    if not isinstance(evaluation_data, dict):
                        raise ValueError(
                            "Model development did not provide held-out "
                            "evaluation data."
                        )

                    task_type = model_result.get("task")

                    task_input = {
                        "task": task_type,
                        **evaluation_data,
                    }

                # Reporting
                elif stage == WorkflowStage.REPORTING:
                    report_results = {}

                    for result_name, result_data in workflow_results.items():
                        if result_name == "model_development":
                            result_data = {
                                key: value
                                for key, value in result_data.items()
                                if key != "evaluation_data"
                            }

                        report_results[result_name] = result_data

                    task_input = {
                        "workflow_results": report_results,
                        "report_name": (
                            f"NEXUS Report - {project.project_name}"
                        ),
                        "formats": ["json", "markdown"],
                    }

                task.input_data = task_input

                result: AgentResult = self.executor.execute(
                    task.task_id,
                    agent,
                )

                if result.status != TaskStatus.COMPLETED:
                    raise RuntimeError(
                        f"{stage.value} failed: "
                        f"{result.error_message or 'Unknown agent error'}"
                    )

                workflow_results[stage.value] = result.output_data

                # Discovery returns metadata, not a local dataset.
                if (
                    stage == WorkflowStage.DATASET_DISCOVERY
                    and project.dataset_path is None
                ):
                    raise ValueError(
                        "Dataset discovery completed, but no dataset was "
                        "downloaded. Select and provide a local dataset "
                        "before running preparation and model development."
                    )

            workflow.status = WorkflowStatus.COMPLETED
            workflow.completed_at = datetime.now(timezone.utc)

            return {
                "workflow": workflow,
                "results": workflow_results,
            }

        except Exception:
            workflow.status = WorkflowStatus.FAILED
            workflow.completed_at = datetime.now(timezone.utc)

            self._cancel_pending_tasks(workflow)

            raise

    def _cancel_pending_tasks(
        self,
        workflow: WorkflowRun,
    ) -> None:
        """Cancel tasks that cannot run after a workflow failure."""

        for task in self.task_manager.list_tasks(workflow.run_id):
            if task.status == TaskStatus.PENDING:
                self.task_manager.update_status(
                    task.task_id,
                    TaskStatus.CANCELLED,
                )
