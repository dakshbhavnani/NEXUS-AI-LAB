from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict

from src.nexus.core.config import get_settings
from src.nexus.orchestrator.engine import OrchestrationEngine
from src.nexus.orchestrator.models import WorkflowStatus
from src.nexus.schemas.project import ProjectRequest


class WorkflowCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: UUID


def create_app(
    engine: OrchestrationEngine | None = None,
    artifacts_dir: Path | None = None,
) -> FastAPI:
    """Create the NEXUS API application."""

    settings = get_settings()
    orchestration_engine = engine or OrchestrationEngine()
    artifact_root = Path(
        artifacts_dir or settings.ARTIFACTS_DIR
    ).resolve()

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="API for the NEXUS AI/ML engineering platform.",
    )

    # Initial storage is process-local and is not persistent.
    app.state.engine = orchestration_engine
    app.state.projects = {}
    app.state.workflows = {}
    app.state.run_results = {}
    app.state.artifacts_dir = artifact_root

    @app.get("/health")
    def health_check():
        return {
            "status": "healthy",
            "application": settings.APP_NAME,
            "version": settings.APP_VERSION,
        }

    @app.post(
        "/projects",
        status_code=status.HTTP_201_CREATED,
    )
    def create_project(project: ProjectRequest):
        """Validate and register a new AI/ML project."""

        if project.project_id in app.state.projects:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A project with this project_id already exists.",
            )

        app.state.projects[project.project_id] = project

        return {
            "message": "Project registered successfully.",
            "project": project.model_dump(mode="json"),
        }

    @app.get("/projects/{project_id}")
    def get_project(project_id: UUID):
        project = app.state.projects.get(project_id)

        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Project not found.",
            )

        return project.model_dump(mode="json")

    @app.post(
        "/workflows",
        status_code=status.HTTP_201_CREATED,
    )
    def create_workflow(request: WorkflowCreateRequest):
        """Create the agent task plan for a registered project."""

        project = app.state.projects.get(request.project_id)

        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Project not found. Register the project first.",
            )

        workflow = app.state.engine.create_workflow(project)

        app.state.workflows[workflow.run_id] = workflow

        return {
            "message": "Workflow created successfully.",
            "workflow": workflow.model_dump(mode="json"),
            "tasks": [
                task.model_dump(mode="json")
                for task in app.state.engine.get_workflow_tasks(
                    workflow
                )
            ],
        }

    @app.post("/workflows/{run_id}/run")
    def run_workflow(run_id: UUID):
        """Execute a previously created workflow."""

        workflow = app.state.workflows.get(run_id)

        if workflow is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Workflow not found.",
            )

        if workflow.status != WorkflowStatus.CREATED:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "Only workflows in the created state "
                    "can be executed."
                ),
            )

        project = app.state.projects.get(workflow.project_id)

        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Project associated with this workflow was not found.",
            )

        try:
            result = app.state.engine.run_workflow(
                workflow=workflow,
                project=project,
            )
            app.state.run_results[run_id] = result

        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Workflow execution failed.",
            ) from exc

        return {
            "message": "Workflow execution finished.",
            "workflow": workflow.model_dump(mode="json"),
            "status": workflow.status.value,
        }

    @app.get("/workflows/{run_id}")
    def get_workflow_status(run_id: UUID):
        """Return workflow state and individual agent task states."""

        workflow = app.state.workflows.get(run_id)

        if workflow is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Workflow not found.",
            )

        tasks = app.state.engine.get_workflow_tasks(workflow)

        task_details = []

        for task in tasks:
            execution = app.state.engine.task_manager.get_execution(
                task.task_id
            )

            task_details.append({
                "task": task.model_dump(mode="json"),
                "execution": execution.model_dump(mode="json"),
            })

        return {
            "workflow": workflow.model_dump(mode="json"),
            "tasks": task_details,
        }

    @app.get("/artifacts")
    def list_artifacts(
        kind: Literal["all", "reports", "models"] = Query(
            default="all"
        ),
    ):
        """
        List artifact metadata from the configured artifact directory.

        This endpoint does not accept filesystem paths from clients
        and does not expose arbitrary file contents.
        """

        directories = {
            "reports": artifact_root / "reports",
            "models": artifact_root / "models",
        }

        selected_directories = (
            directories.values()
            if kind == "all"
            else [directories[kind]]
        )

        artifacts = []

        for directory in selected_directories:
            if not directory.exists():
                continue

            for file_path in directory.rglob("*"):
                if not file_path.is_file():
                    continue

                resolved_path = file_path.resolve()

                # Prevent symlinks from exposing files outside
                # the configured artifact directory.
                if not resolved_path.is_relative_to(artifact_root):
                    continue

                artifacts.append({
                    "name": file_path.name,
                    "category": directory.name,
                    "relative_path": resolved_path.relative_to(
                        artifact_root
                    ).as_posix(),
                    "size_bytes": file_path.stat().st_size,
                })

        artifacts.sort(
            key=lambda item: (
                item["category"],
                item["relative_path"],
            )
        )

        return {
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
        }

    return app


app = create_app()