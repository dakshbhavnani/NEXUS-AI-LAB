from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from src.nexus.api.main import create_app
from src.nexus.orchestrator.models import WorkflowStatus


@pytest.fixture
def client(tmp_path):
    app = create_app(artifacts_dir=tmp_path / "artifacts")
    return TestClient(app)


@pytest.fixture
def project_payload():
    return {
        "project_name": "Customer Churn Prediction",
        "description": "Predict customer churn using historical customer data.",
        "objective": "Build and evaluate a classification model for churn prediction.",
        "problem_type": "classification",
    }


def register_project(client, project_payload):
    response = client.post("/projects", json=project_payload)
    assert response.status_code == 201
    return response.json()["project"]


def create_workflow(client, project_id):
    response = client.post(
        "/workflows",
        json={"project_id": project_id},
    )
    assert response.status_code == 201
    return response.json()["workflow"]


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_create_project(client, project_payload):
    response = client.post("/projects", json=project_payload)

    assert response.status_code == 201
    assert response.json()["project"]["project_name"] == (
        "Customer Churn Prediction"
    )


def test_create_project_rejects_invalid_data(client):
    response = client.post(
        "/projects",
        json={
            "project_name": "AB",
            "description": "Short",
            "objective": "Short",
        },
    )

    assert response.status_code == 422


def test_duplicate_project_is_rejected(client, project_payload):
    project = register_project(client, project_payload)

    duplicate_payload = {
        **project_payload,
        "project_id": project["project_id"],
    }

    response = client.post("/projects", json=duplicate_payload)

    assert response.status_code == 409


def test_get_project(client, project_payload):
    project = register_project(client, project_payload)

    response = client.get(
        f"/projects/{project['project_id']}"
    )

    assert response.status_code == 200
    assert response.json()["project_id"] == project["project_id"]


def test_get_unknown_project_returns_404(client):
    response = client.get(f"/projects/{uuid4()}")

    assert response.status_code == 404


def test_create_workflow(client, project_payload):
    project = register_project(client, project_payload)

    response = client.post(
        "/workflows",
        json={"project_id": project["project_id"]},
    )

    assert response.status_code == 201

    data = response.json()

    assert data["workflow"]["status"] == "created"
    assert len(data["tasks"]) == 6


def test_create_workflow_for_unknown_project_returns_404(client):
    response = client.post(
        "/workflows",
        json={"project_id": str(uuid4())},
    )

    assert response.status_code == 404


def test_get_workflow_status(client, project_payload):
    project = register_project(client, project_payload)
    workflow = create_workflow(client, project["project_id"])

    response = client.get(
        f"/workflows/{workflow['run_id']}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["workflow"]["run_id"] == workflow["run_id"]
    assert data["workflow"]["status"] == "created"
    assert len(data["tasks"]) == 6

    for task_detail in data["tasks"]:
        assert task_detail["task"]["status"] == "pending"
        assert task_detail["execution"]["status"] == "pending"


def test_get_unknown_workflow_returns_404(client):
    response = client.get(f"/workflows/{uuid4()}")

    assert response.status_code == 404


def test_run_workflow_calls_orchestration_engine(
    client,
    project_payload,
    monkeypatch,
):
    project = register_project(client, project_payload)
    workflow = create_workflow(client, project["project_id"])

    called = {}

    def fake_run_workflow(workflow, project, agents=None):
        called["run_id"] = workflow.run_id
        called["project_id"] = project.project_id
        return workflow

    monkeypatch.setattr(
        client.app.state.engine,
        "run_workflow",
        fake_run_workflow,
    )

    response = client.post(
        f"/workflows/{workflow['run_id']}/run"
    )

    assert response.status_code == 200
    assert str(called["run_id"]) == workflow["run_id"]
    assert str(called["project_id"]) == project["project_id"]


def test_running_completed_workflow_returns_409(
    client,
    project_payload,
):
    project = register_project(client, project_payload)
    workflow = create_workflow(client, project["project_id"])

    stored_workflow = client.app.state.workflows[
        __import__("uuid").UUID(workflow["run_id"])
    ]
    stored_workflow.status = WorkflowStatus.COMPLETED

    response = client.post(
        f"/workflows/{workflow['run_id']}/run"
    )

    assert response.status_code == 409


def test_workflow_execution_exception_returns_500(
    client,
    project_payload,
    monkeypatch,
):
    project = register_project(client, project_payload)
    workflow = create_workflow(client, project["project_id"])

    def failing_run_workflow(workflow, project, agents=None):
        raise RuntimeError("Simulated workflow failure")

    monkeypatch.setattr(
        client.app.state.engine,
        "run_workflow",
        failing_run_workflow,
    )

    response = client.post(
        f"/workflows/{workflow['run_id']}/run"
    )

    assert response.status_code == 500


def test_list_artifacts(client, tmp_path):
    artifact_root = tmp_path / "artifacts"
    reports_dir = artifact_root / "reports"
    models_dir = artifact_root / "models"

    reports_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    (reports_dir / "report.json").write_text(
        '{"status": "completed"}',
        encoding="utf-8",
    )

    (models_dir / "model.joblib").write_bytes(b"model-data")

    response = client.get("/artifacts")

    assert response.status_code == 200

    data = response.json()

    assert data["artifact_count"] == 2
    assert {item["category"] for item in data["artifacts"]} == {
        "reports",
        "models",
    }


def test_list_artifacts_by_category(client, tmp_path):
    reports_dir = tmp_path / "artifacts" / "reports"
    reports_dir.mkdir(parents=True)

    (reports_dir / "report.md").write_text(
        "# NEXUS Report",
        encoding="utf-8",
    )

    response = client.get("/artifacts?kind=reports")

    assert response.status_code == 200
    assert response.json()["artifact_count"] == 1
    assert response.json()["artifacts"][0]["category"] == "reports"


def test_invalid_artifact_category_returns_422(client):
    response = client.get("/artifacts?kind=unknown")

    assert response.status_code == 422