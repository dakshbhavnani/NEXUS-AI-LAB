
import json

import pytest

from src.nexus.agents.reporting import ReportingAgent


@pytest.fixture
def agent(tmp_path):
    return ReportingAgent(output_directory=tmp_path)


@pytest.fixture
def workflow_results():
    return {
        "research": {"summary": "Research completed."},
        "model": {"name": "RandomForestClassifier"},
        "evaluation": {"accuracy": 0.95},
    }


def test_reporting_agent_generates_reports(agent, workflow_results):
    result = agent.process({
        "workflow_results": workflow_results,
    })

    assert result["agent_status"] == "reporting_completed"
    assert result["report_id"]
    assert set(result["formats"]) == {"json", "markdown"}

    with open(result["report_paths"]["json"], encoding="utf-8") as file:
        report = json.load(file)

    assert report["workflow_results"] == workflow_results


def test_reporting_agent_generates_json_only(agent, workflow_results):
    result = agent.process({
        "workflow_results": workflow_results,
        "formats": ["json"],
    })

    assert result["formats"] == ["json"]
    assert "json" in result["report_paths"]
    assert "markdown" not in result["report_paths"]


def test_reporting_agent_custom_report_name(agent, workflow_results):
    result = agent.process({
        "workflow_results": workflow_results,
        "report_name": "Model Evaluation Summary",
    })

    assert result["report_name"] == "Model Evaluation Summary"


def test_reporting_agent_rejects_missing_results(agent):
    with pytest.raises(ValueError, match="workflow_results"):
        agent.process({})


def test_reporting_agent_rejects_invalid_results(agent):
    with pytest.raises(ValueError, match="workflow_results"):
        agent.process({
            "workflow_results": [],
        })


def test_reporting_agent_rejects_invalid_format(agent, workflow_results):
    with pytest.raises(ValueError, match="Unsupported report formats"):
        agent.process({
            "workflow_results": workflow_results,
            "formats": ["pdf"],
        })
