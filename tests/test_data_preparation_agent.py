
import json

import pandas as pd
import pytest
from pathlib import Path

from src.nexus.services.dataset_inspector import DatasetInspector
from src.nexus.agents.data_preparation import DataPreparationAgent
from src.nexus.schemas.agent import AgentName


@pytest.fixture
def sample_dataset(tmp_path):
    """Create a small dataset containing missing values and duplicates."""

    frame = pd.DataFrame({
        "age": [22, 25, 30, 25, 40],
        "salary": [25000, 35000, None, 35000, 60000],
        "department": ["IT", "HR", "IT", "HR", None],
        "target": [0, 1, 0, 1, 1],
    })

    dataset_path = tmp_path / "employees.csv"
    frame.to_csv(dataset_path, index=False)

    return dataset_path


@pytest.fixture
def project_data():
    return {
        "project_name": "Employee Attrition Prediction",
        "description": (
            "Predict employee attrition using employee information."
        ),
        "objective": (
            "Prepare employee records for attrition prediction."
        ),
        "problem_type": "classification",
        "target_column": "target",
    }


@pytest.fixture
def agent(tmp_path):
    return DataPreparationAgent(
        inspector=DatasetInspector(
            allowed_root=tmp_path,
        ),
        output_directory=tmp_path / "processed",
    )


def test_successful_dataset_preparation(
    agent,
    sample_dataset,
    project_data,
):
    result = agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
    })

    assert result["agent_status"] == (
        "data_preparation_completed"
    )

    assert result["project_name"] == (
        "Employee Attrition Prediction"
    )

    assert result["target_column"] == "target"

    assert result["original_shape"]["rows"] == 5

    assert result["prepared_shape"]["rows"] == 4

    assert result["prepared_shape"]["columns"] > 0

    assert result["preparation_metadata"][
        "remaining_missing_cells"
    ] == 0

    assert result["preparation_metadata"][
        "output_size_bytes"
    ] > 0


def test_original_dataset_is_not_modified(
    agent,
    sample_dataset,
    project_data,
):
    original_content = sample_dataset.read_bytes()

    agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
    })

    assert sample_dataset.read_bytes() == original_content


def test_prepared_dataset_is_saved_separately(
    agent,
    sample_dataset,
    project_data,
):
    result = agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
    })

    output_path = result["prepared_dataset"]

    assert output_path != str(sample_dataset.resolve())
    assert output_path.endswith("_prepared.csv")

    prepared = pd.read_csv(output_path)

    assert not prepared.empty


def test_quality_report_is_returned(
    agent,
    sample_dataset,
    project_data,
):
    result = agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
    })

    report = result["quality_report"]

    assert report["row_count"] == 5
    assert report["column_count"] == 4
    assert report["duplicate_rows"] == 1
    assert report["missing_cells"] == 2


def test_project_target_column_is_used(
    agent,
    sample_dataset,
    project_data,
):
    result = agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
    })

    assert result["target_column"] == "target"
    assert "target" not in result["feature_columns"]


def test_custom_preparation_configuration(
    agent,
    sample_dataset,
    project_data,
):
    result = agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
        "preparation_config": {
            "scaling_strategy": "minmax",
            "encoding_strategy": "ordinal",
        },
    })

    assert (
        result["preparation_config"]["scaling_strategy"]
        == "minmax"
    )

    assert (
        result["preparation_config"]["encoding_strategy"]
        == "ordinal"
    )


def test_missing_dataset_path_is_rejected(
    agent,
    project_data,
):
    with pytest.raises(
        ValueError,
        match="local dataset path is required",
    ):
        agent.process({
            "project": project_data,
        })


def test_invalid_project_is_rejected(agent):
    with pytest.raises(
        ValueError,
        match="Invalid project information",
    ):
        agent.process({
            "project": {
                "project_name": "Invalid",
            },
            "dataset_path": "employees.csv",
        })


def test_invalid_preparation_configuration_is_rejected(
    agent,
    sample_dataset,
    project_data,
):
    with pytest.raises(
        ValueError,
        match="Invalid preparation configuration",
    ):
        agent.process({
            "project": project_data,
            "dataset_path": str(sample_dataset),
            "preparation_config": {
                "unknown_option": True,
            },
        })


def test_non_dictionary_input_is_rejected(agent):
    with pytest.raises(
        ValueError,
        match="Agent input must be a dictionary",
    ):
        agent.process("invalid")


def test_non_dictionary_configuration_is_rejected(
    agent,
    sample_dataset,
    project_data,
):
    with pytest.raises(
        ValueError,
        match="Preparation configuration must be a dictionary",
    ):
        agent.process({
            "project": project_data,
            "dataset_path": str(sample_dataset),
            "preparation_config": "invalid",
        })


def test_result_is_json_serializable(
    agent,
    sample_dataset,
    project_data,
):
    result = agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
    })

    serialized = json.dumps(result)

    assert isinstance(serialized, str)
    assert "Employee Attrition Prediction" in serialized


def test_agent_task_configuration(agent):
    assert agent.agent_name == AgentName.DATA_PREPARATION

    assert (
        "prepare_dataset" in agent.supported_task_types
    )


def test_global_keep_strategy_returns_warning(
    agent,
    sample_dataset,
    project_data,
):
    result = agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
        "preparation_config": {
            "missing_value_strategy": "keep",
        },
    })

    assert result["preparation_metadata"][
        "remaining_missing_cells"
    ] > 0

    assert any(
        "Missing values were retained" in warning
        for warning in result["warnings"]
    )


def test_repeated_preparation_preserves_previous_output(
    agent,
    sample_dataset,
    project_data,
):
    first_result = agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
    })

    second_result = agent.process({
        "project": project_data,
        "dataset_path": str(sample_dataset),
    })

    first_path = Path(first_result["prepared_dataset"])
    second_path = Path(second_result["prepared_dataset"])

    assert first_path.exists()
    assert second_path.exists()

    assert first_path != second_path

    assert first_path.name == "employees_prepared.csv"
    assert second_path.name == "employees_prepared_1.csv"
    