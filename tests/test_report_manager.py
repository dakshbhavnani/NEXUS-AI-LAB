
import json

import numpy as np
import pandas as pd
import pytest

from src.nexus.services.report_manager import ReportManager


@pytest.fixture
def workflow_results():
    return {
        "research": {
            "summary": "Classification project research completed."
        },
        "dataset": {
            "rows": 120,
            "columns": 4,
        },
        "model": {
            "best_model": "RandomForestClassifier",
            "accuracy": 0.94,
        },
        "evaluation": {
            "metrics": {
                "f1_weighted": 0.93,
                "roc_auc": 0.96,
            }
        },
    }


def test_generate_json_and_markdown_reports(
    tmp_path,
    workflow_results,
):
    result = ReportManager.generate(
        workflow_results=workflow_results,
        output_directory=tmp_path,
    )

    assert result["report_id"]
    assert set(result["formats"]) == {"json", "markdown"}

    json_path = result["report_paths"]["json"]
    markdown_path = result["report_paths"]["markdown"]

    assert tmp_path.joinpath(
        json_path.split("\\")[-1]
    ).is_file()

    assert tmp_path.joinpath(
        markdown_path.split("\\")[-1]
    ).is_file()

    with open(json_path, encoding="utf-8") as file:
        report = json.load(file)

    assert report["workflow_results"] == workflow_results
    assert report["report_name"] == "NEXUS Workflow Report"

    markdown = open(markdown_path, encoding="utf-8").read()

    assert "# NEXUS Workflow Report" in markdown
    assert "RandomForestClassifier" in markdown
    assert "f1 weighted" in markdown.lower()


def test_generate_json_only(tmp_path, workflow_results):
    result = ReportManager.generate(
        workflow_results=workflow_results,
        output_directory=tmp_path,
        formats=("json",),
    )

    assert result["formats"] == ["json"]
    assert "json" in result["report_paths"]
    assert "markdown" not in result["report_paths"]


def test_generate_unique_report_ids(tmp_path, workflow_results):
    first = ReportManager.generate(
        workflow_results,
        output_directory=tmp_path,
    )

    second = ReportManager.generate(
        workflow_results,
        output_directory=tmp_path,
    )

    assert first["report_id"] != second["report_id"]


def test_numpy_and_pandas_values_are_json_safe(tmp_path):
    results = {
        "numpy_integer": np.int64(10),
        "numpy_float": np.float64(0.95),
        "numpy_array": np.array([1, 2, 3]),
        "dataframe": pd.DataFrame({"score": [0.8, 0.9]}),
        "non_finite": float("nan"),
    }

    result = ReportManager.generate(
        results,
        output_directory=tmp_path,
        formats=("json",),
    )

    with open(result["report_paths"]["json"], encoding="utf-8") as file:
        report = json.load(file)

    data = report["workflow_results"]

    assert data["numpy_integer"] == 10
    assert data["numpy_float"] == pytest.approx(0.95)
    assert data["numpy_array"] == [1, 2, 3]
    assert data["dataframe"] == {"score": {"0": 0.8, "1": 0.9}}
    assert data["non_finite"] is None


def test_empty_workflow_results_rejected(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        ReportManager.generate(
            {},
            output_directory=tmp_path,
        )


def test_invalid_format_rejected(tmp_path, workflow_results):
    with pytest.raises(ValueError, match="Unsupported report formats"):
        ReportManager.generate(
            workflow_results,
            output_directory=tmp_path,
            formats=("pdf",),
        )


def test_invalid_report_name_rejected(tmp_path, workflow_results):
    with pytest.raises(ValueError, match="Report name"):
        ReportManager.generate(
            workflow_results,
            output_directory=tmp_path,
            report_name=" ",
        )


def test_unsupported_object_rejected(tmp_path):
    with pytest.raises(TypeError, match="Unsupported report value type"):
        ReportManager.generate(
            {"unsupported": object()},
            output_directory=tmp_path,
        )
