
import pandas as pd
import pytest

from src.nexus.services.dataset_inspector import DatasetInspector


@pytest.fixture
def inspector():
    return DatasetInspector()


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "age": [22, 25, 28, 30, 35, 100, None, 25],
        "salary": [25000, 30000, 35000, 40000, 45000, 50000, 55000, 30000],
        "department": [
            "IT", "HR", "IT", "Finance", "HR", "IT", None, "HR"
        ],
    })


def test_inspect_dataset_dimensions(inspector, sample_dataframe):
    report = inspector.inspect(sample_dataframe, "test_dataset")

    assert report.row_count == 8
    assert report.column_count == 3
    assert report.dataset_name == "test_dataset"


def test_detect_missing_values(inspector, sample_dataframe):
    report = inspector.inspect(sample_dataframe, "test_dataset")

    assert report.missing_cells == 2
    assert report.missing_percentage == pytest.approx(8.3333, abs=0.001)


def test_detect_duplicate_rows(inspector, sample_dataframe):
    report = inspector.inspect(sample_dataframe, "test_dataset")

    assert report.duplicate_rows == 1


def test_detect_numeric_outliers(inspector, sample_dataframe):
    report = inspector.inspect(sample_dataframe, "test_dataset")

    age_report = next(
        column for column in report.columns
        if column.column_name == "age"
    )

    assert age_report.outlier_count == 1


def test_numeric_statistics(inspector, sample_dataframe):
    report = inspector.inspect(sample_dataframe, "test_dataset")

    salary_report = next(
        column for column in report.columns
        if column.column_name == "salary"
    )

    assert salary_report.minimum == 25000
    assert salary_report.maximum == 55000
    assert salary_report.mean == pytest.approx(38750)


def test_detect_positive_and_negative_infinity(inspector):
    dataframe = pd.DataFrame({
        "value": [10, 20, 30, 40, 100, float("inf"), float("-inf")]
    })

    report = inspector.inspect(dataframe)

    column = report.columns[0]

    assert column.infinite_count == 2


def test_numeric_statistics_exclude_infinity(inspector):
    dataframe = pd.DataFrame({
        "value": [10, 20, 30, 40, 100, float("inf"), float("-inf")]
    })

    report = inspector.inspect(dataframe)

    column = report.columns[0]

    assert column.minimum == 10
    assert column.maximum == 100
    assert column.mean == pytest.approx(40)
    assert column.median == 30


def test_outlier_detection_excludes_infinity(inspector):
    dataframe = pd.DataFrame({
        "value": [10, 20, 30, 40, 100, float("inf"), float("-inf")]
    })

    report = inspector.inspect(dataframe)

    column = report.columns[0]

    assert column.outlier_count == 1


def test_all_infinite_numeric_values_have_no_statistics(inspector):
    dataframe = pd.DataFrame({
        "value": [float("inf"), float("-inf"), float("inf")]
    })

    report = inspector.inspect(dataframe)

    column = report.columns[0]

    assert column.infinite_count == 3
    assert column.minimum is None
    assert column.maximum is None
    assert column.mean is None
    assert column.median is None
    assert column.standard_deviation is None
    assert column.outlier_count == 0


def test_inspection_does_not_modify_original_data(
    inspector, sample_dataframe
):
    original = sample_dataframe.copy(deep=True)

    inspector.inspect(sample_dataframe, "test_dataset")

    pd.testing.assert_frame_equal(sample_dataframe, original)


def test_report_serializes_to_json(inspector, sample_dataframe):
    report = inspector.inspect(sample_dataframe, "test_dataset")

    json_output = report.model_dump_json()

    assert isinstance(json_output, str)
    assert "test_dataset" in json_output
    assert "missing_cells" in json_output


def test_inspect_rejects_empty_dataframe(inspector):
    with pytest.raises(ValueError):
        inspector.inspect(pd.DataFrame(), "empty_dataset")


def test_inspect_rejects_invalid_input(inspector):
    with pytest.raises((TypeError, ValueError)):
        inspector.inspect("not a dataframe", "invalid_dataset")


def test_inspect_rejects_duplicate_column_names(inspector):
    dataframe = pd.DataFrame(
        [[10, 20], [30, 40]],
        columns=["value", "value"],
    )

    with pytest.raises(ValueError):
        inspector.inspect(dataframe, "duplicate_columns")


def test_load_csv_dataset(inspector, tmp_path):
    file_path = tmp_path / "sample.csv"

    pd.DataFrame({
        "name": ["A", "B"],
        "score": [80, 90],
    }).to_csv(file_path, index=False)

    loaded = inspector.load_dataset(file_path)

    assert loaded.shape == (2, 2)
    assert list(loaded.columns) == ["name", "score"]


def test_load_json_dataset(inspector, tmp_path):
    file_path = tmp_path / "sample.json"

    pd.DataFrame({
        "name": ["A", "B"],
        "score": [80, 90],
    }).to_json(file_path, orient="records")

    loaded = inspector.load_dataset(file_path)

    assert loaded.shape == (2, 2)
    assert list(loaded.columns) == ["name", "score"]


def test_load_xlsx_dataset(inspector, tmp_path):
    file_path = tmp_path / "sample.xlsx"

    pd.DataFrame({
        "name": ["A", "B"],
        "score": [80, 90],
    }).to_excel(file_path, index=False)

    loaded = inspector.load_dataset(file_path)

    assert loaded.shape == (2, 2)
    assert list(loaded.columns) == ["name", "score"]
    assert loaded["score"].tolist() == [80, 90]



def test_load_xls_dataset(inspector, tmp_path):
    import xlwt

    file_path = tmp_path / "sample.xls"

    # Create a genuine legacy XLS file directly with xlwt.
    workbook = xlwt.Workbook()
    sheet = workbook.add_sheet("Sheet1")

    headers = ["name", "score"]
    rows = [
        ["A", 80],
        ["B", 90],
    ]

    for column, header in enumerate(headers):
        sheet.write(0, column, header)

    for row_index, row in enumerate(rows, start=1):
        for column, value in enumerate(row):
            sheet.write(row_index, column, value)

    workbook.save(str(file_path))

    loaded = inspector.load_dataset(file_path)

    assert loaded.shape == (2, 2)
    assert list(loaded.columns) == ["name", "score"]
    assert loaded["score"].tolist() == [80, 90]



def test_load_parquet_dataset(inspector, tmp_path):
    file_path = tmp_path / "sample.parquet"

    pd.DataFrame({
        "name": ["A", "B"],
        "score": [80, 90],
    }).to_parquet(file_path, index=False)

    loaded = inspector.load_dataset(file_path)

    assert loaded.shape == (2, 2)
    assert list(loaded.columns) == ["name", "score"]
    assert loaded["score"].tolist() == [80, 90]


def test_load_rejects_missing_file(inspector, tmp_path):
    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        inspector.load_dataset(file_path)


def test_load_rejects_unsupported_format(inspector, tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("sample data", encoding="utf-8")

    with pytest.raises(ValueError):
        inspector.load_dataset(file_path)


def test_load_rejects_file_outside_allowed_directory(tmp_path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"

    allowed.mkdir()
    outside.mkdir()

    dataset = outside / "data.csv"
    dataset.write_text("age\n25\n", encoding="utf-8")

    inspector = DatasetInspector(allowed_root=allowed)

    with pytest.raises(ValueError, match="outside the allowed directory"):
        inspector.load_dataset(dataset)


def test_load_rejects_file_exceeding_size_limit(tmp_path):
    dataset = tmp_path / "large.csv"
    dataset.write_text("age\n" + ("25\n" * 20), encoding="utf-8")

    inspector = DatasetInspector(max_file_size_bytes=5)

    with pytest.raises(ValueError, match="exceeds the configured size limit"):
        inspector.load_dataset(dataset)


def test_inspector_rejects_invalid_file_size_limit():
    with pytest.raises(ValueError, match="positive integer"):
        DatasetInspector(max_file_size_bytes=0)
