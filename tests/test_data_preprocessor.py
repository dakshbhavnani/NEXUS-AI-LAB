
import pandas as pd
import pytest

from src.nexus.schemas.preparation import (
    EncodingStrategy,
    MissingValueStrategy,
    PreparationConfig,
    ScalingStrategy,
)
from src.nexus.services.data_preprocessor import DatasetPreprocessor


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "age": [22, 25, 30, 35, None, 40],
        "salary": [25000, 30000, 40000, 45000, 50000, 55000],
        "department": ["IT", "HR", "Finance", "IT", None, "HR"],
        "target": [0, 1, 0, 1, 0, 1],
    })


def test_fit_transform_creates_processed_dataframe(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(target_column="target")
    )

    result = processor.fit_transform(sample_data)

    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == 6
    assert processor.is_fitted


def test_numeric_missing_values_are_imputed(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(target_column="target")
    )

    result = processor.fit_transform(sample_data)

    assert result.isnull().sum().sum() == 0


def test_categorical_columns_are_one_hot_encoded(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(target_column="target")
    )

    result = processor.fit_transform(sample_data)

    assert any(
        column.startswith("categorical__department_")
        for column in result.columns
    )


def test_target_column_is_preserved(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(target_column="target")
    )

    result = processor.fit_transform(sample_data)

    assert result["target"].tolist() == sample_data["target"].tolist()


def test_inference_uses_same_feature_columns(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(target_column="target")
    )

    training = processor.fit_transform(sample_data)

    inference = processor.transform(
        pd.DataFrame({
            "age": [28, 45],
            "salary": [35000, 60000],
            "department": ["Legal", "IT"],
        })
    )

    assert training.drop(columns="target").columns.tolist() == (
        inference.columns.tolist()
    )


def test_inference_does_not_require_target_column(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(target_column="target")
    )
    processor.fit(sample_data)

    result = processor.transform(
        pd.DataFrame({
            "age": [28],
            "salary": [35000],
            "department": ["IT"],
        })
    )

    assert "target" not in result.columns
    assert len(result) == 1


def test_transform_before_fit_is_rejected(sample_data):
    processor = DatasetPreprocessor()

    with pytest.raises(RuntimeError):
        processor.transform(sample_data)

def test_failed_refit_invalidates_previous_fitted_state():
    processor = DatasetPreprocessor(
        PreparationConfig(max_categories=2)
    )

    valid_training_data = pd.DataFrame({
        "age": [20, 30, 40],
        "department": ["IT", "HR", "IT"],
    })

    processor.fit(valid_training_data)

    assert processor.is_fitted
    assert processor.transformer is not None

    invalid_training_data = pd.DataFrame({
        "age": [100, 200, 300],
        "department": ["IT", "HR", "Finance"],
    })

    with pytest.raises(
        ValueError,
        match="exceeding the configured limit",
    ):
        processor.fit(invalid_training_data)

    assert not processor.is_fitted
    assert processor.transformer is None

    with pytest.raises(
        RuntimeError,
        match="Preprocessor has not been fitted",
    ):
        processor.transform(valid_training_data)

def test_original_dataframe_is_not_modified(sample_data):
    original = sample_data.copy(deep=True)

    processor = DatasetPreprocessor(
        PreparationConfig(target_column="target")
    )
    processor.fit_transform(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)


def test_scaling_none(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(
            target_column="target",
            scaling_strategy=ScalingStrategy.NONE,
        )
    )

    result = processor.fit_transform(sample_data)

    assert result["numeric__age"].notna().all()


def test_minmax_scaling(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(
            target_column="target",
            scaling_strategy=ScalingStrategy.MINMAX,
        )
    )

    result = processor.fit_transform(sample_data)

    assert result["numeric__age"].min() == pytest.approx(0)
    assert result["numeric__age"].max() == pytest.approx(1)


def test_robust_scaling(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(
            target_column="target",
            scaling_strategy=ScalingStrategy.ROBUST,
        )
    )

    result = processor.fit_transform(sample_data)

    assert result["numeric__age"].notna().all()


def test_ordinal_encoding(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(
            target_column="target",
            encoding_strategy=EncodingStrategy.ORDINAL,
        )
    )

    result = processor.fit_transform(sample_data)

    assert "categorical__department" in result.columns


def test_unknown_ordinal_category_is_handled(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(
            target_column="target",
            encoding_strategy=EncodingStrategy.ORDINAL,
        )
    )
    processor.fit(sample_data)

    result = processor.transform(
        pd.DataFrame({
            "age": [28],
            "salary": [35000],
            "department": ["Legal"],
        })
    )

    assert result["categorical__department"].iloc[0] == -1


def test_drop_rows_strategy_handles_inference_without_target(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(
            target_column="target",
            missing_value_strategy=MissingValueStrategy.DROP_ROWS,
        )
    )

    processor.fit(sample_data)

    inference = pd.DataFrame({
        "age": [25, None, 35],
        "salary": [30000, 40000, 45000],
        "department": ["IT", "HR", "Finance"],
    })

    result = processor.transform(inference)

    assert len(result) == 2
    assert result.isnull().sum().sum() == 0


def test_missing_expected_feature_is_rejected(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(target_column="target")
    )
    processor.fit(sample_data)

    with pytest.raises(ValueError, match="Missing expected feature"):
        processor.transform(
            pd.DataFrame({
                "age": [25],
                "department": ["IT"],
            })
        )


def test_unexpected_feature_is_rejected(sample_data):
    processor = DatasetPreprocessor(
        PreparationConfig(target_column="target")
    )
    processor.fit(sample_data)

    with pytest.raises(ValueError, match="Unexpected feature"):
        processor.transform(
            pd.DataFrame({
                "age": [25],
                "salary": [30000],
                "department": ["IT"],
                "extra": [1],
            })
        )


def test_empty_dataframe_is_rejected():
    processor = DatasetPreprocessor()

    with pytest.raises(ValueError):
        processor.fit_transform(pd.DataFrame())


def test_duplicate_rows_are_removed():
    data = pd.DataFrame({
        "age": [20, 20, 30],
        "salary": [25000, 25000, 40000],
    })

    processor = DatasetPreprocessor()
    result = processor.fit_transform(data)

    assert len(result) == 2


def test_target_column_is_required_during_fit():
    processor = DatasetPreprocessor(
        PreparationConfig(target_column="missing_target")
    )

    data = pd.DataFrame({"age": [20, 30]})

    with pytest.raises(ValueError, match="Target column"):
        processor.fit(data)


def test_high_cardinality_is_rejected():
    data = pd.DataFrame({
        "category": [f"category_{i}" for i in range(5)],
    })

    processor = DatasetPreprocessor(
        PreparationConfig(max_categories=3)
    )

    with pytest.raises(ValueError, match="exceeding the configured limit"):
        processor.fit(data)


def test_inference_preserves_duplicate_input_rows():
    training = pd.DataFrame(
        {
            "age": [20, 30, 40],
            "department": ["IT", "HR", "IT"],
            "target": [0, 1, 0],
        }
    )

    inference = pd.DataFrame(
        {
            "age": [20, 20],
            "department": ["IT", "IT"],
        },
        index=[10, 11],
    )

    config = PreparationConfig(target_column="target")
    preprocessor = DatasetPreprocessor(config)

    preprocessor.fit(training)
    result = preprocessor.transform(inference)

    assert len(result) == 2
    assert result.index.tolist() == [10, 11]


def test_fit_transform_still_removes_duplicate_training_rows():
    training = pd.DataFrame(
        {
            "age": [20, 30, 20, 40],
            "department": ["IT", "HR", "IT", "Finance"],
            "target": [0, 1, 0, 1],
        }
    )

    config = PreparationConfig(target_column="target")
    preprocessor = DatasetPreprocessor(config)

    result = preprocessor.fit_transform(training)

    assert len(result) == 3
