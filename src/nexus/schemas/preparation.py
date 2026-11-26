
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class MissingValueStrategy(str, Enum):
    """Supported strategies for handling missing values."""

    AUTO = "auto"
    KEEP = "keep"
    DROP_ROWS = "drop_rows"
    IMPUTE_MEAN = "impute_mean"
    IMPUTE_MEDIAN = "impute_median"
    IMPUTE_MOST_FREQUENT = "impute_most_frequent"
    IMPUTE_CONSTANT = "impute_constant"


class ScalingStrategy(str, Enum):
    """Supported numerical feature scaling methods."""

    NONE = "none"
    STANDARD = "standard"
    MINMAX = "minmax"
    ROBUST = "robust"


class EncodingStrategy(str, Enum):
    """Supported categorical feature encoding methods."""

    NONE = "none"
    ONE_HOT = "one_hot"
    ORDINAL = "ordinal"


class PreparationConfig(BaseModel):
    """Configuration controlling dataset preparation."""

    model_config = ConfigDict(extra="forbid")

    target_column: str | None = None

    missing_value_strategy: MissingValueStrategy = (
        MissingValueStrategy.AUTO
    )

    numeric_imputation_strategy: MissingValueStrategy = (
        MissingValueStrategy.IMPUTE_MEDIAN
    )

    categorical_imputation_strategy: MissingValueStrategy = (
        MissingValueStrategy.IMPUTE_MOST_FREQUENT
    )

    scaling_strategy: ScalingStrategy = ScalingStrategy.STANDARD

    encoding_strategy: EncodingStrategy = EncodingStrategy.ONE_HOT

    drop_duplicate_rows: bool = True

    # Constant used when IMPUTE_CONSTANT is selected.
    fill_value: Any = 0

    # High-cardinality columns above this threshold
    # require special handling or manual review.
    max_categories: int = Field(default=50, ge=2, le=1000)


class ColumnQualityReport(BaseModel):
    """Quality statistics for an individual dataset column."""

    model_config = ConfigDict(extra="forbid")

    column_name: str
    data_type: str

    non_null_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    infinite_count: int = Field(default=0, ge=0)
    missing_percentage: float = Field(ge=0, le=100)

    unique_count: int = Field(ge=0)

    # Numeric statistics are None for non-numeric columns.
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    median: float | None = None
    standard_deviation: float | None = None

    # Outliers are detected for reporting, not automatically removed.
    outlier_count: int = Field(default=0, ge=0)


class DatasetQualityReport(BaseModel):
    """Overall data quality assessment."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str

    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)

    duplicate_rows: int = Field(default=0, ge=0)

    missing_cells: int = Field(default=0, ge=0)
    missing_percentage: float = Field(default=0.0, ge=0, le=100)

    columns: list[ColumnQualityReport] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)

    # Additional inspection information.
    metadata: dict[str, Any] = Field(default_factory=dict)
