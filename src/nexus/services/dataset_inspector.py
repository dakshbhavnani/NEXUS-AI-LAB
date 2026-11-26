
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.nexus.schemas.preparation import (
    ColumnQualityReport,
    DatasetQualityReport,
)
from src.nexus.schemas.dataset import DatasetFormat


class DatasetInspector:
    """Inspect datasets and generate structured quality reports."""


    def __init__(
        self,
        allowed_root: str | Path | None = None,
        max_file_size_bytes: int = 100 * 1024 * 1024,
    ) -> None:
        """Configure safe local dataset loading."""

        if (
            isinstance(max_file_size_bytes, bool)
            or not isinstance(max_file_size_bytes, int)
            or max_file_size_bytes <= 0
        ):
            raise ValueError(
                "max_file_size_bytes must be a positive integer."
            )

        self.allowed_root = (
            Path(allowed_root).expanduser().resolve()
            if allowed_root is not None
            else None
        )

        self.max_file_size_bytes = max_file_size_bytes


    SUPPORTED_FORMATS = {
        ".csv": DatasetFormat.CSV,
        ".xlsx": DatasetFormat.EXCEL,
        ".xls": DatasetFormat.EXCEL,
        ".json": DatasetFormat.JSON,
        ".parquet": DatasetFormat.PARQUET,
    }

    
    def load_dataset(self, file_path: str | Path) -> pd.DataFrame:
        """Load a supported local dataset with path and size validation."""

        path = Path(file_path).expanduser().resolve(strict=True)

        if not path.is_file():
            raise ValueError("Dataset path must point to a file.")

        if self.allowed_root is not None:
            try:
                path.relative_to(self.allowed_root)
            except ValueError as exc:
                raise ValueError(
                    "Dataset file is outside the allowed directory."
                ) from exc

        if path.stat().st_size > self.max_file_size_bytes:
            raise ValueError(
                "Dataset file exceeds the configured size limit of "
                f"{self.max_file_size_bytes} bytes."
            )

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported dataset format: {extension}"
            )

        if extension == ".csv":
            frame = pd.read_csv(path)
        elif extension in (".xlsx", ".xls"):
            frame = pd.read_excel(path, engine="calamine")
        elif extension == ".json":
            frame = pd.read_json(path)
        else:
            frame = pd.read_parquet(path)

        self._validate_frame(frame)

        return frame


    def inspect(
        self,
        frame: pd.DataFrame,
        dataset_name: str = "dataset",
    ) -> DatasetQualityReport:
        """Analyze dataset structure and quality."""

        self._validate_frame(frame)

        row_count, column_count = frame.shape

        total_cells = row_count * column_count
        missing_cells = int(frame.isna().sum().sum())

        missing_percentage = (
            (missing_cells / total_cells) * 100
            if total_cells > 0
            else 0.0
        )

        duplicate_rows = int(frame.duplicated().sum())

        column_reports = [
            self._inspect_column(frame[column])
            for column in frame.columns
        ]

        warnings = []
        recommendations = []

        if missing_cells:
            warnings.append(
                f"Dataset contains {missing_cells} missing cells."
            )
            recommendations.append(
                "Review missing-value patterns before preprocessing."
            )

        if duplicate_rows:
            warnings.append(
                f"Dataset contains {duplicate_rows} duplicate rows."
            )
            recommendations.append(
                "Review duplicate records before model development."
            )

        for report in column_reports:
            if report.outlier_count:
                warnings.append(
                    f"Column '{report.column_name}' has "
                    f"{report.outlier_count} potential outliers."
                )

            if report.unique_count <= 1 and row_count > 0:
                warnings.append(
                    f"Column '{report.column_name}' is constant."
                )
                recommendations.append(
                    f"Review whether '{report.column_name}' is useful."
                )

        return DatasetQualityReport(
            dataset_name=dataset_name,
            row_count=row_count,
            column_count=column_count,
            duplicate_rows=duplicate_rows,
            missing_cells=missing_cells,
            missing_percentage=round(missing_percentage, 4),
            columns=column_reports,
            warnings=warnings,
            recommendations=recommendations,
            metadata={
                "column_names": [str(column) for column in frame.columns],
                "memory_usage_bytes": int(
                    frame.memory_usage(deep=True).sum()
                ),
                "empty_dataset": frame.empty,
            },
        )

    def _inspect_column(
        self,
        series: pd.Series,
    ) -> ColumnQualityReport:
        """Generate quality statistics for one column."""

        non_null = series.dropna()
        missing_count = int(series.isna().sum())
        row_count = len(series)

        missing_percentage = (
            (missing_count / row_count) * 100
            if row_count > 0
            else 0.0
        )

        
        is_numeric = (
            pd.api.types.is_numeric_dtype(series.dtype)
            and not pd.api.types.is_bool_dtype(series.dtype)
        )

        numeric_values = pd.to_numeric(
            non_null,
            errors="coerce",
        ).dropna()

        infinite_count = 0

        if is_numeric:
            finite_mask = np.isfinite(
                numeric_values.to_numpy(dtype=float)
            )

            infinite_count = int((~finite_mask).sum())

            # Exclude infinite values from statistical calculations.
            numeric_values = numeric_values.loc[finite_mask]

        minimum = maximum = mean = median = std = None
        outlier_count = 0

        if is_numeric and not numeric_values.empty:
            minimum = self._safe_float(numeric_values.min())
            maximum = self._safe_float(numeric_values.max())
            mean = self._safe_float(numeric_values.mean())
            median = self._safe_float(numeric_values.median())
            std = self._safe_float(numeric_values.std())

            q1 = numeric_values.quantile(0.25)
            q3 = numeric_values.quantile(0.75)
            iqr = q3 - q1

            if iqr > 0:
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr

                outlier_count = int(
                    (
                        (numeric_values < lower)
                        | (numeric_values > upper)
                    ).sum()
                )


        is_numeric = (
            pd.api.types.is_numeric_dtype(series.dtype)
            and not pd.api.types.is_bool_dtype(series.dtype)
        )

        minimum = maximum = mean = median = std = None
        outlier_count = 0

        if is_numeric and not numeric_values.empty:
            minimum = self._safe_float(numeric_values.min())
            maximum = self._safe_float(numeric_values.max())
            mean = self._safe_float(numeric_values.mean())
            median = self._safe_float(numeric_values.median())
            std = self._safe_float(numeric_values.std())

            q1 = numeric_values.quantile(0.25)
            q3 = numeric_values.quantile(0.75)
            iqr = q3 - q1

            if iqr > 0:
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr

                outlier_count = int(
                    ((numeric_values < lower) |
                     (numeric_values > upper)).sum()
                )

        return ColumnQualityReport(
            column_name=str(series.name),
            data_type=str(series.dtype),
            non_null_count=int(series.notna().sum()),
            missing_count=missing_count,
            infinite_count=infinite_count,
            missing_percentage=round(missing_percentage, 4),
            unique_count=int(series.nunique()),
            minimum=minimum,
            maximum=maximum,
            mean=mean,
            median=median,
            standard_deviation=std,
            outlier_count=outlier_count,
        )

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        """Convert numeric values into JSON-safe floats."""

        if pd.isna(value):
            return None

        result = float(value)

        return result if np.isfinite(result) else None

    @staticmethod
    def _validate_frame(frame: pd.DataFrame) -> None:
        """Validate the supplied DataFrame."""

        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if not frame.columns.is_unique:
            raise ValueError("Dataset contains duplicate column names.")

        if any(not isinstance(column, str) for column in frame.columns):
            raise ValueError(
                "All dataset column names must be strings."
            )

        if frame.empty:
            raise ValueError("Dataset contains no rows or columns.")

        if frame.shape[1] == 0:
            raise ValueError("Dataset contains no columns.")
