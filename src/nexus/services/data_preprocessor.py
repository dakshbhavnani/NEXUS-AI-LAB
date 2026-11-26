
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from src.nexus.schemas.preparation import (
    EncodingStrategy,
    MissingValueStrategy,
    PreparationConfig,
    ScalingStrategy,
)


class DatasetPreprocessor:
    """
    Reusable dataset preprocessing engine.

    Features:
    - Missing-value handling
    - Duplicate-row removal during training preparation
    - Numerical feature scaling
    - Categorical feature encoding
    - Target-column preservation
    - Consistent transformations for future inference
    - Training-only fitting to prevent data leakage
    """

    def __init__(self, config: PreparationConfig | None = None):
        self.config = config or PreparationConfig()

        self.transformer: ColumnTransformer | None = None
        self.feature_columns: list[str] = []
        self.numeric_columns: list[str] = []
        self.categorical_columns: list[str] = []

        self.is_fitted = False

    def fit(self, frame: pd.DataFrame) -> "DatasetPreprocessor":
        """Learn preprocessing parameters from training data."""

        # Invalidate previous fitted state before attempting a new fit.
        self.is_fitted = False
        self.transformer = None
        self.feature_columns = []
        self.numeric_columns = []
        self.categorical_columns = []

        self._validate_dataframe(frame, fitting=True)

        training_data = self._prepare_rows(frame)

        if training_data.empty:
            raise ValueError(
                "No training rows remain after preprocessing rules."
            )

        self.feature_columns = [
            column
            for column in frame.columns
            if column != self.config.target_column
        ]

        if not self.feature_columns:
            raise ValueError("Dataset contains no feature columns.")

        features = training_data[self.feature_columns].copy()

        self.numeric_columns = (
            features.select_dtypes(include=["number"]).columns.tolist()
        )

        self.categorical_columns = [
            column
            for column in self.feature_columns
            if column not in self.numeric_columns
        ]

        self._validate_feature_types(features)
        self._validate_category_limits(features)

        transformers = []

        if self.numeric_columns:
            transformers.append(
                (
                    "numeric",
                    self._build_numeric_pipeline(),
                    self.numeric_columns,
                )
            )

        if self.categorical_columns:
            transformers.append(
                (
                    "categorical",
                    self._build_categorical_pipeline(),
                    self.categorical_columns,
                )
            )

        self.transformer = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=True,
        )

        self.transformer.fit(features)

        self.is_fitted = True

        return self

    
    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """
        Apply learned transformations without refitting.

        Inference preserves duplicate input records so that
        output rows remain aligned with input records.
        """
        return self._transform(frame, remove_duplicates=False)

    def _transform(
        self,
        frame: pd.DataFrame,
        remove_duplicates: bool,
    ) -> pd.DataFrame:
        """Apply the fitted pipeline with controlled row handling."""

        if not self.is_fitted or self.transformer is None:
            raise RuntimeError(
                "Preprocessor has not been fitted. Call fit() first."
            )

        self._validate_dataframe(frame, fitting=False)

        prepared = self._prepare_rows(
            frame,
            remove_duplicates=remove_duplicates,
        )

        features = prepared[self.feature_columns].copy()

        transformed = self.transformer.transform(features)

        feature_names = self.transformer.get_feature_names_out()

        result = pd.DataFrame(
            transformed,
            columns=feature_names,
            index=prepared.index,
        )

        if self.config.target_column is not None:
            if self.config.target_column in prepared.columns:
                result[self.config.target_column] = (
                    prepared[self.config.target_column].copy()
                )

        return result

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and return its prepared version."""

        self.fit(frame)

        return self._transform(
            frame,
            remove_duplicates=True,
        )


    def _build_numeric_pipeline(self) -> Pipeline:
        """Build the numerical feature transformation pipeline."""

        steps = []

        strategy = self._resolve_strategy(
            self.config.numeric_imputation_strategy
        )

        if strategy == MissingValueStrategy.IMPUTE_MEAN:
            steps.append(
                (
                    "imputer",
                    SimpleImputer(
                        strategy="mean",
                        keep_empty_features=True,
                    ),
                )
            )

        elif strategy == MissingValueStrategy.IMPUTE_MEDIAN:
            steps.append(
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True,
                    ),
                )
            )

        elif strategy == MissingValueStrategy.IMPUTE_MOST_FREQUENT:
            steps.append(
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True,
                    ),
                )
            )

        elif strategy == MissingValueStrategy.IMPUTE_CONSTANT:
            steps.append(
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value=self.config.fill_value,
                        keep_empty_features=True,
                    ),
                )
            )

        if self.config.scaling_strategy == ScalingStrategy.STANDARD:
            steps.append(("scaler", StandardScaler()))

        elif self.config.scaling_strategy == ScalingStrategy.MINMAX:
            steps.append(("scaler", MinMaxScaler()))

        elif self.config.scaling_strategy == ScalingStrategy.ROBUST:
            steps.append(("scaler", RobustScaler()))

        return Pipeline(steps=steps) if steps else Pipeline(
            steps=[("passthrough", "passthrough")]
        )

    def _build_categorical_pipeline(self) -> Pipeline:
        """Build the categorical feature transformation pipeline."""

        steps = []

        strategy = self._resolve_strategy(
            self.config.categorical_imputation_strategy
        )

        if strategy == MissingValueStrategy.IMPUTE_MEAN:
            raise ValueError(
                "Mean imputation is not valid for categorical features."
            )

        if strategy == MissingValueStrategy.IMPUTE_MEDIAN:
            raise ValueError(
                "Median imputation is not valid for categorical features."
            )

        if strategy == MissingValueStrategy.IMPUTE_MOST_FREQUENT:
            steps.append(
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True,
                    ),
                )
            )

        elif strategy == MissingValueStrategy.IMPUTE_CONSTANT:
            steps.append(
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value=self.config.fill_value,
                        keep_empty_features=True,
                    ),
                )
            )

        if self.config.encoding_strategy == EncodingStrategy.ONE_HOT:
            steps.append(
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                )
            )

        elif self.config.encoding_strategy == EncodingStrategy.ORDINAL:
            steps.append(
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                )
            )

        return Pipeline(steps=steps) if steps else Pipeline(
            steps=[("passthrough", "passthrough")]
        )

    def _resolve_strategy(
        self,
        strategy: MissingValueStrategy,
    ) -> MissingValueStrategy:
        """Resolve AUTO and global missing-value settings."""

        global_strategy = self.config.missing_value_strategy

        if global_strategy == MissingValueStrategy.KEEP:
            return MissingValueStrategy.KEEP

        if global_strategy == MissingValueStrategy.DROP_ROWS:
            return MissingValueStrategy.KEEP

        if global_strategy != MissingValueStrategy.AUTO:
            return global_strategy

        if strategy in (
            MissingValueStrategy.AUTO,
            MissingValueStrategy.DROP_ROWS,
        ):
            raise ValueError(
                "A valid numeric and categorical imputation strategy "
                "must be configured when global strategy is AUTO."
            )

        return strategy

    
    
    def _prepare_rows(
        self,
        frame: pd.DataFrame,
        remove_duplicates: bool = True,
    ) -> pd.DataFrame:
        """Apply configured row-level preparation rules."""

        prepared = frame.copy(deep=True)

        if remove_duplicates and self.config.drop_duplicate_rows:
            prepared = prepared.drop_duplicates()

        if self.config.missing_value_strategy == MissingValueStrategy.DROP_ROWS:
            columns_to_check = [
                column
                for column in prepared.columns
                if column != self.config.target_column
            ]

            if (
                self.config.target_column is not None
                and self.config.target_column in prepared.columns
            ):
                columns_to_check.append(self.config.target_column)

            prepared = prepared.dropna(subset=columns_to_check)

        return prepared



    def _validate_dataframe(
        self,
        frame: pd.DataFrame,
        fitting: bool,
    ) -> None:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if frame.empty:
            raise ValueError("Input dataset is empty.")

        if not all(isinstance(column, str) for column in frame.columns):
            raise ValueError("All column names must be strings.")

        if not frame.columns.is_unique:
            raise ValueError("Duplicate column names are not supported.")

        if self.config.target_column is not None and fitting:
            if self.config.target_column not in frame.columns:
                raise ValueError(
                    f"Target column '{self.config.target_column}' "
                    "was not found."
                )

        if not fitting and self.feature_columns:
            missing = [
                column
                for column in self.feature_columns
                if column not in frame.columns
            ]

            unexpected = [
                column
                for column in frame.columns
                if column not in self.feature_columns
                and column != self.config.target_column
            ]

            if missing:
                raise ValueError(
                    f"Missing expected feature columns: {missing}"
                )

            if unexpected:
                raise ValueError(
                    f"Unexpected feature columns: {unexpected}"
                )

    def _validate_feature_types(self, features: pd.DataFrame) -> None:
        unsupported = [
            column
            for column in self.feature_columns
            if column not in self.numeric_columns
            and column not in self.categorical_columns
        ]

        if unsupported:
            raise ValueError(
                f"Unsupported feature columns: {unsupported}"
            )

    def _validate_category_limits(self, features: pd.DataFrame) -> None:
        for column in self.categorical_columns:
            unique_count = features[column].nunique(dropna=True)

            if unique_count > self.config.max_categories:
                raise ValueError(
                    f"Column '{column}' contains {unique_count} "
                    f"categories, exceeding the configured limit of "
                    f"{self.config.max_categories}."
                )
