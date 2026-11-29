
from collections import Counter

import numpy as np
import pandas as pd

from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler


class ImbalanceHandlingService:
    """Analyze and handle class imbalance in classification datasets."""

    SUPPORTED_METHODS = (
        "random_over",
        "random_under",
        "smote",
    )

    SEVERITY_THRESHOLDS = {
        "balanced": 1.5,
        "mild": 3.0,
        "moderate": 10.0,
    }

    def analyze_class_distribution(self, y) -> dict:
        """Analyze class counts, percentages and imbalance ratio."""

        if isinstance(y, (pd.DataFrame, pd.Series)):
            values = y.to_numpy()
        else:
            values = np.asarray(y)

        if values.ndim != 1:
            raise ValueError("Target must be a one-dimensional array.")

        if len(values) < 2:
            raise ValueError("Target must contain at least two samples.")

        if pd.isna(values).any():
            raise ValueError("Target must not contain missing values.")

        counts = Counter(values.tolist())

        if len(counts) < 2:
            raise ValueError(
                "Classification target must contain at least two classes."
            )

        ordered_counts = sorted(
            counts.items(),
            key=lambda item: (-item[1], str(item[0])),
        )

        total_samples = len(values)
        majority_count = ordered_counts[0][1]
        minority_count = ordered_counts[-1][1]

        distribution = [
            {
                "class": self._python_value(label),
                "count": int(count),
                "percentage": float(count / total_samples * 100),
            }
            for label, count in ordered_counts
        ]

        imbalance_ratio = float(majority_count / minority_count)

        return {
            "total_samples": int(total_samples),
            "number_of_classes": int(len(counts)),
            "class_distribution": distribution,
            "majority_class": self._python_value(ordered_counts[0][0]),
            "minority_class": self._python_value(ordered_counts[-1][0]),
            "majority_count": int(majority_count),
            "minority_count": int(minority_count),
            "imbalance_ratio": imbalance_ratio,
        }

    def detect_imbalance(
        self,
        y,
        threshold: float = 1.5,
    ) -> dict:
        """Detect imbalance and assign a severity level."""

        if not isinstance(threshold, (int, float)):
            raise ValueError("Threshold must be numeric.")

        if not np.isfinite(threshold) or threshold < 1:
            raise ValueError("Threshold must be finite and at least 1.")

        report = self.analyze_class_distribution(y)
        ratio = report["imbalance_ratio"]

        if ratio <= self.SEVERITY_THRESHOLDS["balanced"]:
            severity = "balanced"
        elif ratio <= self.SEVERITY_THRESHOLDS["mild"]:
            severity = "mild"
        elif ratio <= self.SEVERITY_THRESHOLDS["moderate"]:
            severity = "moderate"
        else:
            severity = "severe"

        report.update({
            "is_imbalanced": bool(ratio > threshold),
            "detection_threshold": float(threshold),
            "severity": severity,
        })

        return report

    def resample(
        self,
        X,
        y,
        method: str = "random_over",
        random_state: int = 42,
        sampling_strategy="auto",
        k_neighbors: int = 5,
    ) -> tuple:
        """Resample a training dataset using the selected method."""

        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported resampling method '{method}'. "
                f"Supported methods: {self.SUPPORTED_METHODS}"
            )

        if isinstance(X, pd.DataFrame):
            feature_names = X.columns
            X_values = X.to_numpy()
            preserve_dataframe = True
        else:
            X_values = np.asarray(X)
            feature_names = None
            preserve_dataframe = False

        if isinstance(y, (pd.DataFrame, pd.Series)):
            y_values = y.to_numpy()
        else:
            y_values = np.asarray(y)

        if X_values.ndim != 2:
            raise ValueError("Features must be a two-dimensional array.")

        if y_values.ndim != 1:
            raise ValueError("Target must be a one-dimensional array.")

        if len(X_values) != len(y_values):
            raise ValueError(
                "Features and target must contain the same number of rows."
            )

        if len(y_values) < 2:
            raise ValueError("At least two samples are required.")

        if pd.isna(X_values).any() or pd.isna(y_values).any():
            raise ValueError(
                "Features and target must not contain missing values."
            )

        before = self.analyze_class_distribution(y_values)

        if method == "random_over":
            sampler = RandomOverSampler(
                sampling_strategy=sampling_strategy,
                random_state=random_state,
            )

        elif method == "random_under":
            sampler = RandomUnderSampler(
                sampling_strategy=sampling_strategy,
                random_state=random_state,
            )

        else:
            if not isinstance(k_neighbors, int) or k_neighbors < 1:
                raise ValueError("k_neighbors must be a positive integer.")

            if not np.issubdtype(X_values.dtype, np.number):
                raise ValueError("SMOTE requires numeric feature values.")

            if not np.isfinite(X_values).all():
                raise ValueError("SMOTE requires finite feature values.")

            if before["minority_count"] <= k_neighbors:
                raise ValueError(
                    f"SMOTE requires at least {k_neighbors + 1} "
                    "samples in every minority class."
                )

            sampler = SMOTE(
                sampling_strategy=sampling_strategy,
                random_state=random_state,
                k_neighbors=k_neighbors,
            )

        X_resampled, y_resampled = sampler.fit_resample(
            X_values,
            y_values,
        )

        if preserve_dataframe:
            X_resampled = pd.DataFrame(
                X_resampled,
                columns=feature_names,
            )

        after = self.analyze_class_distribution(y_resampled)

        report = {
            "method": method,
            "random_state": int(random_state),
            "original_distribution": before,
            "resampled_distribution": after,
            "original_samples": int(len(y_values)),
            "resampled_samples": int(len(y_resampled)),
            "samples_added": int(len(y_resampled) - len(y_values)),
        }

        return X_resampled, y_resampled, report

    @staticmethod
    def _python_value(value):
        """Convert NumPy scalar values into JSON-compatible values."""

        if isinstance(value, np.generic):
            return value.item()

        return value
