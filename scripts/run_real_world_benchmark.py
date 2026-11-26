import sys
import json
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.datasets import load_wine, load_diabetes

from src.nexus.ml.workflow import MLWorkflow
from src.nexus.ml.cross_validator import CrossValidator


OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "benchmarks"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_benchmark(name, dataset, target_column, task):
    print(f"\n{'=' * 65}")
    print(f"BENCHMARK: {name}")
    print("=" * 65)

    frame = dataset.frame.copy()

    print(f"Rows: {len(frame)}")
    print(f"Features: {len(frame.columns) - 1}")
    print(f"Task: {task}")

    # ---------------------------------------------------------
    # 1. HOLDOUT EVALUATION AND MODEL ARTIFACT
    # ---------------------------------------------------------
    print("\n[1/2] Running holdout evaluation...")

    workflow = MLWorkflow()

    holdout_result = workflow.run(
        frame=frame,
        target_column=target_column,
        task=task,
        artifact_dir=MODEL_DIR,
        test_size=0.2,
        random_state=42,
    )

    holdout_report = {
        "best_model": holdout_result["best_model_name"],
        "training_rows": holdout_result["training_rows"],
        "testing_rows": holdout_result["testing_rows"],
        "metrics": {
            model_name: model_result["metrics"]
            for model_name, model_result
            in holdout_result["results"].items()
        },
        "artifact_path": str(holdout_result["artifact_path"]),
    }

    print(f"Holdout winner: {holdout_report['best_model']}")

    for model_name, metrics in holdout_report["metrics"].items():
        print(f"\n{model_name}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value}")

    print(f"\nSaved model: {holdout_report['artifact_path']}")

    # ---------------------------------------------------------
    # 2. CROSS-VALIDATION EVALUATION
    # ---------------------------------------------------------
    print("\n[2/2] Running 5-fold cross-validation...")

    validator = CrossValidator()

    cv_result = validator.evaluate(
        frame=frame,
        target_column=target_column,
        task=task,
        n_splits=5,
        random_state=42,
    )

    cv_report = {
        "n_splits": cv_result["n_splits"],
        "random_state": cv_result["random_state"],
        "scoring_metric": cv_result["scoring_metric"],
        "best_model": cv_result["best_model_name"],
        "folds": cv_result["folds"],
        "models": {
            model_name: {
                "fold_metrics": model_result["fold_metrics"],
                "mean_metrics": model_result["mean_metrics"],
                "std_metrics": model_result["std_metrics"],
                "error": model_result["error"],
            }
            for model_name, model_result
            in cv_result["results"].items()
        },
    }

    print(f"\nCross-validation winner: {cv_report['best_model']}")

    for model_name, model_result in cv_report["models"].items():
        print(f"\n{model_name}:")

        if model_result["error"]:
            print(f"  ERROR: {model_result['error']}")
            continue

        for metric, value in model_result["mean_metrics"].items():
            std = model_result["std_metrics"][metric]
            print(f"  {metric}: {value:.4f} (+/- {std:.4f})")

    # ---------------------------------------------------------
    # FINAL DATASET REPORT
    # ---------------------------------------------------------
    return {
        "dataset": name,
        "task": task,
        "rows": len(frame),
        "features": len(frame.columns) - 1,
        "holdout_evaluation": holdout_report,
        "cross_validation": cv_report,
    }


def main():
    wine = load_wine(as_frame=True)
    diabetes = load_diabetes(as_frame=True)

    reports = []

    reports.append(
        run_benchmark(
            name="Wine Classification",
            dataset=wine,
            target_column="target",
            task="classification",
        )
    )

    reports.append(
        run_benchmark(
            name="Diabetes Progression Regression",
            dataset=diabetes,
            target_column="target",
            task="regression",
        )
    )

    report_path = OUTPUT_DIR / "real_world_benchmark.json"

    report_path.write_text(
        json.dumps(reports, indent=4, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("REAL-WORLD BENCHMARK COMPLETED")
    print(f"Report: {report_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
