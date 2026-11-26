import sys
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import json

from sklearn.datasets import load_wine, load_diabetes

from src.nexus.ml.workflow import MLWorkflow

OUTPUT_DIR = Path("artifacts/benchmarks")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_benchmark(name, dataset, target_column, task):
    print(f"\n{'=' * 60}")
    print(f"BENCHMARK: {name}")
    print("=" * 60)

    frame = dataset.frame.copy()

    print(f"Rows: {len(frame)}")
    print(f"Features: {len(frame.columns) - 1}")
    print(f"Task: {task}")

    workflow = MLWorkflow()

    result = workflow.run(
        frame=frame,
        target_column=target_column,
        task=task,
        artifact_dir="artifacts/models",
        test_size=0.2,
        random_state=42,
    )

    report = {
        "dataset": name,
        "task": task,
        "rows": len(frame),
        "features": len(frame.columns) - 1,
        "best_model": result["best_model_name"],
        "training_rows": result["training_rows"],
        "testing_rows": result["testing_rows"],
        "metrics": {
            model_name: model_result["metrics"]
            for model_name, model_result in result["results"].items()
        },
        "artifact_path": result["artifact_path"],
    }

    print(f"\nBest model: {report['best_model']}")

    for model_name, metrics in report["metrics"].items():
        print(f"\n{model_name}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value}")

    print(f"\nSaved model: {result['artifact_path']}")

    return report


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
        json.dumps(reports, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("REAL-WORLD BENCHMARK COMPLETED")
    print(f"Report: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()