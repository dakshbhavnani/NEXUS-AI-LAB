
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd


class ReportManager:
    """Generate and save structured NEXUS workflow reports."""

    SUPPORTED_FORMATS = ("json", "markdown")

    @staticmethod
    def generate(
        workflow_results: dict,
        output_directory: str | Path = "artifacts/reports",
        report_name: str = "NEXUS Workflow Report",
        formats: tuple[str, ...] | list[str] = ("json", "markdown"),
    ) -> dict:
        if not isinstance(workflow_results, dict) or not workflow_results:
            raise ValueError("Workflow results must be a non-empty dictionary.")

        if not isinstance(report_name, str) or not report_name.strip():
            raise ValueError("Report name must be a non-empty string.")

        if not formats or not isinstance(formats, (tuple, list)):
            raise ValueError("At least one report format is required.")

        formats = tuple(dict.fromkeys(formats))

        unsupported = set(formats) - set(
            ReportManager.SUPPORTED_FORMATS
        )

        if unsupported:
            raise ValueError(
                f"Unsupported report formats: {sorted(unsupported)}"
            )

        directory = Path(output_directory).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)

        report_id = uuid4().hex[:12]

        report = {
            "report_id": report_id,
            "report_name": report_name.strip(),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "workflow_results": ReportManager._to_json_safe(
                workflow_results
            ),
        }

        report_paths = {}

        for report_format in formats:
            extension = "md" if report_format == "markdown" else "json"
            destination = directory / f"nexus_report_{report_id}.{extension}"

            if report_format == "json":
                content = json.dumps(
                    report,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            else:
                content = ReportManager._to_markdown(report)

            ReportManager._write_atomic(destination, content)
            report_paths[report_format] = str(destination)

        return {
            "report_id": report_id,
            "report_name": report_name.strip(),
            "generated_at": report["generated_at"],
            "report_paths": report_paths,
            "formats": list(formats),
        }

    @staticmethod
    def _write_atomic(destination: Path, content: str) -> None:
        temporary = destination.with_name(
            f".{destination.name}.tmp"
        )

        try:
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _to_json_safe(value):
        if isinstance(value, dict):
            return {
                str(key): ReportManager._to_json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [
                ReportManager._to_json_safe(item)
                for item in value
            ]

        if isinstance(value, np.ndarray):
            return ReportManager._to_json_safe(value.tolist())

        if isinstance(value, (np.integer, np.floating, np.bool_)):
            return ReportManager._to_json_safe(value.item())

        if isinstance(value, float):
            return value if math.isfinite(value) else None

        if isinstance(value, (pd.DataFrame, pd.Series)):
            return ReportManager._to_json_safe(value.to_dict())

        if isinstance(value, (Path, datetime)):
            return str(value)

        if isinstance(value, Enum):
            return value.value

        if value is None or isinstance(value, (str, int, bool)):
            return value

        raise TypeError(
            f"Unsupported report value type: {type(value).__name__}"
        )

    @staticmethod
    def _to_markdown(report: dict) -> str:
        lines = [
            f"# {report['report_name']}",
            "",
            f"**Report ID:** {report['report_id']}",
            "",
            f"**Generated:** {report['generated_at']}",
            "",
            "---",
            "",
            "## Workflow Results",
            "",
        ]

        def render(value, depth=0):
            if isinstance(value, dict):
                for key, item in value.items():
                    heading = "#" * min(depth + 3, 6)
                    lines.append(
                        f"{heading} {str(key).replace('_', ' ').title()}"
                    )
                    lines.append("")
                    render(item, depth + 1)

            elif isinstance(value, list):
                if not value:
                    lines.extend(["- No data available", ""])
                else:
                    for item in value:
                        if isinstance(item, (dict, list)):
                            render(item, depth)
                        else:
                            lines.extend([f"- {item}", ""])

            else:
                lines.extend([f"{value}", ""])

        render(report["workflow_results"])

        return "\n".join(lines)
