
from pathlib import Path

from src.nexus.agents.base import BaseAgent
from src.nexus.core.config import get_settings
from src.nexus.schemas.agent import AgentName
from src.nexus.services.report_manager import ReportManager


class ReportingAgent(BaseAgent):
    """Generate reports from NEXUS workflow results."""

    agent_name = AgentName.REPORTING
    supported_task_types = ("generate_report", "create_report")

    def __init__(
        self,
        report_manager=None,
        output_directory: str | Path | None = None,
    ):
        settings = get_settings()

        self.report_manager = report_manager or ReportManager()
        self.output_directory = Path(
            output_directory
            if output_directory is not None
            else settings.ARTIFACTS_DIR / "reports"
        ).expanduser().resolve()

    def process(self, input_data: dict) -> dict:
        if not isinstance(input_data, dict):
            raise ValueError("Reporting input must be a dictionary.")

        workflow_results = input_data.get("workflow_results")

        if not isinstance(workflow_results, dict) or not workflow_results:
            raise ValueError(
                "A non-empty workflow_results dictionary is required."
            )

        report_name = input_data.get(
            "report_name",
            "NEXUS Workflow Report",
        )

        formats = input_data.get(
            "formats",
            ["json", "markdown"],
        )

        result = self.report_manager.generate(
            workflow_results=workflow_results,
            output_directory=self.output_directory,
            report_name=report_name,
            formats=formats,
        )

        return {
            "agent_status": "reporting_completed",
            **result,
        }
