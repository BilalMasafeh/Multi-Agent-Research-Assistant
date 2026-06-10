import argparse
import gc
import logging
from pathlib import Path
from datetime import datetime

from graph.workflow import run_research_workflow
from config.settings import REPORTS_DIR, TOPIC_DEFAULT
from tools.pdf_exporter import markdown_to_pdf
from tools.report_artifacts import (
    build_manifest,
    export_pdf_report,
    save_manifest,
    save_markdown_report,
)


Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/run.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


DEFAULT_TOPIC = TOPIC_DEFAULT


def export_pdf(markdown_path: Path) -> Path | None:
    pdf_path = markdown_path.with_suffix(".pdf")

    try:
        markdown_to_pdf(markdown_path, pdf_path)
        return pdf_path
    except Exception as e:
        logger.warning("PDF export failed: %s", e)
        return None


def print_summary(state: dict):
    logger.info("\n========== FINAL PIPELINE SUMMARY ==========")
    logger.info("Topic: %s", state.get("topic"))
    logger.info("Status: %s", state.get("status"))
    logger.info("Raw sources: %s", len(state.get("raw_sources", [])))
    logger.info("Classified sources: %s", len(state.get("classified_sources", [])))
    logger.info("Entities: %s", len(state.get("entities", [])))
    logger.info("Themes: %s", len(state.get("organized_findings", [])))
    logger.info("Critic score: %s", state.get("critic_score"))
    logger.info("Revision count: %s", state.get("revision_count"))
    logger.info("Evidence claims: %s", len(state.get("evidence_table", [])))
    logger.info("Total duration seconds: %s", state.get("total_duration_seconds"))

    logger.info("\nModel / Runtime Evidence:")
    transformer_config = state.get("transformer_config", {})
    for key, value in transformer_config.items():
        logger.info("- %s: %s", key, value)

    logger.info("\nSource List:")
    for i, source in enumerate(state.get("classified_sources", [])[:15], start=1):
        logger.info("[%s] %s", i, source.get("title", "Untitled"))
        logger.info("    URL: %s", source.get("url", ""))
        logger.info(
            "    Type/Category: %s | Relevance: %s | Score: %s",
            source.get("category", "unknown"),
            source.get("relevance", "unknown"),
            source.get("relevance_score", "unknown"),
        )

    logger.info("\nNER Output:")
    for entity in state.get("entities", [])[:25]:
        logger.info(
            "- %s (%s) freq=%s",
            entity.get("text"),
            entity.get("label"),
            entity.get("frequency"),
        )

    logger.info("\nBrowser / LAM Results:")
    browser_results = state.get("browser_results", [])
    logger.info("Browser results count: %s", len(browser_results))
    for item in browser_results[:3]:
        logger.info("- Action: %s, URL: %s", item.get("action"), item.get("url", ""))

    logger.info("\nChromaDB Retrieval:")
    retrieval_results = state.get("retrieval_results", [])
    logger.info("Retrieved documents: %s", len(retrieval_results))
    for item in retrieval_results[:3]:
        metadata = item.get("metadata", {})
        logger.info("- %s | %s", metadata.get("title", "Untitled"), metadata.get("url", ""))

    logger.info("\nMCP Evidence:")
    mcp_results = state.get("mcp_results", {})
    if mcp_results:
        tools = mcp_results.get("tools", {}).get("tools", [])
        tool_names = [tool.get("name") for tool in tools]
        logger.info("Available MCP-like tools: %s", tool_names)
        logger.info("Browser tool ok: %s", mcp_results.get("browser_result", {}).get("ok"))
        logger.info("Chroma tool ok: %s", mcp_results.get("chroma_result", {}).get("ok"))
    else:
        logger.info("No MCP evidence available.")

    logger.info("\nIllustrations:")
    for item in state.get("illustrations", []):
        logger.info("- %s: %s", item.get("type"), item.get("image_path"))

    logger.info("\nLogs:")
    for log in state.get("logs", []):
        logger.info("- %s", log)

    logger.info("\nAgent Execution Summary:")
    for row in state.get("agent_execution_summary", []):
        logger.info(
            "- %s: %s (%ss) %s",
            row.get("agent"),
            row.get("status"),
            row.get("duration_seconds"),
            row.get("error", ""),
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run the Multi-Agent Research Assistant with LangGraph."
    )

    parser.add_argument(
        "--topic",
        type=str,
        default=DEFAULT_TOPIC,
        help="Research topic or question.",
    )

    args = parser.parse_args()

    logger.info("Starting LangGraph Multi-Agent Research Assistant...")
    logger.info("Official Competition Topic: %s", args.topic)

    started = datetime.now().strftime("%Y%m%d_%H%M%S")
    state = run_research_workflow(args.topic)

    final_report = state.get("final_report") or state.get("draft", "")
    report_path = None
    pdf_path = None

    if final_report:
        report_path = save_markdown_report(final_report, args.topic, timestamp=started)
        logger.info("\nReport saved to: %s", report_path)

        pdf_path = export_pdf_report(report_path, state.get("logs", []))
        if pdf_path:
            logger.info("PDF saved to: %s", pdf_path)
        else:
            logger.warning("PDF not available; Markdown was saved.")
    else:
        logger.warning("\nWarning: no final report generated.")

    manifest = build_manifest(
        state=state,
        markdown_path=report_path,
        pdf_path=pdf_path,
        duration_seconds=state.get("total_duration_seconds"),
        timestamp=started,
    )
    manifest_path = save_manifest(manifest, timestamp=started)
    logger.info("Run manifest saved to: %s", manifest_path)
    logger.info("Latest manifest saved to: %s", REPORTS_DIR / "latest_run_manifest.json")

    print_summary(state)

    # Explicitly release Mixtral model memory after pipeline completion
    gc.collect()


if __name__ == "__main__":
    main()
