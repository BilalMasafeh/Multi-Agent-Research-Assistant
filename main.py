import argparse
import warnings
import gc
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


warnings.filterwarnings("ignore", category=ResourceWarning)
warnings.filterwarnings("ignore", message="unclosed.*")


DEFAULT_TOPIC = TOPIC_DEFAULT


def save_report(markdown_text: str, topic: str) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_topic = "".join(
        char.lower() if char.isalnum() else "_"
        for char in topic[:70]
    ).strip("_")

    filename = f"report_{safe_topic}_{timestamp}.md"
    output_path = REPORTS_DIR / filename

    output_path.write_text(markdown_text, encoding="utf-8")
    return output_path


def export_pdf(markdown_path: Path) -> Path | None:
    pdf_path = markdown_path.with_suffix(".pdf")

    try:
        markdown_to_pdf(markdown_path, pdf_path)
        return pdf_path
    except Exception as e:
        print(f"PDF export failed: {e}")
        return None


def print_summary(state: dict):
    print("\n========== FINAL PIPELINE SUMMARY ==========")
    print("Topic:", state.get("topic"))
    print("Status:", state.get("status"))
    print("Raw sources:", len(state.get("raw_sources", [])))
    print("Classified sources:", len(state.get("classified_sources", [])))
    print("Entities:", len(state.get("entities", [])))
    print("Themes:", len(state.get("organized_findings", [])))
    print("Critic score:", state.get("critic_score"))
    print("Revision count:", state.get("revision_count"))
    print("Evidence claims:", len(state.get("evidence_table", [])))
    print("Total duration seconds:", state.get("total_duration_seconds"))

    print("\nModel / Runtime Evidence:")
    transformer_config = state.get("transformer_config", {})
    for key, value in transformer_config.items():
        print(f"- {key}: {value}")

    print("\nSource List:")
    for i, source in enumerate(state.get("classified_sources", [])[:15], start=1):
        print(f"[{i}] {source.get('title', 'Untitled')}")
        print(f"    URL: {source.get('url', '')}")
        print(
            f"    Type/Category: {source.get('category', 'unknown')} | "
            f"Relevance: {source.get('relevance', 'unknown')} | "
            f"Score: {source.get('relevance_score', 'unknown')}"
        )

    print("\nNER Output:")
    for entity in state.get("entities", [])[:25]:
        print(
            f"- {entity.get('text')} "
            f"({entity.get('label')}) "
            f"freq={entity.get('frequency')}"
        )

    print("\nBrowser / LAM Results:")
    browser_results = state.get("browser_results", [])
    print(f"Browser results count: {len(browser_results)}")
    for item in browser_results[:3]:
        print(f"- Action: {item.get('action')}, URL: {item.get('url', '')}")

    print("\nChromaDB Retrieval:")
    retrieval_results = state.get("retrieval_results", [])
    print(f"Retrieved documents: {len(retrieval_results)}")
    for item in retrieval_results[:3]:
        metadata = item.get("metadata", {})
        print(f"- {metadata.get('title', 'Untitled')} | {metadata.get('url', '')}")

    print("\nMCP Evidence:")
    mcp_results = state.get("mcp_results", {})
    if mcp_results:
        tools = mcp_results.get("tools", {}).get("tools", [])
        tool_names = [tool.get("name") for tool in tools]
        print("Available MCP-like tools:", tool_names)
        print("Browser tool ok:", mcp_results.get("browser_result", {}).get("ok"))
        print("Chroma tool ok:", mcp_results.get("chroma_result", {}).get("ok"))
    else:
        print("No MCP evidence available.")

    print("\nIllustrations:")
    for item in state.get("illustrations", []):
        print(f"- {item.get('type')}: {item.get('image_path')}")

    print("\nLogs:")
    for log in state.get("logs", []):
        print("-", log)

    print("\nAgent Execution Summary:")
    for row in state.get("agent_execution_summary", []):
        print(
            f"- {row.get('agent')}: {row.get('status')} "
            f"({row.get('duration_seconds')}s) {row.get('error', '')}"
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

    print("Starting LangGraph Multi-Agent Research Assistant...")
    print("Official Competition Topic:", args.topic)

    started = datetime.now().strftime("%Y%m%d_%H%M%S")
    state = run_research_workflow(args.topic)

    final_report = state.get("final_report") or state.get("draft", "")
    report_path = None
    pdf_path = None

    if final_report:
        report_path = save_markdown_report(final_report, args.topic, timestamp=started)
        print(f"\nReport saved to: {report_path}")

        pdf_path = export_pdf_report(report_path, state.get("logs", []))
        if pdf_path:
            print(f"PDF saved to: {pdf_path}")
        else:
            print("PDF not available; Markdown was saved.")
    else:
        print("\nWarning: no final report generated.")

    manifest = build_manifest(
        state=state,
        markdown_path=report_path,
        pdf_path=pdf_path,
        duration_seconds=state.get("total_duration_seconds"),
        timestamp=started,
    )
    manifest_path = save_manifest(manifest, timestamp=started)
    print(f"Run manifest saved to: {manifest_path}")
    print(f"Latest manifest saved to: {REPORTS_DIR / 'latest_run_manifest.json'}")

    print_summary(state)

    gc.collect()


if __name__ == "__main__":
    main()
