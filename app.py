import time
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from graph.workflow import run_research_workflow
from config.settings import DEMO_MODE, LIVE_SEARCH_ENABLED, REPORTS_DIR
from tools.pdf_exporter import markdown_to_pdf
from tools.report_artifacts import (
    build_manifest,
    export_pdf_report,
    load_latest_manifest,
    save_manifest,
    save_markdown_report,
)


DEFAULT_TOPIC = "Stuttering Events Detection Using AI"


st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🧠",
    layout="wide",
)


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


def convert_report_to_pdf(markdown_path: Path) -> Path | None:
    pdf_path = markdown_path.with_suffix(".pdf")

    try:
        markdown_to_pdf(markdown_path, pdf_path)
        return pdf_path
    except Exception as e:
        st.warning(f"PDF export failed: {e}")
        return None


def render_metric_cards(state: dict, elapsed: float | None = None):
    col1, col2, col3, col4, col5, col6, col7, col8 = st.columns(8)

    col1.metric("Status", state.get("status", "unknown"))
    col2.metric("Sources", len(state.get("classified_sources", [])))
    col3.metric("Entities", len(state.get("entities", [])))
    col4.metric("Evidence", len(state.get("evidence_table", [])))
    col5.metric("Themes", len(state.get("organized_findings", [])))
    col6.metric("Critic", state.get("critic_score", "N/A"))
    col7.metric("Revisions", state.get("revision_count", 0))

    if elapsed is not None:
        col8.metric("Runtime", f"{elapsed:.1f}s")
    else:
        col8.metric("Runtime", "N/A")


def infer_domain_from_source(src: dict) -> str:
    title = (src.get("title", "") + " " + src.get("content", "")[:500]).lower()
    url = src.get("url", "").lower()

    if any(term in title for term in ["clinical", "therapy", "fluency", "stutter", "disfluency"]):
        return "clinical AI / speech fluency"
    if any(term in title for term in ["speech", "audio", "acoustic", "wav2vec", "whisper", "asr"]):
        return "speech processing"
    if any(term in title for term in ["bert", "nlp", "language model", "transformer"]):
        return "NLP / transformer models"
    if any(term in title + url for term in ["dataset", "sep-28k", "fluencybank", "uclass", "corpus"]):
        return "dataset / benchmark"
    return "AI research"


def render_sources(state: dict):
    sources = state.get("classified_sources", [])

    if not sources:
        st.info("No sources available.")
        return

    rows = []
    for i, src in enumerate(sources, start=1):
        rows.append({
            "#": i,
            "Title": src.get("title", "Untitled"),
            "URL": src.get("url", ""),
            "Type": src.get("category", "unknown"),
            "Source Type": src.get("source_type", ""),
            "Domain": src.get("domain", infer_domain_from_source(src)),
            "Credibility": src.get("credibility_score", src.get("source_quality_score", "")),
            "Reason": src.get("classification_reason", ""),
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_source_classification(state: dict):
    rows = state.get("source_classification_table", [])
    if not rows:
        st.info("No source classification table available.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_evidence_table(state: dict):
    rows = state.get("evidence_table", [])
    if not rows:
        st.info("No evidence table available.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_agent_execution_summary(state: dict):
    rows = state.get("agent_execution_summary", [])
    if not rows:
        st.info("No agent execution summary available.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_preflight(state: dict):
    preflight = state.get("preflight", {})
    rows = preflight.get("checks", [])
    if not rows:
        st.info("No preflight checks available.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_artifact_status(report_path: Path | None, pdf_path: Path | None):
    rows = [
        {"Artifact": "Markdown", "Path": str(report_path or ""), "Available": bool(report_path and report_path.exists())},
        {"Artifact": "PDF", "Path": str(pdf_path or ""), "Available": bool(pdf_path and pdf_path.exists())},
        {"Artifact": "Latest Manifest", "Path": str(REPORTS_DIR / "latest_run_manifest.json"), "Available": (REPORTS_DIR / "latest_run_manifest.json").exists()},
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_entities(state: dict):
    entities = state.get("entities", [])

    if not entities:
        st.info("No entities available.")
        return

    rows = []
    for ent in entities:
        rows.append({
            "Entity": ent.get("entity", ent.get("text", "")),
            "Type": ent.get("type", ent.get("label", "")),
            "Frequency": ent.get("frequency", ""),
            "Evidence": ent.get("evidence_snippet", ""),
            "Source": ent.get("source_url", "") or ", ".join(ent.get("source_urls", [])[:1]),
            "Confidence": ent.get("confidence", ""),
            "Source Count": len(ent.get("source_urls", [])),
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_stuttering_event_check(state: dict):
    entities = state.get("entities", [])
    report = state.get("final_report") or state.get("draft", "")
    combined = (report + " " + " ".join(str(e.get("text", "")) for e in entities)).lower()

    checks = {
        "Repetitions": "repetition" in combined or "repetitions" in combined,
        "Prolongations": "prolongation" in combined or "prolongations" in combined,
        "Blocks": "block" in combined or "blocks" in combined,
        "Interjections": "interjection" in combined or "interjections" in combined,
        "SEP-28k": "sep-28k" in combined or "sep28k" in combined,
        "FluencyBank": "fluencybank" in combined or "fluency bank" in combined,
        "UCLASS": "uclass" in combined,
        "wav2vec": "wav2vec" in combined,
        "Whisper": "whisper" in combined,
        "BERT": "bert" in combined,
        "F1 / Accuracy / AUC": any(x in combined for x in ["f1", "accuracy", "auc"]),
    }

    rows = [{"Requirement": key, "Detected": "✅" if value else "⚠️"} for key, value in checks.items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_findings(state: dict):
    findings = state.get("organized_findings", [])

    if not findings:
        st.info("No organized findings available.")
        return

    for idx, item in enumerate(findings, start=1):
        with st.expander(f"Theme {idx}: {item.get('theme', 'Research Theme')}", expanded=idx == 1):
            st.markdown("**Findings:**")
            for finding in item.get("findings", []):
                st.markdown(f"- {finding}")

            st.markdown("**Supporting Sources:**")
            st.write(item.get("supporting_sources", []))

            st.markdown("**Entities:**")
            st.write(item.get("entities", []))

            if item.get("browser_evidence"):
                st.markdown("**Browser Evidence:**")
                st.write(item.get("browser_evidence"))

            if item.get("retrieval_evidence"):
                st.markdown("**Vector Retrieval Evidence:**")
                st.write(item.get("retrieval_evidence"))

            if item.get("limitations_or_gaps"):
                st.markdown("**Limitations / Gaps:**")
                st.write(item.get("limitations_or_gaps"))


def render_browser_results(state: dict):
    browser_results = state.get("browser_results", [])

    if not browser_results:
        st.info("No browser results available.")
        return

    for idx, item in enumerate(browser_results, start=1):
        action = item.get("action", "browser_action")
        data = item.get("extracted_data", {})

        with st.expander(f"Browser Action {idx}: {action}", expanded=idx == 1):
            st.write("URL:", item.get("url", ""))
            st.write("Error:", data.get("error", ""))

            if action == "browser_search":
                st.write("Query:", data.get("query", ""))
                st.write("Fallback used:", data.get("fallback_used", ""))
                st.json(data.get("results", []))
            else:
                st.write("Title:", data.get("title", ""))
                st.write("Headings:")
                st.write(data.get("headings", []))
                st.write("Links extracted:", len(data.get("links", [])))
                st.text_area(
                    "Text preview",
                    data.get("text_preview", "")[:2000],
                    height=180,
                    key=f"browser_preview_{idx}",
                )


def render_vector_results(state: dict):
    retrieval_results = state.get("retrieval_results", [])

    if not retrieval_results:
        st.info("No vector retrieval results available.")
        return

    for idx, item in enumerate(retrieval_results, start=1):
        metadata = item.get("metadata", {})
        document = item.get("document", "")

        with st.expander(f"Retrieved Document {idx}: {metadata.get('title', 'Untitled')}", expanded=idx == 1):
            st.write("URL:", metadata.get("url", ""))
            st.write("Category:", metadata.get("category", ""))
            st.write("Relevance:", metadata.get("relevance", ""))
            st.write("Distance:", item.get("distance", None))
            st.text_area(
                "Document preview",
                document[:2000],
                height=180,
                key=f"retrieval_preview_{idx}",
            )


def render_mcp_results(state: dict):
    mcp_results = state.get("mcp_results", {})

    if not mcp_results:
        st.info("No MCP results available.")
        return

    st.subheader("Available MCP-like Tools")
    tools = mcp_results.get("tools", {}).get("tools", [])
    st.json(tools)

    st.subheader("MCP Browser Tool Result")
    st.json(mcp_results.get("browser_result", {}))

    st.subheader("MCP Chroma Query Result")
    st.json(mcp_results.get("chroma_result", {}))


def render_illustrations(state: dict):
    illustrations = state.get("illustrations", [])

    if not illustrations:
        st.info("No illustrations generated yet.")
        return

    for item in illustrations:
        image_path = item.get("image_path", "")
        st.markdown(f"**{item.get('type', 'diagram')}**")
        st.caption(item.get("prompt", ""))

        if image_path and Path(image_path).exists():
            st.image(image_path)
        else:
            st.warning(f"Image not found: {image_path}")


def render_logs(state: dict):
    logs = state.get("logs", [])

    if not logs:
        st.info("No logs available.")
        return

    for log in logs:
        st.markdown(f"- {log}")


def render_transformer_evidence(state: dict):
    config = state.get("transformer_config", {})

    if not config:
        st.info("No model/runtime evidence available.")
        return

    st.json(config)


def render_report_downloads(report_path: Path | None, pdf_path: Path | None):
    if report_path and report_path.exists():
        st.download_button(
            label="⬇️ Download Markdown Report",
            data=report_path.read_bytes(),
            file_name=report_path.name,
            mime="text/markdown",
        )

    if pdf_path and pdf_path.exists():
        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_path.read_bytes(),
            file_name=pdf_path.name,
            mime="application/pdf",
        )


st.title("🧠 Multi-Agent Research Assistant")
st.caption("LangGraph + Ollama + Mixtral MoE + Playwright + ChromaDB + MCP-like Tool Wrapper")

with st.sidebar:
    st.header("Competition Run Settings")

    topic = st.text_area(
        "Research Topic",
        value=DEFAULT_TOPIC,
        height=120,
        help="Official competition topic: Stuttering Events Detection Using AI",
    )

    demo_mode_selected = st.checkbox(
        "Demo Mode",
        value=DEMO_MODE,
        help="Fast deterministic mode is controlled by DEMO_MODE in the environment. Current run uses the loaded environment value.",
    )
    st.caption(f"Loaded settings: DEMO_MODE={DEMO_MODE}, LIVE_SEARCH_ENABLED={LIVE_SEARCH_ENABLED}")

    st.markdown("### Required Output")
    st.markdown(
        """
        - Research Report PDF/Markdown
        - Minimum 10 classified sources
        - NER table
        - AI-generated illustration
        - Pipeline execution log
        - 10-minute presentation evidence
        """
    )

    st.markdown("### Expected Topic Coverage")
    st.markdown(
        """
        - Stuttering event types
        - SEP-28k / FluencyBank / UCLASS
        - wav2vec / Whisper / BERT
        - CNNs / HMMs / Transformers
        - F1 / Accuracy / AUC
        """
    )

    run_button = st.button("🚀 Run Competition Pipeline", type="primary")
    load_latest_button = st.button("Load Latest Manifest")


if "state" not in st.session_state:
    st.session_state.state = None

if "report_path" not in st.session_state:
    st.session_state.report_path = None

if "pdf_path" not in st.session_state:
    st.session_state.pdf_path = None

if "elapsed" not in st.session_state:
    st.session_state.elapsed = None

if "manifest" not in st.session_state:
    st.session_state.manifest = None


if load_latest_button:
    manifest = load_latest_manifest()
    if manifest:
        st.session_state.manifest = manifest
        markdown_path = Path(manifest.get("markdown_path", ""))
        pdf_path = Path(manifest.get("pdf_path", ""))
        st.session_state.report_path = markdown_path if markdown_path.exists() else None
        st.session_state.pdf_path = pdf_path if pdf_path.exists() else None
        final_report = markdown_path.read_text(encoding="utf-8") if markdown_path.exists() else ""
        st.session_state.state = {
            "topic": manifest.get("topic", DEFAULT_TOPIC),
            "status": manifest.get("status", "loaded_manifest"),
            "classified_sources": [],
            "entities": [],
            "evidence_table": [],
            "organized_findings": [],
            "browser_results": [],
            "retrieval_results": [],
            "mcp_results": {},
            "illustrations": [{"image_path": path, "type": "manifest_image"} for path in manifest.get("images", [])],
            "transformer_config": manifest.get("models_used", {}),
            "agent_execution_summary": [],
            "preflight": {},
            "draft": final_report,
            "final_report": final_report,
            "critic_score": "N/A",
            "revision_count": 0,
            "logs": ["Streamlit: loaded latest manifest and report artifact."],
        }
        st.success("Loaded latest manifest/report artifact.")
    else:
        st.warning("No latest manifest found.")


if run_button:
    if not topic.strip():
        st.error("Please enter a research topic.")
    else:
        progress = st.progress(0)
        status_box = st.empty()

        try:
            status_box.info("Running LangGraph multi-agent competition workflow...")
            progress.progress(10)

            start_time = time.time()
            state = run_research_workflow(topic.strip())
            elapsed = time.time() - start_time

            progress.progress(80)
            final_report = state.get("final_report") or state.get("draft", "")

            report_path = None
            pdf_path = None

            if final_report:
                status_box.info("Saving Markdown and PDF reports...")
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                report_path = save_markdown_report(final_report, topic.strip(), timestamp=timestamp)
                pdf_path = export_pdf_report(report_path, state.get("logs", []))
                manifest = build_manifest(
                    state=state,
                    markdown_path=report_path,
                    pdf_path=pdf_path,
                    duration_seconds=elapsed,
                    timestamp=timestamp,
                )
                save_manifest(manifest, timestamp=timestamp)
                st.session_state.manifest = manifest

            progress.progress(100)
            status_box.success(f"Pipeline completed in {elapsed:.1f} seconds.")

            st.session_state.state = state
            st.session_state.report_path = report_path
            st.session_state.pdf_path = pdf_path
            st.session_state.elapsed = elapsed

        except Exception as e:
            progress.progress(100)
            status_box.error(f"Pipeline failed: {e}")
            fallback_state = {
                "topic": topic.strip() or DEFAULT_TOPIC,
                "status": "streamlit_failed",
                "raw_sources": [],
                "classified_sources": [],
                "entities": [],
                "source_classification_table": [],
                "evidence_table": [],
                "agent_execution_summary": [],
                "preflight": {},
                "organized_findings": [],
                "browser_results": [],
                "retrieval_results": [],
                "mcp_results": {},
                "illustrations": [],
                "transformer_config": {},
                "draft": "",
                "final_report": "",
                "critic_score": "N/A",
                "revision_count": 0,
                "logs": [f"Streamlit: pipeline failed with {type(e).__name__}: {e}"],
            }
            st.session_state.state = fallback_state
            st.session_state.report_path = None
            st.session_state.pdf_path = None
            st.session_state.elapsed = None


state = st.session_state.state

if state:
    st.divider()
    render_metric_cards(state, st.session_state.elapsed)

    report_path = st.session_state.report_path
    pdf_path = st.session_state.pdf_path

    st.markdown("### Downloads")
    render_report_downloads(report_path, pdf_path)

    tabs = st.tabs(
        [
            "Final Report",
            "Competition Checklist",
            "Agent Execution Summary",
            "Sources",
            "Source Classification",
            "Evidence Table",
            "Entities",
            "Findings",
            "Browser / LAM",
            "ChromaDB",
            "MCP",
            "Illustrations",
            "Logs",
            "Model Evidence",
            "Downloads",
            "Preflight",
        ]
    )

    with tabs[0]:
        final_report = state.get("final_report") or state.get("draft", "")
        st.markdown(final_report)

    with tabs[1]:
        st.subheader("Official Topic Coverage Check")
        render_stuttering_event_check(state)

        st.subheader("Required Output Status")
        output_rows = [
            {
                "Output": "Research Report",
                "Status": "✅" if state.get("final_report") or state.get("draft") else "⚠️",
            },
            {
                "Output": "Minimum 10 Sources",
                "Status": "✅" if len(state.get("classified_sources", [])) >= 10 else "⚠️",
            },
            {
                "Output": "NER Output",
                "Status": "✅" if len(state.get("entities", [])) > 0 else "⚠️",
            },
            {
                "Output": "AI Illustration",
                "Status": "✅" if len(state.get("illustrations", [])) > 0 else "⚠️",
            },
            {
                "Output": "Pipeline Logs",
                "Status": "✅" if len(state.get("logs", [])) > 0 else "⚠️",
            },
            {
                "Output": "Critic Approved",
                "Status": "✅" if state.get("status") in ["approved", "illustrations_completed"] else "⚠️",
            },
        ]

        st.dataframe(pd.DataFrame(output_rows), use_container_width=True, hide_index=True)

    with tabs[2]:
        render_agent_execution_summary(state)

    with tabs[3]:
        render_sources(state)

    with tabs[4]:
        render_source_classification(state)

    with tabs[5]:
        render_evidence_table(state)

    with tabs[6]:
        render_entities(state)

    with tabs[7]:
        render_findings(state)

    with tabs[8]:
        render_browser_results(state)

    with tabs[9]:
        render_vector_results(state)

    with tabs[10]:
        render_mcp_results(state)

    with tabs[11]:
        render_illustrations(state)

    with tabs[12]:
        render_logs(state)

    with tabs[13]:
        render_transformer_evidence(state)

    with tabs[14]:
        render_artifact_status(report_path, pdf_path)
        render_report_downloads(report_path, pdf_path)
        if st.session_state.manifest:
            st.subheader("Run Manifest")
            st.json(st.session_state.manifest)

    with tabs[15]:
        render_preflight(state)

else:
    st.info("Enter the competition topic and click Run Competition Pipeline.")
