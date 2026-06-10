from typing import Dict, Any, List
from pathlib import Path
import logging

try:
    from graphviz import Digraph
except Exception:
    Digraph = None

from config.settings import GENERATED_IMAGES_DIR


logger = logging.getLogger(__name__)


def illustration_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Illustration Agent:
    - Generates local Graphviz figures relevant to the official competition topic:
      Stuttering Events Detection Using AI.
    - Produces an AI detection pipeline, event taxonomy, and evaluation workflow.
    - Inserts figures into the final report.
    """
    topic = state.get("topic", "Stuttering Events Detection Using AI")
    logs = state.get("logs", [])

    logs.append("Illustration Agent: generating stuttering AI detection diagrams.")
    logger.info("Illustration Agent: generating stuttering AI detection diagrams.")

    GENERATED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    illustrations: List[Dict[str, Any]] = []

    try:
        pipeline_path = create_stuttering_ai_pipeline_diagram()
        taxonomy_path = create_stuttering_event_taxonomy_diagram()
        evaluation_path = create_evaluation_workflow_diagram()
        evidence_path = create_evidence_grounding_workflow_diagram()
        architecture_path = create_multi_agent_architecture_diagram()
    except Exception as exc:
        logs.append(f"Illustration Agent: Graphviz failed; using Mermaid fallback diagrams: {type(exc).__name__}: {exc}")
        logger.error("Illustration Agent: Graphviz failed; using Mermaid fallback diagrams: %s: %s", type(exc).__name__, exc)
        final_report = state.get("final_report") or state.get("draft", "")
        if final_report:
            final_report += mermaid_fallback_block()
        return {
            **state,
            "illustrations": [],
            "final_report": final_report,
            "status": "illustrations_completed",
            "logs": logs,
        }

    illustrations.append({
        "type": "stuttering_ai_pipeline",
        "prompt": "AI pipeline for stuttering event detection from audio to event classification.",
        "image_path": pipeline_path,
    })

    illustrations.append({
        "type": "stuttering_event_taxonomy",
        "prompt": "Concept figure of stuttering event types: repetitions, prolongations, blocks, interjections.",
        "image_path": taxonomy_path,
    })

    illustrations.append({
        "type": "evaluation_workflow",
        "prompt": "Evaluation workflow showing datasets, models, and metrics for stuttering AI systems.",
        "image_path": evaluation_path,
    })

    illustrations.append({
        "type": "evidence_grounding_workflow",
        "prompt": "Evidence grounding workflow connecting sources, classification, NER, claims, and report writing.",
        "image_path": evidence_path,
    })

    illustrations.append({
        "type": "multi_agent_architecture",
        "prompt": "LangGraph multi-agent architecture for the research assistant.",
        "image_path": architecture_path,
    })

    final_report = state.get("final_report") or state.get("draft", "")

    if final_report:
        final_report = insert_illustrations(final_report, illustrations)
        logs.append("Illustration Agent: inserted stuttering AI diagrams into final report.")
        logger.info("Illustration Agent: inserted stuttering AI diagrams into final report.")

    logs.append(f"Illustration Agent: generated {len(illustrations)} stuttering AI diagrams.")
    logger.info("Illustration Agent: generated %s stuttering AI diagrams.", len(illustrations))

    return {
        **state,
        "illustrations": illustrations,
        "final_report": final_report,
        "status": "illustrations_completed",
        "logs": logs,
    }


def create_stuttering_ai_pipeline_diagram() -> str:
    if Digraph is None:
        raise RuntimeError("graphviz package is not available")
    dot = Digraph("stuttering_ai_pipeline", format="svg")
    dot.attr(rankdir="LR", bgcolor="white", labelloc="t", label="Stuttering Events Detection Using AI Pipeline")
    dot.attr("node", shape="box", style="rounded,filled", color="#1f4e79", fillcolor="#eaf3ff", fontname="Arial")
    dot.attr("edge", color="#1f4e79", fontname="Arial")

    dot.node("audio", "Speech Audio\nClinical / Conversational Recordings")
    dot.node("pre", "Preprocessing\nNoise reduction\nSegmentation")
    dot.node("features", "Feature Extraction\nSpectrograms\nMFCCs\nEmbeddings")
    dot.node("models", "AI Models\nCNN / HMM\nwav2vec / Whisper\nTransformers / BERT")
    dot.node("events", "Event Classification\nRepetitions\nProlongations\nBlocks\nInterjections")
    dot.node("metrics", "Evaluation\nF1\nAccuracy\nAUC\nPrecision / Recall")

    dot.edge("audio", "pre")
    dot.edge("pre", "features")
    dot.edge("features", "models")
    dot.edge("models", "events")
    dot.edge("events", "metrics")

    return render_graph(dot, "stuttering_ai_pipeline")


def create_stuttering_event_taxonomy_diagram() -> str:
    if Digraph is None:
        raise RuntimeError("graphviz package is not available")
    dot = Digraph("stuttering_event_taxonomy", format="svg")
    dot.attr(rankdir="TB", bgcolor="white", labelloc="t", label="Stuttering Event Types for NER and Classification")
    dot.attr("node", shape="box", style="rounded,filled", color="#6b3f00", fillcolor="#fff4df", fontname="Arial")
    dot.attr("edge", color="#6b3f00", fontname="Arial")

    dot.node("root", "Stuttering Events")
    dot.node("rep", "Repetitions\nsound / syllable / word")
    dot.node("pro", "Prolongations\nextended sounds")
    dot.node("blk", "Blocks\nsilent or audible stoppages")
    dot.node("int", "Interjections\nfillers and interruptions")
    dot.node("metrics", "Detection Output\nlabels + timestamps + confidence")

    dot.edge("root", "rep")
    dot.edge("root", "pro")
    dot.edge("root", "blk")
    dot.edge("root", "int")
    dot.edge("rep", "metrics")
    dot.edge("pro", "metrics")
    dot.edge("blk", "metrics")
    dot.edge("int", "metrics")

    return render_graph(dot, "stuttering_event_taxonomy")


def create_evaluation_workflow_diagram() -> str:
    if Digraph is None:
        raise RuntimeError("graphviz package is not available")
    dot = Digraph("stuttering_evaluation_workflow", format="svg")
    dot.attr(rankdir="LR", bgcolor="white", labelloc="t", label="Evaluation Workflow for Stuttering Detection Systems")
    dot.attr("node", shape="box", style="rounded,filled", color="#31572c", fillcolor="#eef8eb", fontname="Arial")
    dot.attr("edge", color="#31572c", fontname="Arial")

    dot.node("datasets", "Datasets\nSEP-28k\nFluencyBank\nUCLASS")
    dot.node("labels", "Annotations\nEvent type\nTime boundaries\nSeverity")
    dot.node("train", "Model Training\nSupervised learning\nSelf-supervised speech models")
    dot.node("test", "Testing\nSpeaker-independent split\nClinical validation")
    dot.node("score", "Metrics\nF1\nAccuracy\nAUC\nPrecision\nRecall")
    dot.node("deploy", "Deployment Concerns\nReal-time inference\nPrivacy\nRobustness")

    dot.edge("datasets", "labels")
    dot.edge("labels", "train")
    dot.edge("train", "test")
    dot.edge("test", "score")
    dot.edge("score", "deploy")

    return render_graph(dot, "stuttering_evaluation_workflow")


def create_evidence_grounding_workflow_diagram() -> str:
    if Digraph is None:
        raise RuntimeError("graphviz package is not available")
    dot = Digraph("evidence_grounding_workflow", format="svg")
    dot.attr(rankdir="LR", bgcolor="white", labelloc="t", label="Evidence Grounding Workflow")
    dot.attr("node", shape="box", style="rounded,filled", color="#4b5563", fillcolor="#f3f4f6", fontname="Arial")
    dot.attr("edge", color="#4b5563", fontname="Arial")

    dot.node("sources", "Collected Sources")
    dot.node("classify", "Source Classification")
    dot.node("ner", "Schema NER")
    dot.node("claims", "Evidence Claims")
    dot.node("report", "Grounded Report")

    dot.edge("sources", "classify")
    dot.edge("sources", "ner")
    dot.edge("classify", "claims")
    dot.edge("ner", "claims")
    dot.edge("claims", "report")
    return render_graph(dot, "evidence_grounding_workflow")


def create_multi_agent_architecture_diagram() -> str:
    if Digraph is None:
        raise RuntimeError("graphviz package is not available")
    dot = Digraph("multi_agent_architecture", format="svg")
    dot.attr(rankdir="LR", bgcolor="white", labelloc="t", label="LangGraph Multi-Agent Research Assistant")
    dot.attr("node", shape="box", style="rounded,filled", color="#4338ca", fillcolor="#eef2ff", fontname="Arial")
    dot.attr("edge", color="#4338ca", fontname="Arial")
    for name in ["Research", "Classification", "NER", "Browser", "Vector Store", "MCP", "Analyzer", "Writer", "Critic", "Illustration"]:
        dot.node(name, name)
    dot.edges([
        ("Research", "Classification"),
        ("Classification", "NER"),
        ("NER", "Browser"),
        ("Browser", "Vector Store"),
        ("Vector Store", "MCP"),
        ("MCP", "Analyzer"),
        ("Analyzer", "Writer"),
        ("Writer", "Critic"),
        ("Critic", "Illustration"),
    ])
    return render_graph(dot, "multi_agent_architecture")


def render_graph(dot: Digraph, filename: str) -> str:
    output_base = GENERATED_IMAGES_DIR / filename
    rendered_path = dot.render(str(output_base), cleanup=True)
    return rendered_path


def insert_illustrations(report: str, illustrations: List[Dict[str, Any]]) -> str:
    if not illustrations:
        return report

    figure_block = "\n\n## AI-Generated Illustrations\n\n"
    figure_block += "The following local Graphviz figures were generated by the Illustration Agent for the stuttering AI detection topic.\n\n"

    for idx, item in enumerate(illustrations, start=1):
        image_path = Path(item.get("image_path", ""))
        caption = item.get("prompt", "")
        figure_type = item.get("type", "figure")

        figure_block += f"### Figure {idx}: {figure_type.replace('_', ' ').title()}\n\n"
        figure_block += f"![{figure_type}]({image_path})\n\n"
        figure_block += f"*{caption}*\n\n"

    if "## References" in report:
        return report.replace("## References", figure_block + "\n## References")

    if "# References" in report:
        return report.replace("# References", figure_block + "\n# References")

    return report + figure_block


def mermaid_fallback_block() -> str:
    return """

## Diagram Fallbacks

Graphviz was not available, so the Illustration Agent inserted Mermaid-style fallback diagrams.

```mermaid
flowchart LR
  A[Speech Audio] --> B[Preprocessing]
  B --> C[Features and Embeddings]
  C --> D[AI Models]
  D --> E[Event Types]
  E --> F[Metrics]
```

```mermaid
flowchart LR
  Sources --> Classification
  Sources --> NER
  Classification --> Evidence
  NER --> Evidence
  Evidence --> Report
```
"""
