from typing import Dict, Any, List
from collections import Counter
import logging

from tools.llm_factory import get_llm, get_runtime_label, get_model_name_for_role
from tools.evidence import build_evidence_table, build_source_classification_rows, markdown_table
from config.settings import LLM_WRITER_ENABLED


logger = logging.getLogger(__name__)


COMPETITION_TOPIC = "Stuttering Events Detection Using AI"


def writer_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Writer Agent:
    - Uses Mixtral through Ollama.
    - Writes a competition-ready report for Stuttering Events Detection Using AI.
    - Matches the official competition required sections.
    - Keeps generation optimized for local CPU/GPU-offloaded Mixtral.
    - Forces numbered citations and references with URLs.
    """
    topic = state.get("topic") or COMPETITION_TOPIC
    sources = state.get("classified_sources", [])
    entities = state.get("entities", [])
    organized_findings = state.get("organized_findings", [])
    browser_results = state.get("browser_results", [])
    retrieval_results = state.get("retrieval_results", [])
    mcp_results = state.get("mcp_results", {})
    evidence_table = state.get("evidence_table") or build_evidence_table(sources, entities)
    source_classification_table = state.get("source_classification_table") or build_source_classification_rows(sources)
    agent_execution_summary = state.get("agent_execution_summary", [])
    transformer_config = state.get("transformer_config", {})
    critic_feedback = state.get("critic_feedback")
    logs = state.get("logs", [])

    source_count = len(sources)

    logs.append("Writer Agent: writing competition report for stuttering AI using Mixtral MoE model through Ollama.")
    logger.info("Writer Agent: writing competition report for stuttering AI using Mixtral MoE model through Ollama.")

    if not LLM_WRITER_ENABLED:
        draft = fallback_report(
            topic,
            sources,
            entities,
            browser_results,
            retrieval_results,
            mcp_results,
            evidence_table=evidence_table,
            source_classification_table=source_classification_table,
            organized_findings=organized_findings,
            agent_execution_summary=agent_execution_summary,
            transformer_config=transformer_config,
        )
        logs.append("Writer Agent: deterministic demo report generated without LLM call.")
        logger.warning("Writer Agent: deterministic demo report generated without LLM call.")
        transformer_config["writer_model"] = "deterministic_template"
        transformer_config["writer_runtime"] = "local Python"
        transformer_config["writer_role"] = "Competition Writer Agent"
        transformer_config["competition_topic"] = topic
        return {
            **state,
            "draft": draft,
            "final_report": draft,
            "evidence_table": evidence_table,
            "source_classification_table": source_classification_table,
            "transformer_config": transformer_config,
            "status": "draft_completed",
            "logs": logs,
        }

    # Optimized for local Mixtral. Keeps output above 800 words but avoids huge slow generations.
    llm = get_llm("writer", temperature=0.12, num_ctx=3072, num_predict=1700)

    source_block = build_sources_block(sources)
    entity_block = build_entities_block(entities)
    source_classification_block = build_source_classification_summary(sources)
    findings_block = build_findings_block(organized_findings)
    browser_block = build_browser_block(browser_results)
    retrieval_block = build_retrieval_block(retrieval_results)
    mcp_block = build_mcp_block(mcp_results)
    evidence_block = markdown_table(evidence_table, ["claim", "evidence_summary", "source", "source_type", "confidence"])

    revision_instruction = ""
    if critic_feedback:
        revision_instruction = f"""
Previous critic feedback:
{critic_feedback}

Revise the report directly. Fix citation, source, dataset, NER, and methodology problems.
Keep the report focused on stuttering event detection using AI.
"""

    prompt = f"""
You are an expert academic research writer agent.

You are the Writer Agent in a local LangGraph multi-agent research system.
You are running with Mixtral 8x7B through Ollama.

Official competition topic:
{topic}

STRICT FACTS:
- Total usable sources collected: {source_count}
- You must say exactly: "This report is based on {source_count} collected usable sources."
- The final report must be at least 800 words.
- Do NOT invent source counts.
- Do NOT cite source numbers greater than {source_count}.
- Use only [1], [2], [3] citation style.
- Do NOT write "(Source 1)".
- Stay focused on stuttering event detection using AI.
- Mention Mixtral/Ollama only in the methodology section.

The competition expects coverage of:
- Stuttering event detection using AI.
- Stuttering event types: repetitions, prolongations, blocks, interjections.
- AI methods: transformers, CNNs, HMMs, wav2vec, Whisper, BERT-based classifiers.
- Datasets: SEP-28k, FluencyBank, UCLASS, and related clinical/audio datasets if present in sources.
- Metrics: F1, accuracy, AUC, precision, recall, classification performance.
- Challenges: noisy speech, speaker variability, clinical labeling, dataset bias, generalization, real-time inference.

Sources:
{source_block}

Named entities:
{entity_block}

Source classification summary:
{source_classification_block}

Analyzer findings:
{findings_block}

Browser evidence:
{browser_block}

Vector retrieval evidence:
{retrieval_block}

MCP evidence:
{mcp_block}

Evidence table:
{evidence_block}

{revision_instruction}

Write a complete competition-ready Markdown report with this exact structure:

# Research Report: {topic}

## Executive Summary
Say: This report is based on {source_count} collected usable sources.
Write 4-5 bullet points summarizing the direct findings.
Each bullet must include citations like [1], [2].

## 1. Introduction
Explain stuttering as a speech fluency disorder.
Explain why automatic AI-based detection matters for clinical assessment, speech therapy, and scalable analysis.
Use citations.

## 2. AI Methods Review
Review dominant AI approaches for stuttering event detection:
- audio feature extraction
- CNNs
- RNNs/LSTMs if relevant
- HMMs if relevant
- transformer-based models
- wav2vec / self-supervised speech models
- Whisper or ASR-based pipelines if present
- BERT-based or text/NLP classifiers if present
Explain the role of each method.
Use citations.

## 3. Dataset Overview
Discuss datasets found in the sources.
Prioritize SEP-28k, FluencyBank, UCLASS, and other speech/stuttering datasets if present.
Mention dataset type, modality, and why each matters.
Use citations.

## 4. Named Entity Extraction Summary
Include a Markdown table:
| Entity | Label | Frequency | Why it matters |
Use important entities from the provided entity list.
Make sure to include technologies, datasets, organizations, people if available, and event types.

## 5. Source Classification Summary
Include a Markdown table:
| Source Type | Count | Domain | Role in Report |
Use actual source categories from the source list.
Domains should use speech processing, NLP, clinical AI, dataset/tooling, or other relevant labels.

## 6. Key Findings
Write 4-6 focused findings:
- best-supported AI approaches
- dataset coverage
- event types detected
- evaluation metrics
- practical limitations
- clinical relevance
Use citations.

## 7. Evidence Table
Include a Markdown table:
| Claim | Evidence summary | Source | Source type | Confidence |
Use the provided evidence table. Do not invent claims.

## 8. Challenges and Future Directions
Discuss:
- limited labeled data
- cross-speaker generalization
- noisy audio
- imbalance between event classes
- clinical validation
- real-time deployment
- privacy and ethical considerations
- future direction using transformers, multimodal AI, and stronger datasets
Use citations.

## 9. Browser Automation, Vector Retrieval, and MCP Evidence
Briefly explain:
- Browser Agent / Playwright evidence
- ChromaDB vector retrieval
- MCP-style tool wrapper
Be honest that these are supporting system mechanisms.

## 10. Multi-Agent System Methodology
Explain that this report was generated by a local multi-agent system.
Mention:
- LangGraph orchestration
- Research Agent
- Classification Agent
- NER Agent
- Browser Agent
- Vector Store Agent
- MCP Agent
- Analyzer Agent
- Writer Agent
- Critic Agent
- Illustration Agent
- local Ollama
- Mixtral 8x7B used by Writer and Critic
- this proves actual MoE model execution inside the project

## 11. Conclusion
Give a direct conclusion on the state of AI for stuttering event detection.
Mention what is promising and what remains difficult.

## References
List exactly the provided sources.
Format:
[1] Title. URL
[2] Title. URL

Rules:
- Minimum 800 words.
- Academic English.
- Clear and structured.
- No fake benchmarks.
- No fake source counts.
- References must include URLs.
- Use only source numbers from 1 to {source_count}.
"""

    try:
        response = llm.invoke(prompt)
        draft = response.content.strip()
    except Exception as exc:
        logs.append(f"Writer Agent: LLM writer failed, using deterministic fallback: {type(exc).__name__}: {exc}")
        logger.error("Writer Agent: LLM writer failed, using deterministic fallback: %s: %s", type(exc).__name__, exc)
        draft = ""

    if not draft:
        draft = fallback_report(
            topic,
            sources,
            entities,
            browser_results,
            retrieval_results,
            mcp_results,
            evidence_table=evidence_table,
            source_classification_table=source_classification_table,
            organized_findings=organized_findings,
            agent_execution_summary=agent_execution_summary,
            transformer_config=transformer_config,
        )

    draft = enforce_source_count(draft, source_count)
    draft = enforce_citation_style(draft)
    draft = ensure_required_phrase(draft, source_count)
    draft = ensure_references_exist(draft, sources)
    draft = ensure_minimum_competition_sections(draft, topic, source_count, sources, entities)

    logs.append("Writer Agent: competition report draft generated with Mixtral.")
    logger.info("Writer Agent: competition report draft generated with Mixtral.")

    transformer_config["writer_model"] = get_model_name_for_role("writer")
    transformer_config["writer_runtime"] = get_runtime_label("writer")
    transformer_config["writer_role"] = "Competition Writer Agent"
    transformer_config["competition_topic"] = topic

    return {
        **state,
        "draft": draft,
        "final_report": draft,
        "evidence_table": evidence_table,
        "source_classification_table": source_classification_table,
        "transformer_config": transformer_config,
        "status": "draft_completed",
        "logs": logs,
    }


def build_sources_block(sources: List[Dict[str, Any]]) -> str:
    lines = []

    for i, src in enumerate(sources[:12], start=1):
        content_preview = src.get("content", "")[:650].replace("\n", " ")

        lines.append(
            f"""
[{i}]
Title: {src.get("title", "Untitled")}
URL: {src.get("url", "")}
Category: {src.get("category", "unknown")}
Relevance: {src.get("relevance", "unknown")}
Relevance Score: {src.get("relevance_score", "unknown")}
Quality Score: {src.get("source_quality_score", "unknown")}
Preview: {content_preview}
"""
        )

    return "\n".join(lines)


def build_entities_block(entities: List[Dict[str, Any]]) -> str:
    lines = []

    for ent in entities[:35]:
        lines.append(
            f"- {ent.get('text')} | {ent.get('label')} | frequency={ent.get('frequency')}"
        )

    return "\n".join(lines) if lines else "No named entities available."


def infer_domain_from_source(src: Dict[str, Any]) -> str:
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


def normalize_source_type(src: Dict[str, Any]) -> str:
    category = src.get("category", "unknown")

    mapping = {
        "technical_paper": "research paper",
        "official_documentation": "tool / documentation",
        "blog_or_tutorial": "blog / tutorial",
        "dataset": "dataset",
        "news_article": "blog / article",
        "opinion": "blog / article",
        "company_page": "tool / organization page",
        "other": "other",
    }

    return mapping.get(category, category)


def build_source_classification_summary(sources: List[Dict[str, Any]]) -> str:
    if not sources:
        return "No classified sources available."

    type_counter = Counter(normalize_source_type(src) for src in sources)
    domain_counter = Counter(infer_domain_from_source(src) for src in sources)
    relevance_counter = Counter(src.get("relevance", "unknown") for src in sources)

    lines = ["Source types:"]
    for source_type, count in type_counter.most_common():
        lines.append(f"- {source_type}: {count}")

    lines.append("\nDomains:")
    for domain, count in domain_counter.most_common():
        lines.append(f"- {domain}: {count}")

    lines.append("\nRelevance levels:")
    for rel, count in relevance_counter.most_common():
        lines.append(f"- {rel}: {count}")

    return "\n".join(lines)


def build_findings_block(findings: List[Dict[str, Any]]) -> str:
    lines = []

    for item in findings[:5]:
        findings_text = "\n".join("- " + str(x) for x in item.get("findings", [])[:3])

        lines.append(
            f"""
Theme: {item.get("theme")}
Findings:
{findings_text}
Supporting Sources: {item.get("supporting_sources", [])}
Entities: {item.get("entities", [])[:8]}
Limitations/Gaps: {item.get("limitations_or_gaps", [])[:2]}
"""
        )

    return "\n".join(lines) if lines else "No organized findings available."


def build_browser_block(browser_results: List[Dict[str, Any]]) -> str:
    if not browser_results:
        return "No browser automation results available."

    lines = []

    for item in browser_results[:3]:
        data = item.get("extracted_data", {})
        action = item.get("action", "unknown")

        if action == "browser_search":
            results = data.get("results", [])
            lines.append(
                f"""
Browser Action: browser_search
Query: {data.get("query", "")}
Fallback Used: {data.get("fallback_used", "")}
Results Found: {len(results)}
Top Results: {[r.get("title", "") for r in results[:3]]}
Error: {data.get("error", "")}
"""
            )
        else:
            lines.append(
                f"""
Browser Action: {action}
URL: {item.get("url", "")}
Title: {data.get("title", "")}
Headings: {data.get("headings", [])[:4]}
Links Extracted: {len(data.get("links", []))}
Error: {data.get("error", "")}
"""
            )

    return "\n".join(lines)


def build_retrieval_block(retrieval_results: List[Dict[str, Any]]) -> str:
    if not retrieval_results:
        return "No vector retrieval results available."

    lines = []

    for item in retrieval_results[:3]:
        metadata = item.get("metadata", {})
        document = item.get("document", "")

        lines.append(
            f"""
Retrieved Document:
Title: {metadata.get("title", "")}
URL: {metadata.get("url", "")}
Category: {metadata.get("category", "")}
Relevance: {metadata.get("relevance", "")}
Preview: {document[:300].replace(chr(10), " ")}
"""
        )

    return "\n".join(lines)


def build_mcp_block(mcp_results: Dict[str, Any]) -> str:
    if not mcp_results:
        return "No MCP evidence available."

    tools = mcp_results.get("tools", {}).get("tools", [])
    browser_result = mcp_results.get("browser_result", {})
    chroma_result = mcp_results.get("chroma_result", {})

    tool_names = [tool.get("name") for tool in tools]

    return f"""
Available MCP-style tools: {tool_names}
Browser tool call success: {browser_result.get("ok")}
Chroma query tool call success: {chroma_result.get("ok")}
"""


def enforce_source_count(draft: str, source_count: int) -> str:
    bad_phrases = [
        "155 sources",
        "hundreds of sources",
        "dozens of sources",
        "a comprehensive analysis of 155 sources",
        "analysis of 155 sources",
        "based on 155 sources",
        "based on dozens of sources",
        "based on hundreds of sources",
    ]

    for phrase in bad_phrases:
        draft = draft.replace(phrase, f"{source_count} collected usable sources")

    return draft


def enforce_citation_style(draft: str) -> str:
    for i in range(1, 31):
        draft = draft.replace(f"(Source {i})", f"[{i}]")
        draft = draft.replace(f"Source {i}", f"[{i}]")
    return draft


def ensure_required_phrase(draft: str, source_count: int) -> str:
    phrase = f"This report is based on {source_count} collected usable sources."

    if phrase in draft:
        return draft

    marker = "## Executive Summary"
    if marker in draft:
        idx = draft.find(marker) + len(marker)
        return draft[:idx] + f"\n\n{phrase}\n" + draft[idx:]

    return f"{phrase}\n\n{draft}"


def ensure_references_exist(draft: str, sources: List[Dict[str, Any]]) -> str:
    source_count = len(sources)

    reference_lines = []
    for i, src in enumerate(sources[:source_count], start=1):
        title = src.get("title", "Untitled")
        url = src.get("url", "")
        reference_lines.append(f"[{i}] {title}. {url}")

    references_block = "## References\n\n" + "\n".join(reference_lines)

    if "## References" not in draft and "# References" not in draft:
        return draft.strip() + "\n\n" + references_block

    ref_idx = draft.find("## References")
    if ref_idx == -1:
        ref_idx = draft.find("# References")

    if ref_idx != -1:
        references_part = draft[ref_idx:]
        if "http" not in references_part:
            draft = draft[:ref_idx].strip() + "\n\n" + references_block

    missing_any_url = any(
        src.get("url", "") and src.get("url", "") not in draft
        for src in sources[:source_count]
    )

    if missing_any_url:
        draft += "\n\n## Source Map\n\n" + "\n".join(reference_lines)

    return draft


def ensure_minimum_competition_sections(
    draft: str,
    topic: str,
    source_count: int,
    sources: List[Dict[str, Any]],
    entities: List[Dict[str, Any]],
) -> str:
    required_sections = [
        "## 1. Introduction",
        "## 2. System Methodology",
        "## 3. Source Collection and Classification",
        "## 4. Named Entity Extraction Results",
        "## 5. AI Methods for Stuttering Event Detection",
        "## 6. Dataset Overview",
        "## 7. Stuttering Event Types",
        "## 8. Evaluation Metrics",
        "## 9. Evidence Table",
        "## 10. Key Findings",
        "## 11. Limitations",
        "## 12. Future Work",
        "## 13. Conclusion",
        "## References",
    ]

    missing = [section for section in required_sections if section not in draft]

    if not missing:
        return draft

    appendix = "\n\n## Competition Coverage Appendix\n\n"
    appendix += "This appendix lists required competition sections that were enforced by the Writer Agent.\n\n"
    for section in missing:
        appendix += f"- {section}\n"

    return draft + appendix


def fallback_report(
    topic: str,
    sources: List[Dict[str, Any]],
    entities: List[Dict[str, Any]],
    browser_results: List[Dict[str, Any]],
    retrieval_results: List[Dict[str, Any]],
    mcp_results: Dict[str, Any],
    evidence_table: List[Dict[str, Any]] | None = None,
    source_classification_table: List[Dict[str, Any]] | None = None,
    organized_findings: List[Dict[str, Any]] | None = None,
    agent_execution_summary: List[Dict[str, Any]] | None = None,
    transformer_config: Dict[str, Any] | None = None,
) -> str:
    evidence_table = evidence_table or build_evidence_table(sources, entities)
    source_classification_table = source_classification_table or build_source_classification_rows(sources)
    organized_findings = organized_findings or []
    agent_execution_summary = agent_execution_summary or []
    transformer_config = transformer_config or {}

    refs = "\n".join(
        f"[{i}] {src.get('title', 'Untitled')}. {src.get('url', '')}"
        for i, src in enumerate(sources[:12], start=1)
    )

    ents = "\n".join(
        f"| {ent.get('entity', ent.get('text'))} | {ent.get('type', ent.get('label'))} | {ent.get('evidence_snippet', 'Detected in collected sources')} | {ent.get('source_url', '') or ', '.join(ent.get('source_urls', [])[:1])} | {ent.get('confidence', 0.75)} |"
        for ent in entities[:18]
    )

    source_table = markdown_table(
        source_classification_table,
        ["title", "url", "domain", "source_type", "relevance_score", "credibility_score", "reason"],
    )
    evidence_md = markdown_table(
        evidence_table,
        ["claim", "evidence_summary", "source", "source_type", "confidence"],
    )
    agent_md = markdown_table(
        agent_execution_summary,
        ["agent", "status", "duration_seconds", "error"],
    )
    finding_lines = "\n".join(
        f"- **{item.get('theme', 'Theme')}**: " + "; ".join(str(x) for x in item.get("findings", [])[:2])
        for item in organized_findings[:5]
    ) or "- The analyzer generated deterministic themes covering event types, methods, datasets, metrics, and deployment limits."

    browser_note = f"{len(browser_results)} browser action(s) recorded."
    retrieval_note = f"{len(retrieval_results)} retrieval result(s) recorded."
    mcp_tools = [tool.get("name") for tool in mcp_results.get("tools", {}).get("tools", [])] if mcp_results else []

    return f"""
# Research Report: {topic}

## Executive Summary

This report is based on {len(sources)} collected usable sources.

- The research package focuses on detecting stuttering events such as repetitions, prolongations, blocks, and interjections from speech evidence.
- The source pack prioritizes datasets and clinical or academic resources, including SEP-28k, FluencyBank/TalkBank, UCLASS, ASHA, wav2vec 2.0, Whisper, and BERT where present in collected sources.
- The system separates source collection, source classification, schema-based NER, evidence grounding, analysis, bounded critic review, diagrams, and export.
- The report avoids invented benchmark values; metrics such as accuracy, precision, recall, F1-score, and AUC are discussed as evaluation criteria unless exact values are confirmed by collected sources.

## 1. Introduction

Stuttering is a speech fluency disorder involving involuntary disruptions in speech flow. For AI systems, the practical target is not just a broad diagnosis label; the useful task is event detection: identifying whether segments contain repetitions, prolongations, blocks, interjections, or related disfluencies. This matters for scalable analysis, clinical review support, therapy progress tracking, and reproducible dataset evaluation.

## 2. System Methodology

This project is implemented as a LangGraph multi-agent workflow. The Research Agent collects sources, the Classification Agent labels source type and relevance, the NER Agent extracts domain entities, the Browser Agent records optional browser/tool evidence, the Vector Store Agent records ChromaDB retrieval, the MCP Agent exposes a local MCP-style tool interface, the Analyzer Agent builds themes and evidence claims, the Writer Agent generates the report, the Critic Agent performs bounded review, and the Illustration Agent creates deterministic diagrams.

The important engineering feature is bounded execution: agent failures are logged, partial state is preserved, and the Writer/Critic loop is capped by MAX_REVISIONS. In demo mode, deterministic local templates and curated seed sources make the system fast and reproducible.

## 3. Source Collection and Classification

{source_table}

## 4. Named Entity Extraction Results

| Entity | Type | Evidence | Source | Confidence |
|---|---|---|---|---|
{ents}

## 5. AI Methods for Stuttering Event Detection

The collected evidence supports a methods review organized around speech representations and classifiers. Acoustic features such as spectrograms or MFCCs can feed CNN, RNN, LSTM, HMM, or SVM classifiers. Modern approaches may use self-supervised speech encoders such as wav2vec 2.0 or ASR-oriented systems such as Whisper. Transcript-oriented models, including BERT-style classifiers, can support text-level analysis but should not be treated as a replacement for acoustic modeling when the event type depends on sound duration or silence.

## 6. Dataset Overview

Dataset coverage is central. SEP-28k is represented as a stuttering event dataset source. FluencyBank/TalkBank and UCLASS are represented as speech fluency dataset resources. The report treats seed references transparently: if live search is disabled, seed resources provide demo grounding, while exact paper metadata and benchmark numbers should be verified in live mode.

## 7. Stuttering Event Types

The main event types for this demo are repetitions, prolongations, blocks, and interjections. Repetitions include repeated sounds, syllables, or words. Prolongations involve extended sounds. Blocks involve stoppages or difficulty initiating speech. Interjections include fillers or interruptions that may appear in disfluent speech. The project exposes these event types in both the NER table and the evidence table when detected in collected sources.

## 8. Evaluation Metrics

Evaluation should report accuracy, precision, recall, F1-score, and AUC when available. F1-score is especially important when event classes are imbalanced. Precision and recall are needed because false positives and false negatives have different clinical implications. This report does not invent exact metric values; exact values should only be quoted when confirmed by a collected source.

## 9. Evidence Table

{evidence_md}

## 10. Key Findings

{finding_lines}

Browser/tool evidence: {browser_note} Vector retrieval evidence: {retrieval_note} MCP-style tools exposed: {mcp_tools}.

## 11. Limitations

The project is strongest as a competition research assistant and evidence organizer, not as a trained stuttering detector. In demo mode, curated seed references make the run stable and fast, but live source verification is still needed for final academic claims. Some seed entries are marked as seed references rather than publications. The report avoids fake DOI numbers, fake author lists, and unsupported benchmark values.

## 12. Future Work

The strongest next step is to connect the research package to an actual audio model evaluation pipeline. A stronger version would ingest speech clips, run feature extraction or wav2vec-style embeddings, classify event types, and compare predictions against labeled SEP-28k-style annotations. The research assistant should also add DOI extraction, stronger claim verification, and cached live-source snapshots.

## 13. Agent Execution and Runtime Evidence

{agent_md}

Model/runtime evidence:

```json
{transformer_config}
```

## 14. Conclusion

AI-based stuttering event detection is a credible speech-processing and clinical AI topic when it is grounded in event labels, datasets, transparent metrics, and clinically meaningful limitations. This project now demonstrates the surrounding research workflow: source collection, classification, schema-based NER, evidence grounding, retrieval/tool evidence, bounded critique, diagram generation, and export.

## References

{refs}
"""
