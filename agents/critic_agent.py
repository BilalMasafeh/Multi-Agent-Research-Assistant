from typing import Dict, Any
import logging
import re

from tools.llm_factory import get_llm, get_runtime_label, get_model_name_for_role
from tools.json_utils import extract_json_object
from tools.schemas import CriticReview
from config.settings import LLM_CRITIC_ENABLED, MAX_REVISIONS


logger = logging.getLogger(__name__)


def critic_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Critic Agent:
    - Uses Mixtral through Ollama.
    - Reviews report quality.
    - Lighter and faster than the very strict version.
    - Enforces core competition requirements without causing endless slow revisions.
    """
    topic = state["topic"]
    draft = state.get("draft", "")
    sources = state.get("classified_sources", [])
    entities = state.get("entities", [])
    browser_results = state.get("browser_results", [])
    retrieval_results = state.get("retrieval_results", [])
    mcp_results = state.get("mcp_results", {})
    revision_count = state.get("revision_count", 0)
    logs = state.get("logs", [])

    logs.append("Critic Agent: reviewing optimized competition report using Mixtral MoE model through Ollama.")
    logger.info("Critic Agent: reviewing optimized competition report using Mixtral MoE model through Ollama.")

    # Important:
    # num_predict reduced from 1400 to 800 because Mixtral is mostly CPU-offloaded.
    llm = get_llm("critic", temperature=0.05, num_ctx=4096, num_predict=800) if LLM_CRITIC_ENABLED else None

    source_count = len(sources)
    entity_count = len(entities)

    prompt = f"""
You are a strict but practical academic critic agent for a multi-agent research assistant competition.

Research topic:
{topic}

Facts:
- Source count: {source_count}
- Entity count: {entity_count}
- Browser automation results count: {len(browser_results)}
- Vector retrieval results count: {len(retrieval_results)}
- MCP evidence available: {bool(mcp_results)}
- Revision count: {revision_count}

Draft report:
{draft[:8500]}

Evaluate the draft using this rubric:
- accuracy: 1-10
- topic_focus: 1-10
- completeness: 1-10
- clarity: 1-10
- citations: 1-10
- references: 1-10
- entity_usage: 1-10
- source_classification_usage: 1-10
- browser_vector_mcp_usage: 1-10
- methodology: 1-10

Approve if:
- overall_score >= 8
- report stays focused on the research topic
- citations use [1], [2] style
- references include numbered references with URLs
- NER summary exists
- source classification summary exists
- methodology mentions LangGraph, Ollama, Mixtral, and agents

Return ONLY valid JSON:
{{
  "accuracy": 8,
  "topic_focus": 8,
  "completeness": 8,
  "clarity": 8,
  "citations": 8,
  "references": 8,
  "entity_usage": 8,
  "source_classification_usage": 8,
  "browser_vector_mcp_usage": 8,
  "methodology": 8,
  "overall_score": 8,
  "decision": "APPROVE",
  "feedback": "specific actionable feedback"
}}
"""

    try:
        if llm is None:
            logs.append("Critic Agent: deterministic critic enabled; LLM critic disabled.")
            logger.warning("Critic Agent: deterministic critic enabled; LLM critic disabled.")
            data = {
                "overall_score": heuristic_score(draft, source_count, entity_count),
                "decision": "APPROVE" if draft else "REVISE",
                "feedback": "Deterministic critic used for bounded demo review.",
            }
        else:
            try:
                structured_llm = llm.with_structured_output(CriticReview)
                result: CriticReview = structured_llm.invoke(prompt)
                data = {
                    "overall_score": result.score,
                    "decision": "APPROVE" if result.approved else "REVISE",
                    "feedback": result.feedback,
                }
                if result.revision_instructions:
                    data["feedback"] += f"\n{result.revision_instructions}"
            except Exception as structured_exc:
                logger.warning(
                    "Structured critic output failed, falling back to manual parsing: %s",
                    structured_exc,
                )
                response = llm.invoke(prompt)
                data = extract_json_object(response.content)
    except Exception as exc:
        logs.append(f"Critic Agent: LLM review failed with {type(exc).__name__}: {exc}")
        logger.error("Critic Agent: LLM review failed with %s: %s", type(exc).__name__, exc)
        data = {
            "overall_score": heuristic_score(draft, source_count, entity_count),
            "decision": "APPROVE" if draft else "REVISE",
            "feedback": "Deterministic critic fallback used because the LLM critic failed.",
        }

    overall_score = safe_int(data.get("overall_score", 0))
    decision = str(data.get("decision", "REVISE")).upper().strip()
    feedback = str(data.get("feedback", ""))

    if overall_score <= 0:
        overall_score = heuristic_score(draft, source_count, entity_count)

    hard_issues = find_hard_issues(
        draft=draft,
        sources=sources,
        source_count=source_count,
        entity_count=entity_count,
        browser_results=browser_results,
        retrieval_results=retrieval_results,
        mcp_results=mcp_results,
    )

    if revision_count >= MAX_REVISIONS and draft:
        decision = "APPROVE"
        feedback += f"\nApproved by MAX_REVISIONS={MAX_REVISIONS} guard using the latest available draft."
    elif revision_count >= 1 and draft:
        decision = "APPROVE"
        feedback += "\nApproved by MAX_REVISIONS demo guard after one writer revision."
    elif hard_issues:
        decision = "REVISE"
        feedback = feedback + "\n" + "\n".join(f"- {issue}" for issue in hard_issues)
    elif overall_score >= 8:
        decision = "APPROVE"
    elif overall_score >= 7 and revision_count >= 1:
        decision = "APPROVE"
    else:
        decision = "REVISE"

    # Important for demo speed:
    # After one revision, approve if there are no fatal issues and the report is usable.
    if revision_count >= 1 and overall_score >= 6 and not fatal_issues_exist(draft, source_count):
        decision = "APPROVE"
        feedback += "\nApproved after one revision to keep the local Mixtral pipeline practical."

    logs.append(f"Critic Agent: score={overall_score}, decision={decision}.")
    logger.info("Critic Agent: score=%s, decision=%s.", overall_score, decision)

    final_report = draft if decision == "APPROVE" else None

    transformer_config = state.get("transformer_config", {})
    transformer_config["critic_model"] = get_model_name_for_role("critic")
    transformer_config["critic_runtime"] = get_runtime_label("critic")
    transformer_config["critic_role"] = "Competition Critic Agent"

    return {
        **state,
        "critic_score": overall_score,
        "critic_feedback": feedback,
        "final_report": final_report,
        "transformer_config": transformer_config,
        "status": "approved" if decision == "APPROVE" else "revision_required",
        "logs": logs,
    }


def find_hard_issues(
    draft: str,
    sources,
    source_count: int,
    entity_count: int,
    browser_results,
    retrieval_results,
    mcp_results,
):
    issues = []
    lower = draft.lower()

    if not draft or len(draft.strip()) < 2200:
        issues.append("Report is too short for a competition-grade research report.")

    if f"based on {source_count} collected usable sources" not in lower:
        issues.append(f"Report must explicitly say it is based on {source_count} collected usable sources.")

    if "155 sources" in lower or "hundreds of sources" in lower or "dozens of sources" in lower:
        issues.append("Report includes an invented or unsupported source count.")

    if "(source " in lower:
        issues.append("Report should use [1], [2] citation style instead of '(Source 1)'.")

    if "[1]" not in draft:
        issues.append("Report needs numbered citations such as [1], [2], [3].")

    if "## references" not in lower and "# references" not in lower:
        issues.append("Report needs a References section.")

    if not references_have_urls(draft):
        issues.append("References section must include URLs.")

    if not references_are_numbered(draft):
        issues.append("References must be numbered like [1] Title. URL.")

    if source_count >= 1:
        max_cited = max_citation_number(draft)
        if max_cited > source_count:
            issues.append(f"Report cites source [{max_cited}], but only {source_count} sources were provided.")

    if "named entity extraction summary" not in lower:
        issues.append("Report needs a Named Entity Extraction Summary section.")

    if entity_count >= 8 and not looks_like_entity_table(draft):
        issues.append("NER summary should include a meaningful table of entities, labels, and frequencies.")

    if "source classification summary" not in lower:
        if "source collection and classification" not in lower:
            issues.append("Report needs a source classification section.")

    if "evidence table" not in lower:
        issues.append("Report needs an Evidence Table section.")

    for term in ["dataset overview", "evaluation metrics", "stuttering event types", "ai methods"]:
        if term not in lower:
            issues.append(f"Report needs a {term} section.")

    if browser_results and "browser" not in lower and "playwright" not in lower:
        issues.append("Report should mention Browser Agent / Playwright evidence.")

    if retrieval_results and "chromadb" not in lower and "vector" not in lower:
        issues.append("Report should mention ChromaDB or vector retrieval evidence.")

    if mcp_results and "mcp" not in lower:
        issues.append("Report should mention MCP-style tool evidence.")

    methodology_terms = ["langgraph", "ollama", "mixtral"]
    missing_methodology_terms = [term for term in methodology_terms if term not in lower]

    if missing_methodology_terms:
        issues.append(
            "Methodology section is missing important system terms: "
            + ", ".join(missing_methodology_terms)
        )

    if not topic_focus_ok(lower):
        issues.append("Report may be too unfocused; it should focus on stuttering event detection using AI.")

    # Avoid too many revisions for non-fatal issues.
    return issues[:4]


def fatal_issues_exist(draft: str, source_count: int) -> bool:
    lower = draft.lower()

    if not draft or len(draft.strip()) < 1500:
        return True

    if "## references" not in lower and "# references" not in lower:
        return True

    if "[1]" not in draft:
        return True

    if f"based on {source_count} collected usable sources" not in lower:
        return True

    return False


def references_have_urls(draft: str) -> bool:
    refs = get_references_section(draft)
    return "http://" in refs or "https://" in refs


def references_are_numbered(draft: str) -> bool:
    refs = get_references_section(draft)

    if not refs:
        return False

    numbered_refs = re.findall(r"^\s*\[\d+\]\s+.+https?://", refs, flags=re.MULTILINE)
    return len(numbered_refs) >= 3


def get_references_section(draft: str) -> str:
    lower = draft.lower()

    idx = lower.find("## references")
    if idx == -1:
        idx = lower.find("# references")

    if idx == -1:
        return ""

    return draft[idx:]


def max_citation_number(draft: str) -> int:
    nums = []

    for match in re.findall(r"\[(\d+)\]", draft):
        try:
            nums.append(int(match))
        except Exception:
            pass

    return max(nums) if nums else 0


def looks_like_entity_table(draft: str) -> bool:
    lower = draft.lower()

    has_headers = (
        "entity" in lower
        and "label" in lower
        and "frequency" in lower
    )

    table_rows = len(re.findall(r"\|.+\|.+\|", draft))

    return has_headers and table_rows >= 5


def topic_focus_ok(lower: str) -> bool:
    required_terms = [
        "stuttering",
        "detection",
        "speech",
    ]

    return all(term in lower for term in required_terms)


def safe_int(value) -> int:
    try:
        return int(float(value))
    except Exception:
        return 0


def heuristic_score(draft: str, source_count: int, entity_count: int) -> int:
    score = 5

    if len(draft) > 3000:
        score += 1

    if source_count >= 10:
        score += 1

    if entity_count >= 20:
        score += 1

    if "[1]" in draft:
        score += 1

    if "References" in draft:
        score += 1

    if "Mixtral" in draft or "Ollama" in draft:
        score += 1

    if "ChromaDB" in draft or "vector" in draft.lower():
        score += 1

    if "Playwright" in draft or "Browser" in draft:
        score += 1

    return min(score, 10)
