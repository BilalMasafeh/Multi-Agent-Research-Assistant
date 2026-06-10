from typing import Dict, Any
import time

from langgraph.graph import StateGraph, END

from graph.state import ResearchState

from agents.research_agent import research_agent
from agents.classification_agent import classification_agent
from agents.ner_agent import ner_agent
from agents.browser_agent import browser_agent
from agents.vectorstore_agent import vectorstore_agent
from agents.mcp_agent import mcp_agent
from agents.analyzer_agent import analyzer_agent
from agents.writer_agent import writer_agent, fallback_report
from agents.critic_agent import critic_agent
from agents.illustration_agent import illustration_agent

from config.settings import (
    CHROMA_ENABLED,
    DEMO_MODE,
    LIVE_SEARCH_ENABLED,
    LLM_ANALYZER_ENABLED,
    LLM_CLASSIFICATION_ENABLED,
    LLM_CRITIC_ENABLED,
    LLM_NER_ENABLED,
    LLM_WRITER_ENABLED,
    MAX_REVISIONS,
    PLAYWRIGHT_ENABLED,
)
from tools.evidence import build_evidence_table, build_source_classification_rows
from tools.preflight import run_preflight_checks


def build_workflow():
    """
    Official LangGraph workflow for the Multi-Agent Research Assistant.

    Full flow:
    Research
      -> Classification
      -> NER
      -> Browser Agent / LAM
      -> Vector Store Agent / ChromaDB
      -> MCP Agent / Tool Wrapper
      -> Analyzer
      -> Writer
      -> Critic
          -> APPROVE: Illustration -> END
          -> REVISE: Writer -> Critic again, until MAX_REVISIONS
    """

    graph = StateGraph(ResearchState)

    graph.add_node("research", research_node)
    graph.add_node("classification", classification_node)
    graph.add_node("ner", ner_node)
    graph.add_node("browser", browser_node)
    graph.add_node("vectorstore", vectorstore_node)
    graph.add_node("mcp", mcp_node)
    graph.add_node("analyzer", analyzer_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("illustration", illustration_node)

    graph.set_entry_point("research")

    graph.add_edge("research", "classification")
    graph.add_edge("classification", "ner")
    graph.add_edge("ner", "browser")
    graph.add_edge("browser", "vectorstore")
    graph.add_edge("vectorstore", "mcp")
    graph.add_edge("mcp", "analyzer")
    graph.add_edge("analyzer", "writer")
    graph.add_edge("writer", "critic")

    graph.add_conditional_edges(
        "critic",
        should_continue_after_critic,
        {
            "approve": "illustration",
            "revise": "writer",
        },
    )

    graph.add_edge("illustration", END)

    return graph.compile()


def research_node(state: ResearchState) -> ResearchState:
    return run_agent_safely(state, research_agent, "Research Agent", "research_failed")


def classification_node(state: ResearchState) -> ResearchState:
    return run_agent_safely(state, classification_agent, "Classification Agent", "classification_failed")


def ner_node(state: ResearchState) -> ResearchState:
    return run_agent_safely(state, ner_agent, "NER Agent", "ner_failed")


def browser_node(state: ResearchState) -> ResearchState:
    return run_agent_safely(state, browser_agent, "Browser Agent", "browser_failed")


def vectorstore_node(state: ResearchState) -> ResearchState:
    return run_agent_safely(state, vectorstore_agent, "Vector Store Agent", "vectorstore_failed")


def mcp_node(state: ResearchState) -> ResearchState:
    return run_agent_safely(state, mcp_agent, "MCP Agent", "mcp_failed")


def analyzer_node(state: ResearchState) -> ResearchState:
    return run_agent_safely(state, analyzer_agent, "Analyzer Agent", "analysis_failed")


def writer_node(state: ResearchState) -> ResearchState:
    state_dict = dict(state)
    started = time.time()
    logs = state_dict.get("logs", [])
    logs.append("Writer Agent started.")
    try:
        result = writer_agent(state_dict)
        return record_agent_result(result, "Writer Agent", started, "completed")
    except Exception as exc:
        logs.append(f"Writer Agent: failed with {type(exc).__name__}: {exc}")
        logs.append("Writer Agent: using deterministic fallback report so exports can still complete.")
        draft = fallback_report(
            state_dict.get("topic", "Stuttering Events Detection Using AI"),
            state_dict.get("classified_sources", []),
            state_dict.get("entities", []),
            state_dict.get("browser_results", []),
            state_dict.get("retrieval_results", []),
            state_dict.get("mcp_results", {}),
        )
        result = {
            **state_dict,
            "draft": draft,
            "final_report": draft,
            "status": "draft_completed_with_fallback",
            "logs": logs,
        }
        return record_agent_result(result, "Writer Agent", started, "failed", str(exc))


def critic_node(state: ResearchState) -> ResearchState:
    return run_agent_safely(state, critic_agent, "Critic Agent", "approved")


def illustration_node(state: ResearchState) -> ResearchState:
    return run_agent_safely(state, illustration_agent, "Illustration Agent", "illustration_failed")


def run_agent_safely(state: ResearchState, agent_func, agent_name: str, failure_status: str) -> ResearchState:
    state_dict = dict(state)
    logs = state_dict.get("logs", [])
    started = time.time()
    logs.append(f"{agent_name} started.")

    try:
        result = agent_func(state_dict)
        return record_agent_result(result, agent_name, started, "completed")
    except Exception as exc:
        logs.append(f"{agent_name}: failed with {type(exc).__name__}: {exc}")
        logs.append(f"Orchestrator: continuing after {agent_name} failure with partial state.")

        if agent_name == "Critic Agent" and state_dict.get("draft"):
            state_dict["final_report"] = state_dict.get("draft", "")
            state_dict["critic_score"] = state_dict.get("critic_score") or 6
            state_dict["critic_feedback"] = (
                "Deterministic fallback approval after Critic Agent failure. "
                "Review manually before final submission."
            )

        state_dict["status"] = failure_status
        state_dict["logs"] = logs
        return record_agent_result(state_dict, agent_name, started, "failed", str(exc))


def record_agent_result(
    state: Dict[str, Any],
    agent_name: str,
    started: float,
    status: str,
    error: str = "",
) -> ResearchState:
    duration = round(time.time() - started, 3)
    logs = state.get("logs", [])
    if status == "completed":
        logs.append(f"{agent_name} completed in {duration:.2f}s.")
    else:
        logs.append(f"{agent_name} failed in {duration:.2f}s: {error}")

    summary = state.get("agent_execution_summary", [])
    summary.append({
        "agent": agent_name,
        "status": status,
        "duration_seconds": duration,
        "error": error,
    })
    state["agent_execution_summary"] = summary
    state["logs"] = logs
    return state


def should_continue_after_critic(state: ResearchState) -> str:
    status = state.get("status", "")
    revision_count = state.get("revision_count", 0)
    logs = state.get("logs", [])

    if status == "approved":
        logs.append("Orchestrator: Critic approved the report. Routing to Illustration Agent.")
        state["logs"] = logs
        return "approve"

    if revision_count >= MAX_REVISIONS:
        logs.append(
            "Orchestrator: Max revisions reached. "
            "Finalizing latest draft and routing to Illustration Agent."
        )
        state["final_report"] = state.get("draft", "")
        state["status"] = "approved"
        state["logs"] = logs
        return "approve"

    if not state.get("draft"):
        logs.append("Orchestrator: no draft available after critic; routing to Illustration Agent with partial state.")
        state["status"] = "approved"
        state["logs"] = logs
        return "approve"

    logs.append(
        f"Orchestrator: Critic requested revision {revision_count + 1}/{MAX_REVISIONS}. "
        "Routing back to Writer Agent."
    )
    state["revision_count"] = revision_count + 1
    state["logs"] = logs
    return "revise"


def create_initial_state(topic: str) -> ResearchState:
    preflight = run_preflight_checks()
    return {
        "topic": topic,
        "sub_questions": [],
        "raw_sources": [],
        "classified_sources": [],
        "source_classification_table": [],
        "evidence_table": [],
        "entities": [],
        "entity_relationships": [],
        "browser_results": [],
        "retrieval_results": [],
        "mcp_results": {},
        "organized_findings": [],
        "outline": [],
        "draft": "",
        "illustrations": [],
        "critic_feedback": None,
        "critic_score": None,
        "revision_count": 0,
        "final_report": None,
        "transformer_config": {},
        "moe_analysis": None,
        "run_settings": {
            "demo_mode": DEMO_MODE,
            "live_search_enabled": LIVE_SEARCH_ENABLED,
            "playwright_enabled": PLAYWRIGHT_ENABLED,
            "chroma_enabled": CHROMA_ENABLED,
            "llm_writer_enabled": LLM_WRITER_ENABLED,
            "llm_critic_enabled": LLM_CRITIC_ENABLED,
            "llm_analyzer_enabled": LLM_ANALYZER_ENABLED,
            "llm_classification_enabled": LLM_CLASSIFICATION_ENABLED,
            "llm_ner_enabled": LLM_NER_ENABLED,
            "max_revisions": MAX_REVISIONS,
        },
        "preflight": preflight,
        "agent_execution_summary": [],
        "total_duration_seconds": None,
        "status": "started",
        "logs": [
            "Workflow initialized.",
            f"Preflight completed: {sum(1 for c in preflight.get('checks', []) if c.get('ok'))}/{len(preflight.get('checks', []))} checks OK.",
        ],
    }


def run_research_workflow(topic: str) -> Dict[str, Any]:
    started = time.time()
    app = build_workflow()
    initial_state = create_initial_state(topic)
    final_state = app.invoke(initial_state)
    final_state["total_duration_seconds"] = round(time.time() - started, 3)
    final_state["source_classification_table"] = build_source_classification_rows(
        final_state.get("classified_sources", [])
    )
    if not final_state.get("evidence_table"):
        final_state["evidence_table"] = build_evidence_table(
            final_state.get("classified_sources", []),
            final_state.get("entities", []),
        )
    return final_state
