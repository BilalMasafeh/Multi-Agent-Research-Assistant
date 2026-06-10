import pytest
from pathlib import Path


@pytest.fixture(autouse=True)
def deterministic_agent_settings(monkeypatch):
    monkeypatch.setattr("agents.research_agent.DEMO_MODE", True)
    monkeypatch.setattr("agents.research_agent.LIVE_SEARCH_ENABLED", False)
    monkeypatch.setattr("agents.ner_agent.MAX_NER_LLM_SOURCES", 0)


@pytest.fixture
def base_state():
    return {
        "topic": "The impact of Mixture of Experts architecture on Large Language Model efficiency",
        "sub_questions": [],
        "raw_sources": [],
        "classified_sources": [],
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
        "agent_execution_summary": [],
        "preflight": {},
        "evidence_table": [],
        "source_classification_table": [],
        "logs": [],
        "status": "started",
    }
