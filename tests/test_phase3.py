from agents.research_agent import research_agent
from agents.classification_agent import classification_agent
from agents.ner_agent import ner_agent
from agents.analyzer_agent import analyzer_agent
from agents.writer_agent import writer_agent
from agents.critic_agent import critic_agent


def test_phase3_agents_produce_reviewable_report(base_state, monkeypatch):
    monkeypatch.setattr("agents.ner_agent.MAX_NER_LLM_SOURCES", 0)
    state = research_agent(base_state)
    state = classification_agent(state)
    state = ner_agent(state)
    state = analyzer_agent(state)
    state = writer_agent(state)
    state = critic_agent(state)

    assert isinstance(state["organized_findings"], list)
    assert len(state["organized_findings"]) > 0
    assert isinstance(state["draft"], str)
    assert len(state["draft"]) > 0
    assert isinstance(state["critic_score"], int)
    assert state["status"] in {"approved", "revision_required"}


def test_phase3_state_keys_preserved(base_state, monkeypatch):
    monkeypatch.setattr("agents.ner_agent.MAX_NER_LLM_SOURCES", 0)
    required_keys = [
        "topic",
        "raw_sources",
        "classified_sources",
        "entities",
        "organized_findings",
        "draft",
        "critic_score",
        "logs",
        "status",
    ]

    state = research_agent(base_state)
    state = classification_agent(state)
    state = ner_agent(state)
    state = analyzer_agent(state)
    state = writer_agent(state)
    state = critic_agent(state)

    for key in required_keys:
        assert key in state, f"Key '{key}' was dropped from state during phase 3 pipeline"
