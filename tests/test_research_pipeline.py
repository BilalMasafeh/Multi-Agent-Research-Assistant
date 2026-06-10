from agents.research_agent import research_agent
from agents.classification_agent import classification_agent
from agents.ner_agent import ner_agent


def test_research_agent_returns_sources(base_state):
    state = research_agent(base_state)
    assert isinstance(state["raw_sources"], list), "raw_sources must be a list"
    assert len(state["raw_sources"]) > 0, "research_agent must return at least one source"
    assert "logs" in state, "state must contain logs"


def test_classification_agent_enriches_sources(base_state):
    base_state["raw_sources"] = [
        {"title": "MoE paper", "url": "https://arxiv.org/abs/2101.03961", "content": "Mixture of experts..."},
        {"title": "LLM efficiency", "url": "https://arxiv.org/abs/2205.01068", "content": "Large language model..."},
    ]
    state = classification_agent(base_state)
    assert isinstance(state["classified_sources"], list)
    assert len(state["classified_sources"]) > 0
    for src in state["classified_sources"]:
        assert "category" in src, "each source must have a category"
        assert "relevance" in src, "each source must have a relevance field"


def test_ner_agent_extracts_entities(base_state, monkeypatch):
    monkeypatch.setattr("agents.ner_agent.MAX_NER_LLM_SOURCES", 0)
    base_state["classified_sources"] = [
        {
            "title": "MoE paper",
            "url": "https://arxiv.org/abs/2101.03961",
            "content": "Mixtral 8x7B uses Mixture of Experts. Google and Meta have released MoE models.",
            "category": "academic",
            "relevance": "high",
        }
    ]
    state = ner_agent(base_state)
    assert isinstance(state["entities"], list)
    assert len(state["entities"]) > 0, "NER agent must extract at least one entity"


def test_state_keys_preserved_through_pipeline(base_state, monkeypatch):
    """Ensure no agent drops required state keys."""
    monkeypatch.setattr("agents.ner_agent.MAX_NER_LLM_SOURCES", 0)
    required_keys = ["topic", "raw_sources", "classified_sources", "entities", "logs", "status"]
    state = research_agent(base_state)
    state = classification_agent(state)
    state = ner_agent(state)
    for key in required_keys:
        assert key in state, f"Key '{key}' was dropped from state during pipeline"
