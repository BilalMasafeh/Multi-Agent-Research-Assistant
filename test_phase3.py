import warnings
import gc

warnings.filterwarnings("ignore", category=ResourceWarning)
warnings.filterwarnings("ignore", message="unclosed.*")

from agents.research_agent import research_agent
from agents.classification_agent import classification_agent
from agents.ner_agent import ner_agent
from agents.analyzer_agent import analyzer_agent
from agents.writer_agent import writer_agent
from agents.critic_agent import critic_agent


def create_initial_state():
    return {
        "topic": "The impact of Mixture of Experts architecture on Large Language Model efficiency",
        "sub_questions": [],
        "raw_sources": [],
        "classified_sources": [],
        "entities": [],
        "entity_relationships": [],
        "browser_results": [],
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
        "status": "started",
        "logs": [],
    }


def run_pipeline():
    state = create_initial_state()

    print("Running Research Agent...")
    state = research_agent(state)
    print("Raw sources:", len(state["raw_sources"]))

    print("Running Classification Agent...")
    state = classification_agent(state)
    print("Classified sources:", len(state["classified_sources"]))

    print("Running NER Agent...")
    state = ner_agent(state)
    print("Entities:", len(state["entities"]))

    print("Running Analyzer Agent...")
    state = analyzer_agent(state)
    print("Themes:", len(state["organized_findings"]))

    print("Running Writer Agent with Mixtral...")
    state = writer_agent(state)
    print("Draft length:", len(state["draft"]))

    print("Running Critic Agent with Mixtral...")
    state = critic_agent(state)
    print("Critic score:", state["critic_score"])
    print("Status:", state["status"])

    # Simple revision loop
    while state["status"] == "revision_required" and state["revision_count"] < 1:
        print("Revision required. Running Writer again...")
        state["revision_count"] += 1
        state = writer_agent(state)

        print("Running Critic again...")
        state = critic_agent(state)
        print("Critic score:", state["critic_score"])
        print("Status:", state["status"])

    print("\nTransformer config / MoE evidence:")
    print(state["transformer_config"])

    print("\nFinal report preview:")
    report = state.get("final_report") or state.get("draft", "")
    print(report[:2500])

    print("\nLogs:")
    for log in state["logs"]:
        print("-", log)

    gc.collect()


if __name__ == "__main__":
    run_pipeline()