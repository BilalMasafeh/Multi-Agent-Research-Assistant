import warnings
import gc

warnings.filterwarnings("ignore", category=ResourceWarning)
warnings.filterwarnings("ignore", message="unclosed.*")

from agents.research_agent import research_agent
from agents.classification_agent import classification_agent
from agents.ner_agent import ner_agent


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


def main():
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

    print("\nTop sources:")
    for src in state["classified_sources"][:10]:
        print("-", src.get("title", "Untitled"))
        print(" ", src.get("url", ""))
        print(" ", src.get("category"), "|", src.get("relevance"), "|", src.get("relevance_score"))
        print()

    print("\nTop entities:")
    for ent in state["entities"][:15]:
        print(ent)

    print("\nLogs:")
    for log in state["logs"]:
        print("-", log)

    gc.collect()


if __name__ == "__main__":
    main()