from typing import Dict, Any
from vectorstore.chroma_manager import ChromaManager
from config.settings import CHROMA_ENABLED


def vectorstore_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Vector Store Agent:
    - Stores classified sources in ChromaDB.
    - Performs a retrieval query for the research topic.
    - Adds retrieval evidence to state.
    """
    topic = state["topic"]
    sources = state.get("classified_sources", [])
    logs = state.get("logs", [])

    logs.append("Vector Store Agent: storing classified sources in ChromaDB.")

    if not CHROMA_ENABLED:
        logs.append("Vector Store Agent: ChromaDB disabled; using source-preview retrieval fallback.")
        retrieval_results = fallback_retrieval(topic, sources)
        transformer_config = state.get("transformer_config", {})
        transformer_config["vector_store"] = "disabled"
        transformer_config["retrieval_results"] = len(retrieval_results)
        return {
            **state,
            "retrieval_results": retrieval_results,
            "transformer_config": transformer_config,
            "status": "vectorstore_completed",
            "logs": logs,
        }

    try:
        manager = ChromaManager(collection_name="research_sources")

        added_count = manager.add_sources(topic, sources)
        total_count = manager.count()

        retrieval_results = manager.query(topic, n_results=5)
    except Exception as exc:
        logs.append(f"Vector Store Agent: ChromaDB failed; using fallback retrieval: {type(exc).__name__}: {exc}")
        added_count = 0
        total_count = 0
        retrieval_results = fallback_retrieval(topic, sources)

    logs.append(f"Vector Store Agent: added/upserted {added_count} sources into ChromaDB.")
    logs.append(f"Vector Store Agent: ChromaDB collection now contains {total_count} documents.")
    logs.append(f"Vector Store Agent: retrieved {len(retrieval_results)} relevant documents for the topic.")

    transformer_config = state.get("transformer_config", {})
    transformer_config["vector_store"] = "ChromaDB"
    transformer_config["vector_store_path"] = "data/chroma"
    transformer_config["retrieval_results"] = len(retrieval_results)

    return {
        **state,
        "retrieval_results": retrieval_results,
        "transformer_config": transformer_config,
        "status": "vectorstore_completed",
        "logs": logs,
    }


def fallback_retrieval(topic: str, sources):
    terms = [word.lower() for word in topic.split() if len(word) > 3]
    ranked = []
    for index, source in enumerate(sources):
        text = f"{source.get('title', '')} {source.get('content', '')}".lower()
        score = sum(1 for term in terms if term in text)
        ranked.append((score, index, source))
    ranked.sort(reverse=True)
    output = []
    for score, index, source in ranked[:5]:
        output.append({
            "id": f"fallback_{index}",
            "document": source.get("content", "")[:1200],
            "metadata": {
                "title": source.get("title", "Untitled"),
                "url": source.get("url", ""),
                "category": source.get("category", source.get("source_type", "unknown")),
                "relevance": source.get("relevance", "unknown"),
                "fallback": True,
            },
            "distance": None if score == 0 else round(1 / (score + 1), 3),
        })
    return output
