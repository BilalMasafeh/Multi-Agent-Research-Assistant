from typing import List, Dict, Any
try:
    import chromadb
    from chromadb.config import Settings
except Exception:
    chromadb = None
    Settings = None

from config.settings import CHROMA_DIR


class ChromaManager:
    """
    ChromaDB manager for storing and retrieving research findings.
    Uses ChromaDB local persistent storage.
    """

    def __init__(self, collection_name: str = "research_sources"):
        if chromadb is None or Settings is None:
            raise RuntimeError("chromadb is not available")

        CHROMA_DIR.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Research sources collected by the multi-agent assistant"},
        )

    def add_sources(self, topic: str, sources: List[Dict[str, Any]]) -> int:
        """
        Add classified research sources to ChromaDB.
        """
        if not sources:
            return 0

        ids = []
        documents = []
        metadatas = []

        for index, source in enumerate(sources):
            url = source.get("url", "")
            title = source.get("title", "Untitled")
            content = source.get("content", "")

            if not content or len(content.strip()) < 100:
                continue

            source_id = make_source_id(topic, url, index)

            ids.append(source_id)
            documents.append(content[:12000])
            metadatas.append({
                "topic": topic,
                "title": title,
                "url": url,
                "category": source.get("category", "unknown"),
                "relevance": source.get("relevance", "unknown"),
                "relevance_score": int(source.get("relevance_score", 0) or 0),
                "source_quality_score": int(source.get("source_quality_score", 0) or 0),
                "source_type_hint": source.get("source_type_hint", "unknown"),
            })

        if not ids:
            return 0

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        return len(ids)

    def query(self, query_text: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """
        Query ChromaDB for relevant stored source chunks.
        """
        try:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=n_results,
            )

            output = []

            ids = results.get("ids", [[]])[0]
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0] if results.get("distances") else []

            for i, doc_id in enumerate(ids):
                output.append({
                    "id": doc_id,
                    "document": documents[i] if i < len(documents) else "",
                    "metadata": metadatas[i] if i < len(metadatas) else {},
                    "distance": distances[i] if i < len(distances) else None,
                })

            return output

        except Exception as e:
            return [{
                "id": "QUERY_ERROR",
                "document": "",
                "metadata": {"error": str(e)},
                "distance": None,
            }]

    def count(self) -> int:
        """
        Count documents in the collection.
        """
        try:
            return self.collection.count()
        except Exception:
            return 0


def make_source_id(topic: str, url: str, index: int) -> str:
    safe_topic = "".join(ch.lower() if ch.isalnum() else "_" for ch in topic[:40]).strip("_")
    safe_url = "".join(ch.lower() if ch.isalnum() else "_" for ch in url[-80:]).strip("_")
    return f"{safe_topic}_{index}_{safe_url}"[:250]
