import pytest

pytest.importorskip("chromadb")

from vectorstore.chroma_manager import ChromaManager


def test_chroma_manager_count_returns_int():
    manager = ChromaManager(collection_name="pytest_research_sources")
    assert isinstance(manager.count(), int)


def test_chroma_manager_query_returns_list():
    manager = ChromaManager(collection_name="pytest_research_sources")
    result = manager.query("Mixture of Experts LLM efficiency", n_results=3)
    assert isinstance(result, list)
