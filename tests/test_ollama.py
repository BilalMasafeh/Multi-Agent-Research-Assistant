import requests
import pytest


def _ollama_running():
    try:
        return requests.get("http://localhost:11434", timeout=2).status_code == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ollama_running(), reason="Ollama not running")

from tools.llm_factory import get_llm


def test_ollama_connection_invokes_model():
    llm = get_llm("research")
    response = llm.invoke("Say: Ollama connection works.")
    assert response.content
    assert "Ollama connection works" in response.content
