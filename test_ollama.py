from tools.llm_factory import get_llm

llm = get_llm("research")
response = llm.invoke("Say: Ollama connection works.")
print(response.content)