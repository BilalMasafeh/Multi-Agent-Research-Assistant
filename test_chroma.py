from vectorstore.chroma_manager import ChromaManager

manager = ChromaManager()
print("Chroma count:", manager.count())
print("Query test:")
print(manager.query("Mixture of Experts LLM efficiency", n_results=3))