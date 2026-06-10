# Transformer and MoE Analysis

## Multi-Agent Research Assistant

This document explains how transformer models and Mixture-of-Experts models are used inside the Multi-Agent Research Assistant.

---

## 1. Purpose of This Document

The project is not only a normal research assistant. It is designed to demonstrate practical use of transformer-based language models inside a multi-agent system.

This document explains:

1. What transformer models are
2. Why transformer models are useful for research agents
3. How Ollama runs local transformer models
4. How Mixtral works as a Mixture-of-Experts model
5. Why Mixtral was used for the Writer and Critic agents
6. How the project proves actual MoE execution
7. How the project balances speed, quality, and cost

---

## 2. Transformer Models in the Project

Transformer models are the main reasoning engines used by the agents.

The system uses local transformer-based LLMs through Ollama:

| Model            | Role                                                                           |
| ---------------- | ------------------------------------------------------------------------------ |
| Qwen3 8B         | Fast model for research planning, classification, NER refinement, and analysis |
| Llama 3.1 8B     | Backup model                                                                   |
| Mixtral 8x7B     | MoE model for Writer Agent and Critic Agent                                    |
| Nomic Embed Text | Embedding model for retrieval-related tasks                                    |

The models are configured through:

```text
config/settings.py
```

The model factory is implemented in:

```text
tools/llm_factory.py
```

The purpose of this design is to route different tasks to suitable models.

Fast intermediate tasks use Qwen3 8B, while more complex writing and evaluation tasks use Mixtral 8x7B.

---

## 3. Why Transformers Are Suitable for This Project

Transformer models are suitable for this project because they can:

1. Understand long research topics
2. Generate search queries
3. Classify source relevance
4. Extract and normalize entities
5. Summarize source content
6. Organize findings into themes
7. Write structured reports
8. Critique generated output
9. Follow complex instructions
10. Produce citations and methodology sections

The project uses transformers as reasoning components inside a larger agentic workflow, rather than using one single model call.

---

## 4. Local LLM Execution with Ollama

The project uses Ollama to run models locally.

Benefits of Ollama:

* Local execution
* No paid API dependency
* Better privacy
* Easy model switching
* Linux support
* Simple HTTP-based local runtime
* Works with models such as Qwen, Llama, and Mixtral

Required models:

```bash
ollama pull qwen3:8b
ollama pull llama3.1:8b
ollama pull mixtral:8x7b
ollama pull nomic-embed-text
```

The `.env` configuration defines the model names:

```env
FAST_MODEL=qwen3:8b
BACKUP_MODEL=llama3.1:8b
MOE_MODEL=mixtral:8x7b
EMBEDDING_MODEL=nomic-embed-text
```

The project records model execution evidence in the workflow state:

```text
transformer_config
```

Example runtime evidence:

```text
writer_model: mixtral:8x7b
writer_runtime: Ollama local
writer_role: MoE-based Writer Agent
critic_model: mixtral:8x7b
critic_runtime: Ollama local
critic_role: MoE-based Critic Agent
```

---

## 5. Mixture of Experts Overview

Mixture of Experts is a neural architecture where a model contains multiple expert sub-networks.

Instead of activating the entire model for every input, an MoE model activates only a subset of experts.

Core components:

| Component          | Description                                                 |
| ------------------ | ----------------------------------------------------------- |
| Experts            | Specialized neural sub-networks                             |
| Router / Gate      | Chooses which experts should process the input              |
| Sparse activation  | Only selected experts are activated                         |
| Load balancing     | Prevents the model from overusing a small number of experts |
| Expert parallelism | Enables experts to be distributed across hardware           |

MoE can increase total model capacity while limiting active compute per token.

---

## 6. Mixtral 8x7B as the MoE Model

Mixtral 8x7B is used as the project's main Mixture-of-Experts model.

In this project, Mixtral is used for:

1. Writer Agent
2. Critic Agent

These two stages are the most important reasoning stages in the pipeline.

The Writer Agent uses Mixtral to generate the final academic report.

The Critic Agent uses Mixtral to review the report and decide whether it should be approved or revised.

This design ensures that the project does not only describe MoE architecture theoretically, but actually executes an MoE model locally.

---

## 7. Why Mixtral Is Used for the Writer Agent

The Writer Agent performs a complex task.

It must combine:

* Research topic
* Source summaries
* Source classification results
* Named entities
* Browser evidence
* ChromaDB retrieval evidence
* Analyzer themes
* Report outline
* Citation requirements
* Methodology requirements

The Writer Agent must produce:

* Executive summary
* Introduction
* Background
* Key findings
* NER summary
* Source classification summary
* Browser automation evidence
* Vector store retrieval evidence
* Technical analysis
* Challenges and limitations
* Multi-agent methodology
* Conclusion
* References

Mixtral is useful here because report writing requires stronger reasoning, structure, and synthesis than simple classification.

---

## 8. Why Mixtral Is Used for the Critic Agent

The Critic Agent is responsible for quality control.

It evaluates:

| Criterion                   | Purpose                                                    |
| --------------------------- | ---------------------------------------------------------- |
| Accuracy                    | Checks whether claims are reasonable                       |
| Completeness                | Checks whether required sections exist                     |
| Clarity                     | Checks writing quality                                     |
| Citations                   | Checks whether numbered citations are present              |
| Entity usage                | Checks whether NER results are used                        |
| Source classification usage | Checks whether source analysis is included                 |
| Methodology                 | Checks whether the system explains its multi-agent process |

The Critic Agent decides:

```text
APPROVE
```

or:

```text
REVISE
```

If revision is required, LangGraph routes the workflow back to the Writer Agent.

This gives the system an automatic review loop.

---

## 9. Transformer Role Routing

The project does not use the same model for every task.

Instead, it uses role-based model routing:

| Agent Role           | Model Choice          | Reason                                       |
| -------------------- | --------------------- | -------------------------------------------- |
| Research Agent       | Qwen3 8B              | Fast query planning                          |
| Classification Agent | Qwen3 8B              | Fast source judgment                         |
| NER Agent            | spaCy + Qwen3 8B      | Efficient extraction and correction          |
| Browser Agent        | Tool-based + Qwen3 8B | Browser actions do not require heavy writing |
| Analyzer Agent       | Qwen3 8B              | Fast theme organization                      |
| Writer Agent         | Mixtral 8x7B          | High-quality synthesis                       |
| Critic Agent         | Mixtral 8x7B          | Strong review and evaluation                 |
| Illustration Agent   | Tool-based            | Graphviz diagrams do not need a heavy LLM    |

This improves speed while still demonstrating actual MoE execution.

---

## 10. Evidence of Actual Mixtral Execution

The project stores Mixtral execution evidence inside:

```text
transformer_config
```

Example:

```json
{
  "writer_model": "mixtral:8x7b",
  "writer_runtime": "Ollama local",
  "writer_role": "MoE-based Writer Agent",
  "critic_model": "mixtral:8x7b",
  "critic_runtime": "Ollama local",
  "critic_role": "MoE-based Critic Agent"
}
```

This evidence appears in:

1. Terminal summary
2. Streamlit Model Evidence tab
3. Report methodology section
4. System logs

This proves that Mixtral was not only listed as a dependency, but was actually used by the running pipeline.

---

## 11. Transformer Use Across the Pipeline

The system uses transformer models across multiple steps.

### 11.1 Research Planning

The Research Agent asks the model to produce strong search queries.

The prompt forces:

* Topic-specific queries
* Academic wording
* Avoidance of vague one-word searches
* Queries about papers, benchmarks, challenges, and recent developments

### 11.2 Source Classification

The Classification Agent uses the model to classify each source by:

* Source category
* Relevance
* Relevance score
* Classification reason

### 11.3 Named Entity Refinement

The NER Agent uses spaCy first, then LLM-based extraction for top sources.

The LLM helps identify:

* AI models
* Architectures
* Organizations
* Methods
* Technologies
* Datasets
* Dates
* Researchers

### 11.4 Analysis

The Analyzer Agent uses the model to organize sources into themes.

It creates:

* Key themes
* Findings
* Supporting source IDs
* Entities
* Browser evidence
* Retrieval evidence
* Limitations and gaps

### 11.5 Report Writing

The Writer Agent uses Mixtral to generate the final report.

### 11.6 Critic Review

The Critic Agent uses Mixtral to evaluate and approve or revise the report.

---

## 12. MoE Benefits in This Project

Using Mixtral as the Writer and Critic provides several benefits:

1. Better synthesis for long research reports
2. Stronger reasoning for quality control
3. Better structure in academic writing
4. Better ability to follow multi-section instructions
5. Direct compliance with the MoE model requirement
6. Demonstrates practical use of MoE inside an agent workflow

The project uses the MoE model where its quality matters most.

---

## 13. MoE Cost and Speed Trade-Off

Mixtral is heavier than the fast model.

Challenges:

* More memory usage
* Slower generation
* Higher CPU/GPU load
* Longer response time on limited VRAM

To manage this, the project uses Mixtral only for:

```text
Writer Agent
Critic Agent
```

Other agents use faster models or tool-based logic.

This gives a balanced design:

```text
High quality where needed
Fast execution where possible
```

---

## 14. Local Hardware Considerations

Running Mixtral locally can be demanding.

Expected bottlenecks:

* GPU VRAM
* System RAM
* CPU offloading
* Ollama model loading time
* Long context report generation

Practical optimizations used:

* Controlled number of sources
* Limited number of LLM-based NER calls
* Limited revision loop
* Source previews instead of full source text in prompts
* Qwen3 for lighter intermediate agents

---

## 15. Avoiding Hallucinations

The project reduces hallucination risk through:

1. Source-grounded prompts
2. Source numbering
3. Source count enforcement
4. Critic Agent review
5. Required references section
6. NER and source classification summaries
7. ChromaDB retrieval evidence
8. Browser extraction evidence
9. Fallback logic when LLM output is weak

The Writer Agent is instructed to use only provided sources and not invent source counts.

---

## 16. Why Not Use Mixtral for Every Agent?

Using Mixtral for every agent would be too slow.

Some tasks do not require a large MoE model, such as:

* Simple source classification
* Query generation
* Basic entity extraction
* Browser tool execution
* Diagram generation

Therefore, the system uses:

```text
Qwen3 8B for speed
Mixtral 8x7B for high-value reasoning
```

This is a practical agentic design.

---

## 17. Competition Relevance

This transformer and MoE design supports the competition requirements because it includes:

* Transformer-based LLMs
* Actual local model execution
* Mixture-of-Experts model use
* Multi-agent design
* Clear model routing
* Evidence of runtime model usage
* Cost-efficient local deployment
* Report generation and review

---

## 18. Summary

The project uses transformer models as reasoning engines inside a LangGraph multi-agent workflow.

The key model design is:

```text
Fast model for intermediate agents
MoE model for report writing and critique
```

Mixtral 8x7B is used by the Writer and Critic agents, proving actual MoE execution.

This makes the system both practical and aligned with the competition requirement to use advanced transformer and MoE-based agentic workflows.
