# Mixture-of-Experts Model Comparison

## Multi-Agent Research Assistant

This document explains the role of Mixture-of-Experts models in the project and compares the project's model-routing strategy with dense-model-only approaches.

---

## 1. Purpose of This Document

The Multi-Agent Research Assistant uses a local Mixture-of-Experts model, Mixtral 8x7B, for the most important reasoning stages.

This document explains:

1. What Mixture of Experts means
2. Why MoE is relevant to the project
3. Why Mixtral 8x7B was selected
4. How Mixtral compares to dense models
5. How the project uses MoE efficiently
6. Why the system does not use Mixtral for every agent
7. How the project proves actual MoE execution

---

## 2. Dense Models vs Mixture-of-Experts Models

A dense language model activates most or all of its parameters for each token.

A Mixture-of-Experts model contains multiple expert networks and activates only selected experts for each token.

| Feature               | Dense Model                | Mixture-of-Experts Model                 |
| --------------------- | -------------------------- | ---------------------------------------- |
| Parameter activation  | Most parameters are active | Only selected experts are active         |
| Routing               | No expert router           | Router selects experts                   |
| Compute pattern       | More uniform               | Sparse and conditional                   |
| Capacity scaling      | Expensive as size grows    | Can scale capacity more efficiently      |
| Inference complexity  | Simpler                    | More complex routing and memory behavior |
| Hardware requirements | Predictable                | Can require careful scheduling           |
| Main benefit          | Simplicity and stability   | Higher capacity with selective compute   |
| Main challenge        | Scaling cost               | Routing, load balancing, memory movement |

---

## 3. Why Mixture-of-Experts Matters

Large Language Models can become expensive to train and run as they grow.

Mixture-of-Experts architectures attempt to solve part of this problem by increasing total model capacity without activating every parameter for every input.

This is useful because a model can have many experts, while each token only uses a smaller subset of them.

In theory, this gives the model:

* More capacity
* Better specialization
* Lower active computation
* Better scaling potential

However, MoE systems also introduce challenges:

* Routing overhead
* Expert imbalance
* Communication cost
* Memory pressure
* Hardware scheduling difficulty
* More complicated inference optimization

---

## 4. Mixtral 8x7B in This Project

The project uses:

```text
mixtral:8x7b
```

through Ollama as the main MoE model.

Mixtral is used by:

```text
Writer Agent
Critic Agent
```

These are the most important quality-critical agents in the system.

The Writer Agent must synthesize evidence into a structured academic report.

The Critic Agent must evaluate the report and decide whether it should be approved or revised.

---

## 5. Why Mixtral Was Selected

Mixtral was selected for several reasons.

### 5.1 Actual MoE Architecture

Mixtral is a Mixture-of-Experts model. This makes it suitable for a project that needs to demonstrate MoE usage.

The system does not only research MoE. It actually uses an MoE model during execution.

### 5.2 Local Ollama Support

Mixtral can be run locally through Ollama.

This supports the project's local-first design and avoids paid API dependency.

### 5.3 Strong Reasoning and Writing

The Writer and Critic stages require stronger reasoning than simple classification or extraction.

Mixtral is useful for:

* Multi-section report generation
* Academic writing
* Citation-aware synthesis
* Methodology explanation
* Critic scoring
* Revision feedback

### 5.4 Competition Fit

Using Mixtral helps the project demonstrate:

* Transformer model usage
* MoE model usage
* Local inference
* Cost-efficient deployment
* Agent-specific model routing

---

## 6. Why Not Use Mixtral for Every Agent?

Although Mixtral is powerful, it is heavier than smaller models.

Using Mixtral for every task would make the system slower and less practical.

Some agents perform tasks that do not require a heavy MoE model.

Examples:

| Agent                | Why Mixtral is not necessary                   |
| -------------------- | ---------------------------------------------- |
| Research Agent       | Query planning can be done by a faster model   |
| Classification Agent | Source scoring is repetitive and can use Qwen3 |
| NER Agent            | spaCy handles most entity extraction           |
| Browser Agent        | Browser actions are tool-based                 |
| Vector Store Agent   | ChromaDB handles retrieval                     |
| MCP Agent            | Tool wrapper does not require heavy reasoning  |
| Illustration Agent   | Graphviz generates diagrams locally            |

The project therefore uses Mixtral only where it adds the most value.

---

## 7. Model Routing Strategy

The project uses role-based model routing.

| Role           | Model            | Reason                                         |
| -------------- | ---------------- | ---------------------------------------------- |
| Research       | Qwen3 8B         | Fast query generation                          |
| Classification | Qwen3 8B         | Efficient relevance scoring                    |
| NER            | spaCy + Qwen3 8B | Fast extraction plus AI-specific correction    |
| Browser        | Playwright tools | Browser automation does not need a large model |
| Vector Store   | ChromaDB         | Retrieval is handled by vector database        |
| MCP            | Tool wrapper     | Tool routing does not need a large model       |
| Analyzer       | Qwen3 8B         | Good balance of speed and reasoning            |
| Writer         | Mixtral 8x7B     | High-quality synthesis and report writing      |
| Critic         | Mixtral 8x7B     | Strong review and quality control              |
| Illustration   | Graphviz         | Local diagram generation                       |

This design balances:

```text
Quality
Speed
Cost
Local execution
Competition requirements
```

---

## 8. Comparison: Full Mixtral Pipeline vs Routed Pipeline

### 8.1 Full Mixtral Pipeline

A full Mixtral pipeline would use Mixtral for every agent.

Benefits:

* Stronger model everywhere
* Simpler model routing
* Consistent model behavior

Drawbacks:

* Much slower
* Higher RAM and VRAM usage
* More CPU offloading
* Longer competition runtime
* Unnecessary for simple tool-based tasks

### 8.2 Routed Pipeline Used by This Project

The project uses Mixtral only for Writer and Critic.

Benefits:

* Faster intermediate steps
* Better use of limited local hardware
* Still demonstrates actual MoE execution
* More practical for live demos
* Lower computational cost

Drawbacks:

* Intermediate reasoning depends on smaller models
* Requires model-routing configuration
* More complex architecture

The routed design is more practical for a local competition project.

---

## 9. MoE Execution Evidence

The system records actual Mixtral usage in the shared state under:

```text
transformer_config
```

Example output:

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
3. System logs
4. Final report methodology section

This proves that Mixtral is actually used in the system, not only mentioned in documentation.

---

## 10. MoE in the Generated Report

The Writer Agent is instructed to include a methodology section explaining:

* The system is local-first
* The workflow is multi-agent
* LangGraph orchestrates the agents
* Ollama runs the local models
* Mixtral 8x7B is used by the Writer and Critic agents

This makes the final report transparent about its own generation process.

---

## 11. Critic Agent and MoE-Based Review

The Critic Agent uses Mixtral to evaluate report quality.

It checks:

| Criterion                   | Purpose                                                                 |
| --------------------------- | ----------------------------------------------------------------------- |
| Accuracy                    | Whether claims are reasonable and source-grounded                       |
| Completeness                | Whether required sections are included                                  |
| Clarity                     | Whether the report is readable                                          |
| Citations                   | Whether numbered citations are present                                  |
| Entity usage                | Whether NER results are included                                        |
| Source classification usage | Whether source categories are discussed                                 |
| Methodology                 | Whether the system explains the agent pipeline and Mixtral/Ollama usage |

The Critic Agent returns:

```text
APPROVE
```

or:

```text
REVISE
```

If it returns `REVISE`, LangGraph routes the workflow back to the Writer Agent.

---

## 12. Practical Performance Considerations

Running Mixtral locally can be expensive on limited hardware.

Possible bottlenecks:

* GPU VRAM
* System RAM
* CPU offloading
* Ollama loading time
* Long report generation
* Critic review latency

The project reduces this cost by:

* Using Qwen3 for faster intermediate agents
* Limiting the number of scraped sources
* Limiting LLM-based NER to top sources
* Limiting revision loops
* Keeping Writer and Critic as the main Mixtral users

This keeps the system usable while still satisfying MoE execution requirements.

---

## 13. Source Topic and Model Topic Alignment

The default test topic is:

```text
The impact of Mixture of Experts architecture on Large Language Model efficiency
```

This topic is strongly aligned with the system design because:

* The research topic discusses MoE
* The Writer and Critic use an actual MoE model
* The report can compare theory with implementation
* The system itself becomes a practical example of MoE usage in an agentic workflow

---

## 14. Strengths of the Project's MoE Design

Strengths:

1. Actual local Mixtral execution
2. Clear model role separation
3. Efficient use of local hardware
4. Strong report generation stage
5. Strong critic review stage
6. Transparent runtime evidence
7. Integration with LangGraph workflow
8. No paid API dependency
9. Suitable for live demonstration
10. Aligned with competition requirements

---

## 15. Limitations of the MoE Design

Limitations:

1. Mixtral can be slow on limited VRAM.
2. Local inference may require CPU offloading.
3. Long reports increase generation time.
4. The project uses a fixed model routing strategy.
5. Some intermediate agents use smaller models.
6. The system does not expose internal expert routing details from Mixtral.
7. The project uses Ollama as the runtime abstraction, so low-level MoE internals are not directly visualized.

---

## 16. Future Improvements

Possible future improvements:

1. Add a dedicated MoE Analysis Agent.
2. Add runtime timing comparison between Qwen3 and Mixtral.
3. Add Fast Mode and Full Mode.
4. Add model selection from the Streamlit UI.
5. Add benchmark tests across multiple topics.
6. Add report quality comparison between dense and MoE model outputs.
7. Add deeper Mixtral runtime metadata if supported by the local runtime.
8. Add caching for Mixtral outputs.
9. Add automatic fallback if Mixtral is unavailable.
10. Add more advanced hallucination detection in the Critic Agent.

---

## 17. Final Summary

The project uses a practical hybrid model strategy.

The main idea is:

```text
Use fast models for routine agent work.
Use Mixtral MoE for high-value writing and critique.
```

This design gives the project:

* Real MoE execution
* Better report quality
* Cost-efficient local inference
* Better runtime practicality
* Clear competition compliance

Mixtral 8x7B is therefore not only part of the project stack. It is actively used as the reasoning engine for the Writer Agent and Critic Agent.
