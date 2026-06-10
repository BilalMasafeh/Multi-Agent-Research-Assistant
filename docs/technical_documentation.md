# Technical Documentation

## Multi-Agent Research Assistant

This document explains the technical design, architecture, workflow, agents, tools, and execution process of the Multi-Agent Research Assistant.

---

## 1. System Purpose

The system is designed to automatically research an unknown topic and produce a structured academic report.

The system performs:

1. Web research
2. Source scraping
3. Source classification
4. Named Entity Recognition
5. Browser automation
6. Vector storage and retrieval
7. MCP-style tool access
8. Research analysis
9. Report generation
10. Critic review
11. Diagram generation
12. Markdown and PDF export
13. Streamlit-based UI interaction

The full system runs locally on Linux using Ollama and open-source tools.

---

## 2. High-Level Architecture

The system follows a multi-agent architecture controlled by LangGraph.

```text
User Topic
   ↓
Research Agent
   ↓
Classification Agent
   ↓
NER Agent
   ↓
Browser Agent
   ↓
Vector Store Agent
   ↓
MCP Agent
   ↓
Analyzer Agent
   ↓
Writer Agent
   ↓
Critic Agent
   ├── Revision Required → Writer Agent
   └── Approved → Illustration Agent
                    ↓
              Final Report
```

---

## 3. Core Technologies

| Layer                  | Technology                     |
| ---------------------- | ------------------------------ |
| Workflow orchestration | LangGraph                      |
| Agent framework        | LangChain / LangGraph          |
| Local LLM runtime      | Ollama                         |
| MoE model              | Mixtral 8x7B                   |
| Fast model             | Qwen3 8B                       |
| Backup model           | Llama 3.1 8B                   |
| Browser automation     | Playwright                     |
| Vector database        | ChromaDB                       |
| NER                    | spaCy + LLM refinement         |
| Search                 | DDGS + browser search fallback |
| Scraping               | Trafilatura + BeautifulSoup    |
| Diagrams               | Graphviz                       |
| PDF export             | WeasyPrint                     |
| UI                     | Streamlit                      |
| Tool wrapper           | MCP-style local server         |

---

## 4. LangGraph Orchestration

The orchestrator is implemented in:

```text
graph/workflow.py
```

The shared state schema is implemented in:

```text
graph/state.py
```

LangGraph is responsible for:

* Defining each agent as a graph node
* Passing shared state between agents
* Controlling execution order
* Handling conditional routing after critic review
* Supporting revision loops
* Routing approved reports to the Illustration Agent

The main conditional edge is:

```text
Critic Agent
  ├── approve → Illustration Agent → END
  └── revise → Writer Agent → Critic Agent
```

---

## 5. Shared State

The workflow uses a shared `ResearchState` object.

Important state fields include:

| Field                  | Purpose                            |
| ---------------------- | ---------------------------------- |
| `topic`                | User research topic                |
| `sub_questions`        | Generated research queries         |
| `raw_sources`          | Scraped source data                |
| `classified_sources`   | Classified and ranked sources      |
| `entities`             | Extracted named entities           |
| `entity_relationships` | Co-occurrence relationships        |
| `browser_results`      | Playwright browser outputs         |
| `retrieval_results`    | ChromaDB retrieval outputs         |
| `mcp_results`          | MCP-style tool wrapper outputs     |
| `organized_findings`   | Analyzer-generated themes          |
| `outline`              | Report outline                     |
| `draft`                | Draft report                       |
| `final_report`         | Approved final report              |
| `illustrations`        | Generated diagram paths            |
| `critic_feedback`      | Critic review comments             |
| `critic_score`         | Critic score                       |
| `revision_count`       | Number of revision loops           |
| `transformer_config`   | Model/runtime evidence             |
| `moe_analysis`         | Optional MoE-related analysis data |
| `status`               | Current workflow status            |
| `logs`                 | Execution logs                     |

---

## 6. Agent Details

### 6.1 Research Agent

File:

```text
agents/research_agent.py
```

Responsibilities:

* Generate topic-specific research queries
* Search the web
* Filter weak or irrelevant results
* Scrape usable source content
* Store raw source data

Tools used:

```text
tools/search_tool.py
tools/scraper_tool.py
tools/source_quality.py
tools/text_cleaning.py
```

The Research Agent improves source quality by:

* Blocking low-quality domains
* Prioritizing academic and official sources
* Removing duplicate URLs
* Ranking sources by quality score
* Skipping weak or short content
* Cleaning noisy search result titles

---

### 6.2 Classification Agent

File:

```text
agents/classification_agent.py
```

Responsibilities:

* Classify each source by type
* Assign relevance level
* Assign numeric relevance score
* Explain the classification reason
* Sort sources by relevance and quality

Supported categories include:

```text
technical_paper
official_documentation
news_article
blog_or_tutorial
dataset
opinion
company_page
other
```

This helps the final report explain source diversity and credibility.

---

### 6.3 NER Agent

File:

```text
agents/ner_agent.py
```

Responsibilities:

* Extract named entities using spaCy
* Refine AI-specific entities using an LLM
* Correct labels for models, methods, organizations, and technologies
* Aggregate entity frequencies
* Build simple source-based co-occurrence relationships

Entity labels include:

```text
PERSON
ORG
DATE
GPE
LOC
TECHNOLOGY
MODEL
METHOD
DATASET
```

The NER Agent includes custom correction rules for AI and machine learning terms such as:

```text
Mixture of Experts
Mixtral
Switch Transformer
GPU
Large Language Model
Artificial Intelligence
Feed-Forward Network
Natural Language Processing
```

The goal is to make the extracted entity registry useful for the final research report and for the competition requirement related to named entity recognition.

---

### 6.4 Browser Agent

File:

```text
agents/browser_agent.py
```

Browser tool:

```text
tools/browser_tool.py
```

Responsibilities:

* Demonstrate LAM-style browser automation
* Perform browser-based search
* Fall back to arXiv browser search when DuckDuckGo blocks headless results
* Open top source pages using Playwright
* Extract titles, headings, links, and visible text

The Browser Agent proves that the system can interact with real web pages, not only API-based search.

Browser outputs are stored in:

```text
browser_results
```

---

### 6.5 Vector Store Agent

File:

```text
agents/vectorstore_agent.py
```

ChromaDB manager:

```text
vectorstore/chroma_manager.py
```

Responsibilities:

* Store classified sources in ChromaDB
* Query relevant documents for the research topic
* Return retrieval evidence to the Analyzer Agent

The Vector Store Agent adds a retrieval layer that can support RAG-style workflows and evidence reuse.

Vector retrieval outputs are stored in:

```text
retrieval_results
```

---

### 6.6 MCP Agent

File:

```text
agents/mcp_agent.py
```

MCP-like server:

```text
mcp_server/server.py
```

Responsibilities:

* Demonstrate MCP-style tool access
* List available tools
* Call browser search through the MCP wrapper
* Call ChromaDB query through the MCP wrapper
* Store MCP evidence in the workflow state

Available MCP-style tools:

```text
web_search
scrape_url
browser_extract_page
browser_search
chroma_query
```

The project uses a local MCP-style wrapper rather than a full external MCP protocol server. This still demonstrates the concept of a unified tool interface for the agent system.

---

### 6.7 Analyzer Agent

File:

```text
agents/analyzer_agent.py
```

Responsibilities:

* Analyze classified sources
* Use named entities
* Use browser evidence
* Use vector retrieval evidence
* Identify 4 to 6 research themes
* Detect limitations, gaps, and contradictions
* Create a structured report outline

If the LLM returns too few themes, the Analyzer Agent uses robust fallback themes. This improves reliability during live demos and competition runs.

---

### 6.8 Writer Agent

File:

```text
agents/writer_agent.py
```

Responsibilities:

* Generate the academic Markdown report
* Use the provided source list only
* Include citations such as `[1]`, `[2]`, and `[3]`
* Include a Named Entity Extraction summary
* Include a Source Classification summary
* Include Browser Automation evidence
* Include Vector Store retrieval evidence
* Include Multi-Agent System methodology
* Mention local Ollama execution and Mixtral usage in the methodology section

Model used:

```text
mixtral:8x7b
```

The Writer Agent is one of the two main agents that actually executes the MoE model.

---

### 6.9 Critic Agent

File:

```text
agents/critic_agent.py
```

Responsibilities:

* Review the generated report
* Score the report based on accuracy, completeness, clarity, citations, entity usage, source classification usage, and methodology
* Decide whether to approve or request revision
* Trigger the Writer Agent again if revision is needed
* Prevent endless loops using `MAX_REVISIONS`

Model used:

```text
mixtral:8x7b
```

The Critic Agent provides quality control and makes the final report more reliable.

---

### 6.10 Illustration Agent

File:

```text
agents/illustration_agent.py
```

Responsibilities:

* Generate local Graphviz diagrams
* Insert diagrams into the Markdown report
* Add illustration metadata to workflow state

Generated diagrams:

```text
moe_architecture.svg
agent_workflow.svg
moe_tradeoffs.svg
```

Output folder:

```text
generated_images/
```

The Illustration Agent improves report readability and satisfies the requirement for visual report elements.

---

## 7. Tool Layer

The project separates agent logic from tool logic.

Important tools:

| Tool file                 | Purpose                                 |
| ------------------------- | --------------------------------------- |
| `tools/search_tool.py`    | Web search                              |
| `tools/scraper_tool.py`   | URL scraping                            |
| `tools/browser_tool.py`   | Playwright browser automation           |
| `tools/source_quality.py` | Source filtering and quality scoring    |
| `tools/text_cleaning.py`  | Title and text cleaning                 |
| `tools/json_utils.py`     | Robust JSON extraction from LLM outputs |
| `tools/llm_factory.py`    | Ollama model configuration              |
| `tools/pdf_exporter.py`   | Markdown to PDF export                  |

This modular structure makes the project easier to maintain and extend.

---

## 8. Model Routing

Model routing is configured in:

```text
config/settings.py
```

The project uses different models for different agent roles:

| Role           | Model            |
| -------------- | ---------------- |
| Research       | Qwen3 8B         |
| Classification | Qwen3 8B         |
| NER            | Qwen3 8B + spaCy |
| Browser        | Qwen3 8B         |
| Analyzer       | Qwen3 8B         |
| Writer         | Mixtral 8x7B     |
| Critic         | Mixtral 8x7B     |
| Illustration   | Qwen3 8B         |
| MoE Analysis   | Mixtral 8x7B     |

This routing balances quality and speed.

Mixtral is reserved for high-value reasoning tasks because it is heavier than the fast model.

---

## 9. Local Execution

The system runs locally using Ollama.

Required models:

```bash
ollama pull qwen3:8b
ollama pull llama3.1:8b
ollama pull mixtral:8x7b
ollama pull nomic-embed-text
```

The local-first design reduces cost and avoids dependency on paid LLM APIs.

---

## 10. Report Generation

The final report is generated as Markdown and converted to PDF.

Markdown output:

```text
reports/report_<topic>_<timestamp>.md
```

PDF output:

```text
reports/report_<topic>_<timestamp>.pdf
```

The report includes:

* Executive Summary
* Introduction
* Background and Core Concepts
* Key Themes and Findings
* Named Entity Extraction Summary
* Source Classification Summary
* Browser Automation Evidence
* Vector Store Retrieval Evidence
* Multi-Agent System Methodology
* Challenges and Limitations
* Conclusion
* References

---

## 11. Streamlit UI

The UI is implemented in:

```text
app.py
```

The UI provides:

* Topic input
* Run button
* Pipeline metrics
* Download buttons for Markdown and PDF
* Final report preview
* Sources table
* Entities table
* Findings view
* Browser/LAM tab
* ChromaDB tab
* MCP tab
* Illustrations tab
* Logs tab
* Model evidence tab

Run it with:

```bash
streamlit run app.py
```

The UI is useful for live demonstration because it shows the whole pipeline visually instead of only printing terminal logs.

---

## 12. Error Handling and Fallbacks

The project includes fallback mechanisms:

| Failure case                    | Fallback                               |
| ------------------------------- | -------------------------------------- |
| Search returns poor results     | Source quality filtering               |
| DuckDuckGo browser search fails | arXiv browser fallback                 |
| Scraping fails                  | BeautifulSoup fallback                 |
| LLM returns invalid JSON        | JSON extraction helpers                |
| Analyzer returns too few themes | Robust fallback themes                 |
| Critic requests revision        | Writer revision loop                   |
| Too many revisions              | Max revision limit                     |
| PDF export fails                | Error message without stopping the app |
| Chroma query fails              | Error result object                    |
| MCP tool fails                  | Tool-level error response              |
| Website blocks scraping         | Skip source and continue               |

These fallbacks are important because web research is unstable by nature.

---

## 13. Performance Considerations

Mixtral 8x7B is the heaviest model in the system.

Main performance costs:

* Writer Agent
* Critic Agent
* Web scraping
* Browser automation
* PDF export

The system limits workload by:

* Scraping a controlled number of sources
* Running LLM-based NER on top sources only
* Limiting revision loops
* Using Qwen3 for faster intermediate agents
* Using Mixtral only for high-value reasoning stages

Important configuration values:

```env
MAX_SEARCH_RESULTS=15
MAX_SOURCES_TO_SCRAPE=12
MAX_NER_LLM_SOURCES=6
MAX_REVISIONS=3
```

---

## 14. Security and Privacy

The system runs locally and does not require paid cloud LLM APIs.

Data is stored locally in:

```text
reports/
generated_images/
data/chroma/
```

No API keys are required for the default setup.

The system still accesses public websites for research and scraping, so internet access is required for the research pipeline.

---

## 15. Known Limitations

* Some websites block scraping or headless browsing.
* Mixtral may be slow on limited GPU/VRAM.
* ChromaDB retrieval depends on the quality of stored content.
* The MCP layer is MCP-style and local, not a full external MCP protocol server implementation.
* Graphviz must be installed as a system package.
* PDF export requires Linux rendering libraries.
* The quality of final output depends on the quality of retrieved sources.
* Some dynamic websites may require longer Playwright timeouts.

---

## 16. Future Improvements

Possible improvements:

1. Add full official MCP protocol compatibility.
2. Add source caching.
3. Add parallel scraping.
4. Add advanced semantic chunking.
5. Add citation verification.
6. Add full local diffusion image generation.
7. Add Fast Mode and Full Mode settings.
8. Add persistent run history.
9. Add user-selectable models.
10. Add export to DOCX and HTML.
11. Add benchmark-based quality scoring.
12. Add a run history dashboard in Streamlit.
13. Add automatic source deduplication across old ChromaDB runs.
14. Add stricter hallucination detection in the Critic Agent.
15. Add automatic report comparison across multiple topics.

---

## 17. Summary

The Multi-Agent Research Assistant is a complete local-first research system.

It combines:

* Multi-agent orchestration
* Local LLM inference
* MoE model execution
* Web research
* Browser automation
* Source classification
* Named entity extraction
* Vector retrieval
* MCP-style tool integration
* Report writing
* Critic review
* Diagram generation
* Streamlit UI
* Markdown and PDF export

This makes it suitable for an AI agent competition where the goal is to produce high-quality research reports from unknown topics using a structured agentic workflow.
