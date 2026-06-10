# Multi-Agent Research Assistant

A local-first Multi-Agent Research Assistant that automatically researches a user-defined topic, gathers web sources, classifies them, extracts named entities, analyzes findings, writes a cited academic report, reviews it, generates diagrams, and exports the final output as Markdown and PDF.

The system is designed for the AI multi-agent research competition and follows the required architecture using LangGraph, LangChain, Ollama, Mixtral MoE, Playwright, ChromaDB, MCP-style tool integration, and Streamlit.

---

## 1. Project Overview

The goal of this project is to build an autonomous research assistant capable of producing structured research reports from unknown topics.

Given a research topic, the system:

1. Generates focused search queries.
2. Searches the web for relevant sources.
3. Scrapes usable source content.
4. Classifies sources by type and relevance.
5. Extracts named entities.
6. Uses browser automation for dynamic page extraction.
7. Stores and retrieves source content using ChromaDB.
8. Runs MCP-style tool calls through a local tool wrapper.
9. Analyzes themes, gaps, and findings.
10. Writes an academic Markdown report using Mixtral MoE through Ollama.
11. Reviews the report using a Critic Agent.
12. Generates local diagrams.
13. Exports Markdown and PDF reports.
14. Provides a Streamlit UI for demo and interaction.

---

## 2. Tech Stack

| Component          | Technology                       |
| ------------------ | -------------------------------- |
| Orchestration      | LangGraph                        |
| Agent Framework    | LangChain / LangGraph            |
| LLM Runtime        | Ollama                           |
| MoE Model          | Mixtral 8x7B                     |
| Fast Model         | Qwen3 8B                         |
| Backup Model       | Llama 3.1 8B                     |
| Vector Store       | ChromaDB                         |
| Browser Automation | Playwright                       |
| Search             | DDGS + Browser Search fallback   |
| Scraping           | Trafilatura + BeautifulSoup      |
| NER                | spaCy + LLM correction           |
| UI                 | Streamlit                        |
| Reports            | Markdown + PDF                   |
| Diagrams           | Graphviz                         |
| MCP                | Local MCP-style tool wrapper     |
| OS                 | Linux                            |
| Execution          | Fully local-first through Ollama |

---

## 3. Agents

The system includes the following agents:

| Agent                | Role                                                            |
| -------------------- | --------------------------------------------------------------- |
| Orchestrator Agent   | Controls the full workflow using LangGraph                      |
| Research Agent       | Generates search queries, searches the web, and scrapes sources |
| Classification Agent | Classifies sources by category and relevance                    |
| NER Agent            | Extracts and cleans named entities                              |
| Browser Agent        | Uses Playwright for LAM-style browser automation                |
| Vector Store Agent   | Stores and retrieves sources through ChromaDB                   |
| MCP Agent            | Demonstrates MCP-like access to project tools                   |
| Analyzer Agent       | Organizes findings into themes and a report outline             |
| Writer Agent         | Uses Mixtral 8x7B through Ollama to write the report            |
| Critic Agent         | Uses Mixtral 8x7B through Ollama to review and score the report |
| Illustration Agent   | Generates local diagrams and inserts them into the report       |

---

## 4. Workflow

```text
User Topic
   ↓
Research Agent
   ↓
Classification Agent
   ↓
NER Agent
   ↓
Browser Agent / Playwright
   ↓
Vector Store Agent / ChromaDB
   ↓
MCP Agent
   ↓
Analyzer Agent
   ↓
Writer Agent / Mixtral MoE
   ↓
Critic Agent / Mixtral MoE
   ├── Revise → Writer Agent
   └── Approve → Illustration Agent
                     ↓
              Markdown + PDF Report
```

---

## 5. Project Structure

```text
multi-agent-research-assistant/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── .env
│
├── agents/
│   ├── research_agent.py
│   ├── classification_agent.py
│   ├── ner_agent.py
│   ├── browser_agent.py
│   ├── vectorstore_agent.py
│   ├── mcp_agent.py
│   ├── analyzer_agent.py
│   ├── writer_agent.py
│   ├── critic_agent.py
│   └── illustration_agent.py
│
├── graph/
│   ├── state.py
│   └── workflow.py
│
├── tools/
│   ├── search_tool.py
│   ├── scraper_tool.py
│   ├── browser_tool.py
│   ├── source_quality.py
│   ├── text_cleaning.py
│   ├── json_utils.py
│   ├── llm_factory.py
│   └── pdf_exporter.py
│
├── vectorstore/
│   └── chroma_manager.py
│
├── mcp_server/
│   └── server.py
│
├── docs/
│   ├── technical_documentation.md
│   ├── transformer_analysis.md
│   ├── moe_comparison.md
│   ├── demo_script.md
│   └── evaluation_results.md
│
├── reports/
├── generated_images/
├── data/
└── logs/
```

---

## 6. Installation

### 6.1 Install system dependencies

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3-pip git curl build-essential graphviz
```

For PDF export:

```bash
sudo apt install -y libpango-1.0-0 libpangoft2-1.0-0 libcairo2 libgdk-pixbuf-2.0-0 libffi-dev shared-mime-info
```

### 6.2 Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Start Ollama:

```bash
ollama serve
```

### 6.3 Pull required models

```bash
ollama pull qwen3:8b
ollama pull llama3.1:8b
ollama pull mixtral:8x7b
ollama pull nomic-embed-text
```

### 6.4 Create Python environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
playwright install chromium
```

---

## 7. Environment Variables

Create a `.env` file in the project root:

```env
OLLAMA_BASE_URL=http://localhost:11434

FAST_MODEL=qwen3:8b
BACKUP_MODEL=llama3.1:8b
MOE_MODEL=mixtral:8x7b
EMBEDDING_MODEL=nomic-embed-text

MAX_SEARCH_RESULTS=15
MAX_SOURCES_TO_SCRAPE=12
MAX_NER_LLM_SOURCES=6
MAX_REVISIONS=3

REPORTS_DIR=reports
GENERATED_IMAGES_DIR=generated_images
CHROMA_DIR=data/chroma
```

### Quick Start Options

**Demo mode** (no Mixtral required, runs in minutes):
```bash
cp .env.demo .env
python main.py
```

**Full mode** (requires `ollama pull mixtral:8x7b` — ~26GB download):
```bash
cp .env.full .env
python main.py
```

---

## 8. How to Run

### 8.1 Run from terminal

```bash
python main.py
```

Run with a custom topic:

```bash
python main.py --topic "The role of retrieval augmented generation in reducing hallucinations in large language models"
```

### 8.2 Run Streamlit UI

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

## 9. Testing Commands

Compile the LangGraph workflow:

```bash
python -c "from graph.workflow import build_workflow; app = build_workflow(); print('Workflow compiled successfully')"
```

Test browser automation:

```bash
pytest tests/test_browser.py -v
```

Test ChromaDB:

```bash
pytest tests/test_chroma.py -v
```

Test MCP-style server:

```bash
python mcp_server/server.py
```

Run the full terminal pipeline:

```bash
python main.py
```

Run the full UI:

```bash
streamlit run app.py
```

---

## 10. Outputs

The system produces:

```text
reports/
  report_<topic>_<timestamp>.md
  report_<topic>_<timestamp>.pdf

generated_images/
  moe_architecture.svg
  agent_workflow.svg
  moe_tradeoffs.svg
```

The Markdown report includes:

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

## 11. Competition Compliance

| Requirement              | Implementation                         |
| ------------------------ | -------------------------------------- |
| Multi-agent system       | Implemented through specialized agents |
| LangGraph orchestration  | `graph/workflow.py`                    |
| Transformer-based LLM    | Ollama models                          |
| MoE model                | Mixtral 8x7B used by Writer and Critic |
| Web research             | Search + scraping tools                |
| Source classification    | Classification Agent                   |
| Named Entity Recognition | spaCy + LLM correction                 |
| Browser Agent / LAM      | Playwright Browser Agent               |
| MCP                      | Local MCP-style tool wrapper           |
| Vector store             | ChromaDB                               |
| Illustration generation  | Graphviz Illustration Agent            |
| Report writing           | Writer Agent                           |
| Critic review            | Critic Agent                           |
| Markdown output          | Saved in `reports/`                    |
| PDF output               | WeasyPrint exporter                    |
| UI                       | Streamlit                              |
| Local-first execution    | Ollama + local tools                   |

---

## 12. Why Mixtral MoE?

Mixtral 8x7B is used as the system's Mixture-of-Experts model for high-value reasoning tasks:

* Writer Agent
* Critic Agent

This ensures that the system does not only discuss Mixture of Experts theoretically, but also executes a Mixture-of-Experts model locally through Ollama.

---

## 13. Why LangGraph?

LangGraph is used because the project requires a structured multi-agent workflow with conditional routing.

The graph supports:

* Sequential agent execution
* Shared state between agents
* Conditional critic review
* Revision loops
* Final approval routing
* Clear orchestration logic

The key workflow is implemented in:

```text
graph/workflow.py
```

---

## 14. Why Playwright?

Playwright is used by the Browser Agent to demonstrate LAM-style browser automation.

The Browser Agent can:

* Open web pages in a real browser context
* Extract page titles
* Extract headings
* Extract links
* Extract visible text
* Perform browser-based academic search with arXiv fallback

This proves that the system is not limited to normal API-based search.

---

## 15. Why ChromaDB?

ChromaDB is used as the vector store layer.

The Vector Store Agent:

* Stores classified sources
* Retrieves relevant source content
* Provides retrieval evidence to the Analyzer Agent
* Supports future RAG-style extensions

This improves evidence reuse and makes the system more scalable.

---

## 16. Why MCP-style Tool Integration?

The project includes a real MCP server (`mcp_server/server.py`) built with the
official MCP Python SDK, communicating over stdio via JSON-RPC 2.0. It exposes
five tools: `web_search`, `scrape_url`, `browser_extract_page`, `browser_search`,
and `chroma_query`.

Run the server standalone:
```bash
python mcp_server/server.py
```

The MCP Agent calls tools via the stdio transport and falls back to the local
wrapper if the server is unavailable.

---

## 17. Cost Efficiency

The system is local-first and does not require paid LLM APIs.

Cost-saving choices:

* Ollama for local LLM execution
* Mixtral locally instead of paid API calls
* Open-source scraping and browser tools
* ChromaDB local vector storage
* Graphviz local diagram generation

---

## 18. Error Handling

The system includes several fallback and error-handling mechanisms:

* Search result filtering and source-quality scoring
* Scraper fallback using BeautifulSoup
* Browser search fallback to arXiv
* JSON extraction fallback for LLM outputs
* Robust fallback themes in the Analyzer Agent
* Critic revision loop with maximum revision limit
* PDF export error handling
* ChromaDB query error handling
* MCP tool call error handling

---

## 19. Known Limitations

* Mixtral can be slow on machines with limited VRAM.
* Some websites block scraping.
* Browser search may fall back to arXiv if DuckDuckGo blocks headless results.
* PDF export depends on Linux system libraries.
* ChromaDB retrieval quality depends on stored source quality.
* The local MCP wrapper is MCP-style and not a full external MCP protocol server.

---

## 20. Future Improvements

Potential future improvements include:

* Add a full official MCP protocol server implementation.
* Add advanced semantic chunking for ChromaDB.
* Add optional local diffusion model image generation.
* Add parallel scraping for faster research.
* Add caching for repeated topics.
* Add Fast Mode and Full Mode execution profiles.
* Add more advanced citation verification.
* Add support for multiple report formats.
* Add database-backed run history.
* Add user-selectable model routing.

---

## 21. Example Topics

The system can be tested with topics such as:

```text
The impact of Mixture of Experts architecture on Large Language Model efficiency
```

```text
The role of retrieval augmented generation in reducing hallucinations in large language models
```

```text
The use of AI agents in automated scientific research workflows
```

---

## 22. Final Notes

This project demonstrates a full local multi-agent research pipeline combining:

* LangGraph orchestration
* Local LLM execution
* Mixtral MoE reasoning
* Web research
* Browser automation
* Source classification
* Named entity extraction
* Vector retrieval
* MCP-style tool integration
* Automated report writing
* Critic review
* Diagram generation
* Markdown and PDF export
* Streamlit UI

The result is a complete research assistant that can generate structured, evidence-based reports from unknown research topics.
