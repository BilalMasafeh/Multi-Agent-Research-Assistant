# Evaluation Results

## Multi-Agent Research Assistant

This document summarizes the evaluation results, testing process, successful runs, observed outputs, and known limitations of the Multi-Agent Research Assistant.

---

## 1. Evaluation Purpose

The goal of this evaluation is to verify that the system can run as a complete local multi-agent research pipeline and produce a final research report.

The evaluation checks:

1. LangGraph workflow compilation
2. Research Agent execution
3. Source classification
4. Named entity extraction
5. Browser automation
6. ChromaDB vector storage and retrieval
7. MCP-style tool wrapper
8. Analyzer output
9. Mixtral-based Writer Agent
10. Mixtral-based Critic Agent
11. Illustration generation
12. Markdown report export
13. PDF report export
14. Streamlit UI execution

---

## 2. Test Environment

The system was tested on a Linux environment using a local Python virtual environment.

### Runtime

```text
Operating System: Linux
Python: 3.12
Virtual Environment: .venv
LLM Runtime: Ollama
UI: Streamlit
```

### Local Models

```text
qwen3:8b
llama3.1:8b
mixtral:8x7b
nomic-embed-text
```

### Key Libraries

```text
langgraph
langchain
langchain-ollama
playwright
chromadb
spacy
graphviz
streamlit
weasyprint
ddgs
trafilatura
beautifulsoup4
pandas
```

---

## 3. Main Test Topic

The main evaluation topic was:

```text
The impact of Mixture of Experts architecture on Large Language Model efficiency
```

This topic was selected because it directly aligns with the system's use of Mixtral MoE.

---

## 4. Workflow Compilation Test

Command:

```bash
python -c "from graph.workflow import build_workflow; app = build_workflow(); print('Workflow compiled successfully')"
```

Expected output:

```text
Workflow compiled successfully
```

Result:

```text
Passed
```

This confirms that the LangGraph workflow compiles correctly.

---

## 5. Browser Agent Test

Command:

```bash
python test_browser.py
```

Observed successful behavior:

```text
Testing browser search...
{
  "query": "Mixture of Experts LLM efficiency",
  "results": [
    {
      "title": "When Model Merging Breaks Routing: Training-Free Calibration for MoE",
      "href": "https://arxiv.org/abs/2606.03391"
    },
    ...
  ],
  "fallback_used": "arxiv_browser_search"
}

Testing page extraction...
Mixture of Experts Explained
[
  "Mixture of Experts Explained",
  "Table of Contents",
  "TL;DR",
  "What is a Mixture of Experts (MoE)?",
  "A Brief History of MoEs"
]
```

Result:

```text
Passed
```

The Browser Agent successfully used Playwright for:

* Browser-based academic search
* arXiv fallback
* Page title extraction
* Heading extraction
* Dynamic page inspection

---

## 6. ChromaDB Test

Command:

```bash
python test_chroma.py
```

Before running the full pipeline, the expected count may be:

```text
Chroma count: 0
Query test: []
```

This is normal because the database is empty before sources are stored.

After running the full pipeline, the expected result is:

```text
Chroma count: greater than 0
```

Result:

```text
Passed after full pipeline run
```

The Vector Store Agent stores classified source documents into ChromaDB and retrieves relevant documents for the topic.

---

## 7. MCP Tool Wrapper Test

Command:

```bash
python mcp_server/server.py
```

Observed successful output:

```text
Available MCP-like tools:
- web_search
- scrape_url
- browser_extract_page
- browser_search
- chroma_query
```

Observed browser tool result:

```text
browser_search ok=True
fallback_used: arxiv_browser_search
```

Observed Chroma tool result:

```text
chroma_query ok=True
```

Result:

```text
Passed
```

The local MCP-style wrapper successfully exposes project tools through a unified interface.

---

## 8. Full Pipeline Test

Command:

```bash
python main.py
```

Observed successful output example:

```text
Starting LangGraph Multi-Agent Research Assistant...
Topic: The impact of Mixture of Experts architecture on Large Language Model efficiency

Report saved to: reports/report_<topic>_<timestamp>.md
PDF saved to: reports/report_<topic>_<timestamp>.pdf

========== FINAL PIPELINE SUMMARY ==========
Status: approved
Raw sources: 12
Classified sources: 12
Entities: 100
Themes: 5
Critic score: 9
Revision count: 0
```

Result:

```text
Passed
```

The full pipeline completed and produced both Markdown and PDF reports.

---

## 9. Successful Agent Logs

A successful run includes logs similar to:

```text
Research Agent: generating strong topic-specific research queries.
Research Agent: generated 5 cleaned search queries.
Research Agent: collected unique search results.
Research Agent: scraped usable sources.
Classification Agent: classifying sources by category and relevance.
Classification Agent: classified sources.
NER Agent: extracting, correcting, and filtering named entities.
NER Agent: extracted unique cleaned entities.
Browser Agent: starting Playwright browser automation actions.
Vector Store Agent: storing classified sources in ChromaDB.
MCP Agent: initializing MCP-like local tool server.
Analyzer Agent: organizing findings, themes, contradictions, browser results, vector retrieval results, and outline.
Analyzer Agent: created organized themes.
Writer Agent: writing report using Mixtral MoE model through Ollama.
Writer Agent: draft report generated with Mixtral.
Critic Agent: reviewing report using Mixtral MoE model through Ollama.
Critic Agent: score=9, decision=APPROVE.
Orchestrator: Critic approved the report. Routing to Illustration Agent.
Illustration Agent: generating local academic diagrams.
Illustration Agent: generated 3 diagrams.
```

This confirms that all main agents executed.

---

## 10. Mixtral MoE Evidence

The system records Mixtral execution evidence in `transformer_config`.

Observed evidence:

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

Result:

```text
Passed
```

This confirms that Mixtral was actually used by the Writer and Critic agents.

---

## 11. Report Output Evaluation

The report output includes:

| Section                         | Status  |
| ------------------------------- | ------- |
| Executive Summary               | Present |
| Introduction                    | Present |
| Background and Core Concepts    | Present |
| Key Themes and Findings         | Present |
| Named Entity Extraction Summary | Present |
| Source Classification Summary   | Present |
| Browser Automation Evidence     | Present |
| Vector Store Retrieval Evidence | Present |
| Multi-Agent System Methodology  | Present |
| Challenges and Limitations      | Present |
| Conclusion                      | Present |
| References                      | Present |

Result:

```text
Passed
```

---

## 12. Source Quality Evaluation

A successful run commonly collects approximately:

```text
Raw sources: 12
Classified sources: 12
```

Source types include:

* Technical papers
* Official documentation
* Technical blog posts
* Research-related articles

Source filtering removes or reduces:

* Dictionary pages
* Social media
* Weak pages
* Blocked pages
* Duplicate search results
* Low-content pages

Result:

```text
Passed
```

---

## 13. NER Evaluation

A successful run extracts approximately:

```text
Entities: 100
```

Example extracted entities:

```text
Mixture of Experts
Artificial Intelligence
Large Language Model
Mixtral
Feed-Forward Network
GPU
Natural Language Processing
Switch Transformer
DeepSeek
MoIIE
```

NER improvements include:

* Label correction
* AI-specific entity normalization
* Frequency aggregation
* Removal of generic weak entities
* Source URL tracking

Result:

```text
Passed
```

---

## 14. Browser / LAM Evaluation

Browser Agent capabilities tested:

| Feature                 | Status |
| ----------------------- | ------ |
| Playwright launch       | Passed |
| Browser-based search    | Passed |
| arXiv fallback          | Passed |
| Page title extraction   | Passed |
| Heading extraction      | Passed |
| Link extraction         | Passed |
| Visible text extraction | Passed |

Result:

```text
Passed
```

---

## 15. ChromaDB Evaluation

Vector Store Agent capabilities tested:

| Feature                               | Status                     |
| ------------------------------------- | -------------------------- |
| Local ChromaDB initialization         | Passed                     |
| Persistent storage path               | Passed                     |
| Source upsert                         | Passed after full pipeline |
| Query retrieval                       | Passed after full pipeline |
| Retrieval evidence passed to Analyzer | Passed                     |

Result:

```text
Passed
```

---

## 16. MCP Evaluation

MCP-style tool wrapper capabilities tested:

| Tool                   | Status               |
| ---------------------- | -------------------- |
| `web_search`           | Available            |
| `scrape_url`           | Available            |
| `browser_extract_page` | Available            |
| `browser_search`       | Available and tested |
| `chroma_query`         | Available and tested |

Result:

```text
Passed
```

---

## 17. Illustration Evaluation

The Illustration Agent generates:

```text
generated_images/moe_architecture.svg
generated_images/agent_workflow.svg
generated_images/moe_tradeoffs.svg
```

Result:

```text
Passed
```

The diagrams are inserted into the Markdown report and can appear in the PDF export.

---

## 18. PDF Export Evaluation

PDF export produces:

```text
reports/report_<topic>_<timestamp>.pdf
```

Result:

```text
Passed
```

The PDF exporter uses WeasyPrint and supports Markdown-generated HTML.

---

## 19. Streamlit UI Evaluation

Command:

```bash
streamlit run app.py
```

Expected URL:

```text
http://localhost:8501
```

UI tabs:

* Final Report
* Sources
* Entities
* Findings
* Browser / LAM
* ChromaDB
* MCP
* Illustrations
* Logs
* Model Evidence

Result:

```text
Passed
```

The UI successfully provides an interactive demo interface.

---

## 20. Performance Notes

The full pipeline can take time because:

* Mixtral 8x7B is large
* Browser automation uses Playwright
* Web scraping depends on website response time
* ChromaDB may initialize embedding models
* PDF export requires rendering
* The system processes multiple sources

The heaviest stages are:

```text
Writer Agent / Mixtral
Critic Agent / Mixtral
```

This is expected because these stages perform the most complex reasoning.

---

## 21. Known Issues Observed During Testing

### 21.1 DuckDuckGo Headless Search May Return Empty Results

Solution:

```text
Browser Agent falls back to arXiv browser search.
```

Status:

```text
Handled
```

### 21.2 Graphviz `dot` Not Found

Error:

```text
failed to execute PosixPath('dot')
```

Solution:

```bash
sudo apt install -y graphviz
```

Status:

```text
Handled
```

### 21.3 Empty ChromaDB Before First Full Run

Before the full pipeline stores documents, `test_chroma.py` may show:

```text
Chroma count: 0
Query test: []
```

Solution:

```text
Run python main.py once to store sources.
```

Status:

```text
Expected behavior
```

### 21.4 Some Websites Block Scraping

Examples:

```text
403 Forbidden
406 Not Acceptable
```

Solution:

```text
The Research Agent logs the error, skips the blocked source, and continues.
```

Status:

```text
Handled
```

---

## 22. Evaluation Summary

| Component               | Status |
| ----------------------- | ------ |
| LangGraph workflow      | Passed |
| Research Agent          | Passed |
| Classification Agent    | Passed |
| NER Agent               | Passed |
| Browser Agent           | Passed |
| Vector Store Agent      | Passed |
| MCP Agent               | Passed |
| Analyzer Agent          | Passed |
| Writer Agent            | Passed |
| Critic Agent            | Passed |
| Illustration Agent      | Passed |
| Markdown export         | Passed |
| PDF export              | Passed |
| Streamlit UI            | Passed |
| Local Mixtral execution | Passed |

---

## 23. Final Result

The system successfully demonstrates a full local multi-agent research assistant with:

* LangGraph orchestration
* Local Ollama models
* Mixtral MoE writing and criticism
* Web source collection
* Source classification
* Named entity extraction
* Browser automation
* ChromaDB retrieval
* MCP-style tool access
* Report generation
* Critic review
* Diagram generation
* Markdown and PDF export
* Streamlit UI

The project is ready for final demonstration after generating sample reports and verifying all commands before presentation.
