# Demo Script

## Multi-Agent Research Assistant

This document provides a 10-minute demo script for presenting the Multi-Agent Research Assistant in a competition or university setting.

---

## 1. Demo Goal

The goal of this demo is to show that the system can take an unknown research topic and automatically produce a structured, cited, illustrated research report using a local multi-agent AI pipeline.

The demo should prove that the system includes:

* LangGraph orchestration
* Multiple specialized agents
* Local Ollama execution
* Mixtral MoE model usage
* Web research and scraping
* Source classification
* Named entity extraction
* Browser automation with Playwright
* ChromaDB vector retrieval
* MCP-style tool integration
* Writer and Critic agents
* Illustration generation
* Markdown and PDF export
* Streamlit UI

---

## 2. Recommended Demo Topic

Use the default topic:

```text
The impact of Mixture of Experts architecture on Large Language Model efficiency
```

This topic is ideal because it aligns with the system design:

* The topic itself is about Mixture of Experts.
* The system uses Mixtral 8x7B, which is a Mixture-of-Experts model.
* The final report can discuss MoE both as a research topic and as part of the system methodology.

---

## 3. Pre-Demo Checklist

Before starting the demo, confirm the following:

```bash
source .venv/bin/activate
```

Check Ollama models:

```bash
ollama list
```

Required models:

```text
qwen3:8b
llama3.1:8b
mixtral:8x7b
nomic-embed-text
```

Check LangGraph workflow:

```bash
python -c "from graph.workflow import build_workflow; app = build_workflow(); print('Workflow compiled successfully')"
```

Check Browser Agent:

```bash
python test_browser.py
```

Check ChromaDB:

```bash
python test_chroma.py
```

Check MCP tools:

```bash
python mcp_server/server.py
```

Run Streamlit:

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

## 4. 10-Minute Presentation Plan

### Minute 0:00 - 1:00: Problem Introduction

Say:

```text
Researching a technical topic usually requires searching multiple sources, filtering weak content, extracting key concepts, organizing findings, writing a report, reviewing the result, and formatting the final output.

This project automates that process using a local multi-agent system.
```

Key points:

* Research is time-consuming.
* Source quality matters.
* Reports need citations and structure.
* A single LLM prompt is not reliable enough.
* A multi-agent workflow gives better control.

---

### Minute 1:00 - 2:00: System Overview

Say:

```text
The system is a local-first Multi-Agent Research Assistant. The user enters a topic, and the system runs a full LangGraph workflow that includes research, classification, NER, browser automation, vector retrieval, MCP tool calls, analysis, writing, criticism, illustration generation, and PDF export.
```

Show the Streamlit subtitle:

```text
LangGraph + Ollama + Mixtral MoE + Playwright + ChromaDB + MCP-like Tool Wrapper
```

Explain:

* LangGraph controls the agent flow.
* Ollama runs local models.
* Mixtral is used for Writer and Critic.
* Playwright handles browser automation.
* ChromaDB stores and retrieves sources.
* MCP wrapper exposes tools through a unified interface.

---

### Minute 2:00 - 3:00: Agent Workflow

Show the workflow diagram or explain:

```text
Research → Classification → NER → Browser → Vector Store → MCP → Analyzer → Writer → Critic → Illustration → Final Report
```

Say:

```text
Each agent has one clear responsibility. This is better than asking one model to do everything at once.
```

Briefly describe each:

* Research Agent: searches and scrapes.
* Classification Agent: scores source type and relevance.
* NER Agent: extracts entities.
* Browser Agent: opens pages through Playwright.
* Vector Store Agent: stores sources in ChromaDB.
* MCP Agent: calls tools through a local wrapper.
* Analyzer Agent: extracts themes.
* Writer Agent: writes the report using Mixtral.
* Critic Agent: reviews the report using Mixtral.
* Illustration Agent: generates diagrams.

---

### Minute 3:00 - 4:00: Local LLM and Mixtral MoE

Say:

```text
The system uses Ollama for local LLM execution. For fast intermediate tasks, it uses Qwen3 8B. For high-value reasoning, it uses Mixtral 8x7B.
```

Explain why Mixtral is important:

```text
Mixtral is a Mixture-of-Experts model. The system does not only research MoE; it actually runs an MoE model locally through Ollama.
```

Show Model Evidence tab:

Expected evidence:

```text
writer_model: mixtral:8x7b
writer_runtime: Ollama local
writer_role: MoE-based Writer Agent
critic_model: mixtral:8x7b
critic_runtime: Ollama local
critic_role: MoE-based Critic Agent
```

---

### Minute 4:00 - 5:00: Source Collection and Classification

Show the Sources tab.

Say:

```text
The Research Agent collects web sources and the Classification Agent classifies them by relevance and source type.
```

Point out:

* Technical papers
* Official documentation
* Blog/tutorial sources
* Relevance scores
* Source quality scores
* URLs

Explain:

```text
The system avoids low-quality sources using filtering and source-quality scoring.
```

---

### Minute 5:00 - 6:00: Named Entity Extraction

Show the Entities tab.

Say:

```text
The NER Agent extracts important named entities from the research sources. It uses spaCy and then applies AI-specific corrections.
```

Example entities:

```text
Mixture of Experts
Large Language Model
Artificial Intelligence
Mixtral
Switch Transformer
GPU
Feed-Forward Network
Natural Language Processing
```

Explain:

```text
This helps the final report identify the most important models, technologies, methods, and organizations.
```

---

### Minute 6:00 - 7:00: Browser, ChromaDB, and MCP

Show Browser / LAM tab.

Say:

```text
The Browser Agent uses Playwright to open real pages, extract headings, links, titles, and visible text. It also performs browser-based academic search with arXiv fallback.
```

Show ChromaDB tab.

Say:

```text
The Vector Store Agent stores classified source content into ChromaDB and retrieves relevant documents for the Analyzer Agent.
```

Show MCP tab.

Say:

```text
The MCP Agent demonstrates MCP-style access to project tools through one local wrapper.
```

Available tools:

```text
web_search
scrape_url
browser_extract_page
browser_search
chroma_query
```

---

### Minute 7:00 - 8:00: Analyzer, Writer, and Critic

Show Findings tab.

Say:

```text
The Analyzer Agent organizes evidence into research themes and identifies limitations and gaps.
```

Show Final Report tab.

Say:

```text
The Writer Agent uses Mixtral to generate the final academic report with citations and methodology.
```

Then explain Critic:

```text
The Critic Agent also uses Mixtral to score the report. If the report is weak, LangGraph routes it back to the Writer Agent for revision.
```

Mention:

* Critic score
* Approval status
* Revision count

---

### Minute 8:00 - 9:00: Illustrations and PDF Export

Show Illustrations tab.

Say:

```text
The Illustration Agent generates local Graphviz diagrams and inserts them into the report.
```

Generated diagrams:

```text
MoE architecture diagram
LangGraph workflow diagram
MoE trade-off diagram
```

Show Downloads.

Say:

```text
The system exports both Markdown and PDF reports.
```

Expected output files:

```text
reports/report_<topic>_<timestamp>.md
reports/report_<topic>_<timestamp>.pdf
```

---

### Minute 9:00 - 10:00: Conclusion and Strengths

Say:

```text
This project demonstrates a complete local-first multi-agent research workflow. It combines web research, browser automation, source classification, named entity extraction, vector retrieval, MCP-style tools, Mixtral MoE writing and criticism, illustration generation, and PDF export.
```

Strengths to mention:

* Fully local-first
* No paid LLM API needed
* Actual Mixtral MoE execution
* LangGraph orchestration
* Real browser automation
* ChromaDB retrieval
* MCP-like tool integration
* Structured reports with citations
* Streamlit UI for demo
* Markdown and PDF outputs

Final sentence:

```text
The result is not just a chatbot. It is an orchestrated research pipeline where specialized agents collaborate to produce evidence-based research reports.
```

---

## 5. Live Demo Steps

1. Open Streamlit:

```bash
streamlit run app.py
```

2. Enter topic:

```text
The impact of Mixture of Experts architecture on Large Language Model efficiency
```

3. Click:

```text
Run Research Pipeline
```

4. Wait for completion.

5. Show metrics:

* Status
* Sources
* Entities
* Themes
* Critic Score
* Revisions

6. Show tabs:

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

7. Download Markdown and PDF.

---

## 6. Terminal Demo Alternative

If Streamlit is slow or unavailable, use:

```bash
python main.py
```

Show:

* Report saved path
* PDF saved path
* Final pipeline summary
* Model evidence
* Top sources
* Top entities
* Logs

Important lines to show:

```text
Writer Agent: writing report using Mixtral MoE model through Ollama.
Critic Agent: reviewing report using Mixtral MoE model through Ollama.
Browser Agent: starting Playwright browser automation actions.
Vector Store Agent: storing classified sources in ChromaDB.
MCP Agent: initializing MCP-like local tool server.
Illustration Agent: generated 3 diagrams.
PDF saved to: ...
```

---

## 7. Questions and Suggested Answers

### Q1: Why did you use multiple agents instead of one LLM prompt?

Answer:

```text
A single prompt is harder to control and debug. Multiple agents make the system modular. Each agent has one responsibility, such as research, classification, NER, analysis, writing, and criticism.
```

### Q2: Why LangGraph?

Answer:

```text
LangGraph provides structured orchestration, shared state, conditional routing, and revision loops. This makes it suitable for multi-agent workflows.
```

### Q3: Why Mixtral?

Answer:

```text
Mixtral is a Mixture-of-Experts model. I used it for the Writer and Critic agents because those stages require stronger reasoning and synthesis. This also proves actual MoE execution.
```

### Q4: Why not use Mixtral for every agent?

Answer:

```text
Mixtral is heavier and slower. Intermediate agents use faster models or tools. This gives a practical balance between quality and speed.
```

### Q5: What does the Browser Agent do?

Answer:

```text
It uses Playwright to open real pages, extract headings, links, and visible text. It also performs browser-based search with arXiv fallback.
```

### Q6: What does ChromaDB add?

Answer:

```text
ChromaDB stores classified sources and retrieves relevant source content for analysis. This adds a retrieval layer similar to RAG.
```

### Q7: Is the MCP implementation official?

Answer:

```text
It is a local MCP-style tool wrapper. It exposes tools through a consistent interface and demonstrates the MCP concept. A future improvement is to convert it to a full external MCP protocol server.
```

### Q8: Does the system use paid APIs?

Answer:

```text
No. The default system runs locally with Ollama and open-source tools.
```

### Q9: What happens if a website blocks scraping?

Answer:

```text
The system logs the failure, skips weak or blocked content, and continues with other sources.
```

### Q10: What is the final output?

Answer:

```text
The system generates a Markdown report, a PDF report, and local diagrams.
```

---

## 8. Backup Demo Plan

If the full Streamlit run takes too long:

1. Show a previously generated report in `reports/`.
2. Show generated diagrams in `generated_images/`.
3. Run quick tests:

```bash
python test_browser.py
python test_chroma.py
python mcp_server/server.py
```

4. Show workflow compile:

```bash
python -c "from graph.workflow import build_workflow; app = build_workflow(); print('Workflow compiled successfully')"
```

5. Explain that the full run uses Mixtral and may take longer on limited local hardware.

---

## 9. Final Demo Message

End with:

```text
This system demonstrates a full local multi-agent research workflow. It uses LangGraph for orchestration, Ollama for local LLM execution, Mixtral as an actual MoE model, Playwright for browser automation, ChromaDB for retrieval, MCP-style tool access, and Streamlit for interaction. The final result is a cited Markdown and PDF research report with generated diagrams.
```
