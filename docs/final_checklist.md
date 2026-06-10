# Final Project Checklist

## Multi-Agent Research Assistant

This checklist is used before final submission or live demonstration.

---

## 1. Core System Checklist

| Component                        | Status    |
| -------------------------------- | --------- |
| LangGraph Orchestrator           | Completed |
| Research Agent                   | Completed |
| Classification Agent             | Completed |
| NER Agent                        | Completed |
| Browser Agent / Playwright / LAM | Completed |
| Vector Store Agent / ChromaDB    | Completed |
| MCP Agent / Tool Wrapper         | Completed |
| Analyzer Agent                   | Completed |
| Writer Agent / Mixtral           | Completed |
| Critic Agent / Mixtral           | Completed |
| Illustration Agent               | Completed |
| Markdown Export                  | Completed |
| PDF Export                       | Completed |
| Streamlit UI                     | Completed |
| Documentation                    | Completed |

---

## 2. Required Files

Confirm these files exist:

```text
README.md
main.py
app.py
requirements.txt
.env

graph/state.py
graph/workflow.py

agents/research_agent.py
agents/classification_agent.py
agents/ner_agent.py
agents/browser_agent.py
agents/vectorstore_agent.py
agents/mcp_agent.py
agents/analyzer_agent.py
agents/writer_agent.py
agents/critic_agent.py
agents/illustration_agent.py

tools/search_tool.py
tools/scraper_tool.py
tools/browser_tool.py
tools/source_quality.py
tools/text_cleaning.py
tools/json_utils.py
tools/llm_factory.py
tools/pdf_exporter.py

vectorstore/chroma_manager.py
mcp_server/server.py

docs/technical_documentation.md
docs/transformer_analysis.md
docs/moe_comparison.md
docs/demo_script.md
docs/evaluation_results.md
docs/final_checklist.md
```

---

## 3. Required Directories

Confirm these directories exist:

```text
agents/
graph/
tools/
vectorstore/
mcp_server/
docs/
reports/
generated_images/
data/
logs/
```

Create missing directories if needed:

```bash
mkdir -p agents graph tools vectorstore mcp_server docs reports generated_images data logs
```

---

## 4. Required Ollama Models

Check installed models:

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

Install missing models:

```bash
ollama pull qwen3:8b
ollama pull llama3.1:8b
ollama pull mixtral:8x7b
ollama pull nomic-embed-text
```

---

## 5. Python Environment

Activate environment:

```bash
source .venv/bin/activate
```

Update packages:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Install spaCy model:

```bash
python -m spacy download en_core_web_sm
```

Install Playwright browser:

```bash
playwright install chromium
```

---

## 6. System Dependencies

Install Graphviz:

```bash
sudo apt install -y graphviz
```

Check Graphviz:

```bash
dot -V
```

Install PDF export dependencies:

```bash
sudo apt install -y libpango-1.0-0 libpangoft2-1.0-0 libcairo2 libgdk-pixbuf-2.0-0 libffi-dev shared-mime-info
```

---

## 7. Environment Variables

Check `.env`:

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

---

## 8. Test Commands

### 8.1 Compile LangGraph workflow

```bash
python -c "from graph.workflow import build_workflow; app = build_workflow(); print('Workflow compiled successfully')"
```

Expected:

```text
Workflow compiled successfully
```

---

### 8.2 Test Browser Agent

```bash
python test_browser.py
```

Expected:

```text
Testing browser search...
results: [...]
Testing page extraction...
Mixture of Experts Explained
headings: [...]
```

---

### 8.3 Test ChromaDB

```bash
python test_chroma.py
```

Before full run, count may be 0.

After full run, expected:

```text
Chroma count: greater than 0
```

---

### 8.4 Test MCP server

```bash
python mcp_server/server.py
```

Expected tools:

```text
web_search
scrape_url
browser_extract_page
browser_search
chroma_query
```

Expected:

```text
browser_search ok=True
chroma_query ok=True
```

---

### 8.5 Run terminal pipeline

```bash
python main.py
```

Expected:

```text
Report saved to: reports/...
PDF saved to: reports/...
Status: approved
Critic score: ...
Illustration Agent: generated 3 diagrams.
```

---

### 8.6 Run Streamlit UI

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

Expected UI tabs:

```text
Final Report
Sources
Entities
Findings
Browser / LAM
ChromaDB
MCP
Illustrations
Logs
Model Evidence
```

---

## 9. Expected Output Files

After a successful run, check:

```bash
ls reports
ls generated_images
```

Expected report files:

```text
report_<topic>_<timestamp>.md
report_<topic>_<timestamp>.pdf
```

Expected image files:

```text
moe_architecture.svg
agent_workflow.svg
moe_tradeoffs.svg
```

---

## 10. Competition Compliance Checklist

| Requirement              | Evidence                                    |
| ------------------------ | ------------------------------------------- |
| Multi-agent workflow     | `agents/` directory and `graph/workflow.py` |
| LangGraph orchestration  | Workflow compile test                       |
| Transformer LLM usage    | Ollama models                               |
| MoE model usage          | Mixtral Writer and Critic                   |
| Local-first execution    | Ollama runtime                              |
| Source collection        | Research Agent logs                         |
| Source classification    | Sources table and Classification Agent logs |
| Named Entity Recognition | Entities tab and NER Agent logs             |
| Browser Agent / LAM      | Playwright browser results                  |
| Vector storage           | ChromaDB tab and Vector Store Agent logs    |
| MCP tool access          | MCP tab and `mcp_server/server.py`          |
| Analysis stage           | Findings tab                                |
| Report writing           | Final Report tab                            |
| Critic review            | Critic score and status                     |
| Visual output            | Generated SVG diagrams                      |
| Markdown export          | `reports/*.md`                              |
| PDF export               | `reports/*.pdf`                             |
| UI                       | Streamlit app                               |
| Documentation            | `README.md` and `docs/`                     |

---

## 11. Demo Preparation

Before presenting:

1. Open terminal.
2. Activate virtual environment.
3. Start Streamlit.
4. Keep Ollama running.
5. Open browser at `http://localhost:8501`.
6. Have a previously generated PDF ready in `reports/`.
7. Have generated diagrams ready in `generated_images/`.
8. Keep `docs/demo_script.md` open for reference.

---

## 12. Backup Plan

If the live full run takes too long:

Show previous outputs:

```bash
ls reports
ls generated_images
```

Run quick tests:

```bash
python test_browser.py
python test_chroma.py
python mcp_server/server.py
```

Compile workflow:

```bash
python -c "from graph.workflow import build_workflow; app = build_workflow(); print('Workflow compiled successfully')"
```

Explain that the full system uses Mixtral locally, which can take time on limited hardware.

---

## 13. Recommended Sample Topics

Use these topics to generate sample reports:

```text
The impact of Mixture of Experts architecture on Large Language Model efficiency
```

```text
The role of retrieval augmented generation in reducing hallucinations in large language models
```

```text
The use of AI agents in automated scientific research workflows
```

Run:

```bash
python main.py --topic "The role of retrieval augmented generation in reducing hallucinations in large language models"
```

```bash
python main.py --topic "The use of AI agents in automated scientific research workflows"
```

---

## 14. Final Pre-Submission Check

Run this sequence:

```bash
source .venv/bin/activate
python -c "from graph.workflow import build_workflow; app = build_workflow(); print('Workflow compiled successfully')"
python test_browser.py
python test_chroma.py
python mcp_server/server.py
python main.py
```

Then run UI:

```bash
streamlit run app.py
```

Confirm:

```text
Markdown report generated
PDF report generated
Diagrams generated
Streamlit UI works
Model evidence shows Mixtral
MCP tools work
Browser Agent works
ChromaDB works
```

---

## 15. Final Status

If all checklist items pass, the project is ready for:

```text
Competition demo
University presentation
Final submission
Technical evaluation
```
