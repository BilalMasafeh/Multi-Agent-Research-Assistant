# Multi-Agent Research Assistant

[![CI](https://github.com/<your-username>/Multi-Agent-Research-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/Multi-Agent-Research-Assistant/actions)

A **LangGraph** multi-agent pipeline that turns a research topic into a **cited, evidence-grounded report**:
it collects and classifies sources, extracts entities, retrieves evidence from a vector store and tools
over **MCP**, writes the report, and has a **rule-based critic** check it (citations, references, required
sections, honest source counts) before it is accepted. Runs fully offline in a deterministic demo mode,
or with local (Ollama) / cloud (Groq) LLMs in live mode.

## Architecture

```mermaid
flowchart LR
    R[Research] --> C[Classification] --> N[NER] --> B[Browser] --> V[Vector Store<br/>ChromaDB] --> M[MCP client] --> A[Analyzer] --> W[Writer] --> K{Critic}
    K -- "REVISE (≤ MAX_REVISIONS)" --> W
    K -- APPROVE --> I[Illustration] --> OUT[(Report + diagrams)]
    M <-. "stdio: initialize / tools/list / tools/call" .-> S[[MCP server<br/>FastMCP]]
```

| Agent | Responsibility |
|---|---|
| Research | Query generation, search, scraping, quality ranking |
| Classification | Source type, relevance, credibility |
| NER | spaCy + optional LLM entity extraction, schema-cleaned and aggregated |
| Browser | Optional Playwright page extraction |
| Vector Store | ChromaDB indexing and retrieval |
| MCP | Real MCP client session to `mcp_server/server.py` (falls back to in-process tools if the session fails) |
| Analyzer | Themes, outline, evidence table |
| Writer | Markdown report with `[n]` citations and a References section |
| Critic | Deterministic rubric + optional LLM review; bounded revision loop |
| Illustration | Graphviz diagrams (Mermaid fallback) |

Each agent runs through `run_agent_safely`: a failure is logged and partial state is preserved, so one broken
tool never kills the run.

## Design decisions worth knowing

- **Domain profiles** (`config/profiles.py`): the pipeline is topic-agnostic. Anything topic-specific (seed queries,
  curated sections, evidence claims, diagrams, critic focus terms) lives in a profile. Unknown topics use the
  `GENERIC` profile, which derives content only from collected sources and extracted entities.
- **The critic cannot be bypassed.** Hard checks always run. When the revision budget is exhausted the draft is
  still returned, but `critic_issues` lists what remained unresolved instead of hiding it.
- **Honest grounding.** Reports state the real source count, never invent benchmark numbers/DOIs, and mark
  curated seed references as such.
- **Real MCP.** Official Python SDK (`FastMCP` server, `ClientSession` client over stdio) rather than a
  hand-rolled JSON-RPC shim. `mcp` is pinned `<2` because 2.x removed the low-level API.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.demo.example .env          # offline, deterministic, ~3 s end to end
python main.py                     # default demo topic
streamlit run app.py               # UI
```

Optional extras: `pip install -r requirements-optional.txt && playwright install chromium` (browser agent, PDF via
WeasyPrint) and the Graphviz `dot` binary (otherwise Mermaid fallbacks are used).

### Modes

| | Demo (`.env.demo.example`) | Live (`.env.live.example`) |
|---|---|---|
| Sources | Curated offline pack — **only for the bundled stuttering-detection topic** | Live web search + scraping, any topic |
| LLM stages | Deterministic templates, no LLM calls | Ollama and/or Groq for writer/critic/NER/analyzer |
| Network | Not needed | Needed |
| Other topics | Falls back to the live path (logged) | Supported |

```bash
python main.py --topic "The role of retrieval augmented generation in reducing hallucinations"
```

## Tests and CI

```bash
pip install -r requirements-dev.txt
pytest          # 26 tests, offline; includes a full LangGraph run and a real MCP client/server round trip
```

CI installs the project from scratch, lints for syntax/undefined names, and runs the same suite.
Tests that need Ollama or a browser skip automatically when unavailable.

## Limitations

- Demo mode is deterministic and uses a fixed corpus; it demonstrates the workflow, not research quality.
  Quality in live mode depends on search results and the LLM you configure.
- Entity extraction and source classification are heuristic and can be noisy.
- The report is a research aid: claims should be verified against the linked sources.
- No evaluation against human-written reports yet (see Roadmap).

## Roadmap

- Benchmark live-mode reports (citation precision, claim support) against a small labeled set.
- Claim-level verification against full text; DOI/metadata extraction.
- More domain profiles; a `profiles/*.yaml` loader.

## Project layout

```
agents/      one module per agent        config/   settings + domain profiles
graph/       LangGraph workflow + state   tools/    search, scrape, LLM factory, evidence, export
mcp_server/  FastMCP server               vectorstore/  ChromaDB manager
tests/       offline test suite           docs/     technical notes (archive/ = older material)
```

## License

MIT
