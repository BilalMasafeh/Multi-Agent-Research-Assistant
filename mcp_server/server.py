import json
import sys
from pathlib import Path
from typing import Dict, Any

# Ensure project root is on Python path when running:
# python mcp_server/server.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.search_tool import web_search
from tools.scraper_tool import scrape_url
from tools.browser_tool import browser_extract_page, browser_search_duckduckgo
from vectorstore.chroma_manager import ChromaManager


class MCPResearchServer:
    """
    MCP-like tool wrapper for the Multi-Agent Research Assistant.

    Exposes project tools through one local interface:
    - web_search
    - scrape_url
    - browser_extract_page
    - browser_search
    - chroma_query
    """

    def __init__(self):
        try:
            self.chroma = ChromaManager(collection_name="research_sources")
        except Exception:
            self.chroma = None

        self.tools = {
            "web_search": self.tool_web_search,
            "scrape_url": self.tool_scrape_url,
            "browser_extract_page": self.tool_browser_extract_page,
            "browser_search": self.tool_browser_search,
            "chroma_query": self.tool_chroma_query,
        }

    def list_tools(self) -> Dict[str, Any]:
        return {
            "tools": [
                {
                    "name": "web_search",
                    "description": "Search the web using the project's search tool.",
                    "input_schema": {
                        "query": "string",
                        "max_results": "integer",
                    },
                },
                {
                    "name": "scrape_url",
                    "description": "Scrape readable text content from a URL.",
                    "input_schema": {
                        "url": "string",
                    },
                },
                {
                    "name": "browser_extract_page",
                    "description": "Use Playwright browser automation to extract page title, headings, links, and visible text.",
                    "input_schema": {
                        "url": "string",
                    },
                },
                {
                    "name": "browser_search",
                    "description": "Use Playwright browser automation to search, with arXiv fallback.",
                    "input_schema": {
                        "query": "string",
                    },
                },
                {
                    "name": "chroma_query",
                    "description": "Retrieve relevant stored research documents from ChromaDB.",
                    "input_schema": {
                        "query": "string",
                        "n_results": "integer",
                    },
                },
            ]
        }

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name not in self.tools:
            return {
                "ok": False,
                "tool": tool_name,
                "error": f"Unknown tool: {tool_name}",
                "available_tools": list(self.tools.keys()),
            }

        try:
            result = self.tools[tool_name](arguments)
            return {
                "ok": True,
                "tool": tool_name,
                "result": result,
            }
        except Exception as e:
            return {
                "ok": False,
                "tool": tool_name,
                "error": str(e),
            }

    def tool_web_search(self, arguments: Dict[str, Any]) -> Any:
        query = arguments.get("query", "")
        max_results = int(arguments.get("max_results", 5))
        return web_search(query, max_results=max_results, topic=query)

    def tool_scrape_url(self, arguments: Dict[str, Any]) -> Any:
        url = arguments.get("url", "")
        return scrape_url(url)

    def tool_browser_extract_page(self, arguments: Dict[str, Any]) -> Any:
        url = arguments.get("url", "")
        return browser_extract_page(url)

    def tool_browser_search(self, arguments: Dict[str, Any]) -> Any:
        query = arguments.get("query", "")
        return browser_search_duckduckgo(query)

    def tool_chroma_query(self, arguments: Dict[str, Any]) -> Any:
        if self.chroma is None:
            return [{
                "id": "CHROMA_UNAVAILABLE",
                "document": "",
                "metadata": {"error": "ChromaDB is unavailable; local MCP wrapper continued."},
                "distance": None,
            }]
        query = arguments.get("query", "")
        n_results = int(arguments.get("n_results", 5))
        return self.chroma.query(query, n_results=n_results)


def run_demo():
    server = MCPResearchServer()

    print("Available MCP-like tools:")
    print(json.dumps(server.list_tools(), indent=2, ensure_ascii=False))

    print("\nTesting browser_search tool:")
    result = server.call_tool(
        "browser_search",
        {"query": "Mixture of Experts LLM efficiency"},
    )
    print(json.dumps(result, indent=2, ensure_ascii=False)[:3000])

    print("\nTesting chroma_query tool:")
    result = server.call_tool(
        "chroma_query",
        {"query": "Mixture of Experts LLM efficiency", "n_results": 3},
    )
    print(json.dumps(result, indent=2, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    run_demo()
