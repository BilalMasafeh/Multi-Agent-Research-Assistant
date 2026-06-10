"""
MCP server exposing research tools over stdio (JSON-RPC 2.0).
Run standalone: python mcp_server/server.py
"""
from __future__ import annotations

import asyncio
import json
import logging
import select
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root is on Python path when running:
# python mcp_server/server.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool
except Exception:
    Server = None
    stdio_server = None
    TextContent = None
    Tool = None


logger = logging.getLogger(__name__)


TOOL_DEFINITIONS = [
    {
        "name": "web_search",
        "description": "Search the web for a query and return a list of results.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "scrape_url",
        "description": "Scrape and extract text content from a URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL to scrape"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "browser_extract_page",
        "description": "Use Playwright to extract content from a dynamic page.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "browser_search",
        "description": "Use Playwright to perform a browser-based search.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "chroma_query",
        "description": "Query the ChromaDB vector store for relevant documents.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "n_results": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
]


class MCPResearchServer:
    """
    Local wrapper fallback for environments where the official MCP SDK is not available.
    """

    def __init__(self):
        try:
            from vectorstore.chroma_manager import ChromaManager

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
        return {"tools": TOOL_DEFINITIONS}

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
        from tools.search_tool import web_search

        query = arguments.get("query", "")
        max_results = int(arguments.get("max_results", 5))
        return web_search(query, max_results=max_results, topic=query)

    def tool_scrape_url(self, arguments: Dict[str, Any]) -> Any:
        from tools.scraper_tool import scrape_url

        return scrape_url(arguments.get("url", ""))

    def tool_browser_extract_page(self, arguments: Dict[str, Any]) -> Any:
        from tools.browser_tool import browser_extract_page

        return browser_extract_page(arguments.get("url", ""))

    def tool_browser_search(self, arguments: Dict[str, Any]) -> Any:
        from tools.browser_tool import browser_search_duckduckgo

        return browser_search_duckduckgo(arguments.get("query", ""))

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


def _tool_objects() -> list:
    if Tool is None:
        return []
    return [Tool(**definition) for definition in TOOL_DEFINITIONS]


async def _execute_tool(name: str, arguments: dict) -> Any:
    server = MCPResearchServer()
    result = server.call_tool(name, arguments)
    if result.get("ok"):
        return result.get("result")
    return {"error": result.get("error", f"Unknown tool: {name}")}


if Server is not None:
    app = Server("research-assistant")

    @app.list_tools()
    async def list_tools() -> list[Tool]:
        return _tool_objects()

    @app.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        try:
            result = await _execute_tool(name, arguments or {})
            return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]
        except Exception as e:
            logger.error("Tool '%s' failed: %s", name, e)
            return [TextContent(type="text", text=json.dumps({"error": str(e)}))]
else:
    app = None
    logger.warning("Official mcp package is unavailable; using local wrapper fallback.")


def handle_raw_json_rpc(payload: str) -> Dict[str, Any]:
    request = json.loads(payload)
    method = request.get("method")
    params = request.get("params") or {}
    request_id = request.get("id")

    server = MCPResearchServer()

    if method == "tools/list":
        result = server.list_tools()
    elif method == "tools/call":
        tool_result = server.call_tool(params.get("name", ""), params.get("arguments") or {})
        result = {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(tool_result.get("result", tool_result), ensure_ascii=False),
                }
            ],
            "isError": not tool_result.get("ok", False),
        }
    else:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"Unknown method: {method}"},
        }

    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": result,
    }


async def main():
    if app is None or stdio_server is None:
        logger.warning("MCP SDK unavailable; raw JSON-RPC fallback is active only for piped input.")
        return

    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raw_input = ""
    if not sys.stdin.isatty():
        ready, _, _ = select.select([sys.stdin], [], [], 0.05)
        if ready:
            raw_input = sys.stdin.read().strip()

    if raw_input:
        try:
            print(json.dumps(handle_raw_json_rpc(raw_input), ensure_ascii=False))
        except Exception as exc:
            logger.error("Raw JSON-RPC request failed: %s", exc)
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32603, "message": str(exc)},
            }))
    else:
        asyncio.run(main())
