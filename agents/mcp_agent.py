from typing import Dict, Any
import json
import logging
import subprocess
import sys

from mcp_server.server import MCPResearchServer
from config.settings import PLAYWRIGHT_ENABLED


logger = logging.getLogger(__name__)


def call_mcp_tool_real(tool_name: str, arguments: dict) -> dict:
    """
    Call a tool on the MCP server via stdio JSON-RPC.
    Falls back to local wrapper on failure.
    """
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    try:
        proc = subprocess.run(
            [sys.executable, "mcp_server/server.py"],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            response = json.loads(proc.stdout.strip())
            return response.get("result", {})
        logger.warning("MCP server returned non-zero exit or empty output for tool '%s'", tool_name)
        return {}
    except Exception as e:
        logger.warning("Real MCP call failed for '%s', falling back to local wrapper: %s", tool_name, e)
        return {}


def list_mcp_tools_real() -> dict:
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }
    try:
        proc = subprocess.run(
            [sys.executable, "mcp_server/server.py"],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            response = json.loads(proc.stdout.strip())
            return response.get("result", {})
        logger.warning("MCP server returned non-zero exit or empty output for tools/list.")
        return {}
    except Exception as e:
        logger.warning("Real MCP tools/list failed, falling back to local wrapper: %s", e)
        return {}


def normalize_mcp_call_result(tool_name: str, real_result: dict) -> dict:
    content = real_result.get("content", [])
    is_error = real_result.get("isError", False)
    parsed = None

    if content:
        text = content[0].get("text", "")
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = text

    return {
        "ok": not is_error,
        "tool": tool_name,
        "result": parsed,
        "transport": "mcp_stdio_json_rpc",
    }


def mcp_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    MCP Agent:
    - Demonstrates Model Context Protocol-style tool access.
    - Lists available tools.
    - Runs one browser search tool call and one ChromaDB query through the MCP wrapper.
    """
    topic = state["topic"]
    logs = state.get("logs", [])

    logs.append("MCP Agent: initializing MCP-like local tool server.")
    logger.info("MCP Agent: initializing MCP-like local tool server.")

    server = MCPResearchServer()
    tools = list_mcp_tools_real() or server.list_tools()

    logs.append(f"MCP Agent: available tools = {[tool['name'] for tool in tools.get('tools', [])]}")
    logger.info("MCP Agent: available tools = %s", [tool["name"] for tool in tools.get("tools", [])])

    if PLAYWRIGHT_ENABLED:
        real_browser_result = call_mcp_tool_real("browser_search", {"query": topic})
        browser_result = (
            normalize_mcp_call_result("browser_search", real_browser_result)
            if real_browser_result
            else server.call_tool("browser_search", {"query": topic})
        )
    else:
        browser_result = {
            "ok": True,
            "tool": "browser_search",
            "result": {
                "query": topic,
                "results": [],
                "skipped": True,
                "reason": "PLAYWRIGHT_ENABLED=false for fast demo mode.",
            },
        }

    real_chroma_result = call_mcp_tool_real(
        "chroma_query",
        {"query": topic, "n_results": 3},
    )
    chroma_result = (
        normalize_mcp_call_result("chroma_query", real_chroma_result)
        if real_chroma_result
        else server.call_tool(
            "chroma_query",
            {"query": topic, "n_results": 3},
        )
    )

    logs.append(f"MCP Agent: browser_search ok={browser_result.get('ok')}.")
    logs.append(f"MCP Agent: chroma_query ok={chroma_result.get('ok')}.")
    logger.info("MCP Agent: browser_search ok=%s.", browser_result.get("ok"))
    logger.info("MCP Agent: chroma_query ok=%s.", chroma_result.get("ok"))

    transformer_config = state.get("transformer_config", {})
    transformer_config["mcp_integration"] = "MCP stdio JSON-RPC with local wrapper fallback"
    transformer_config["mcp_tools"] = [tool["name"] for tool in tools.get("tools", [])]

    return {
        **state,
        "mcp_results": {
            "tools": tools,
            "browser_result": browser_result,
            "chroma_result": chroma_result,
            "summary": {
                "interface": "MCP-style local tool interface",
                "tools_invoked": ["browser_search", "chroma_query"],
                "note": "The agent tries the MCP stdio JSON-RPC server first and falls back to the local wrapper.",
            },
        },
        "transformer_config": transformer_config,
        "status": "mcp_completed",
        "logs": logs,
    }
