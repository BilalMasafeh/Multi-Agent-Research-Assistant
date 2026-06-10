from typing import Dict, Any

from mcp_server.server import MCPResearchServer
from config.settings import PLAYWRIGHT_ENABLED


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

    server = MCPResearchServer()
    tools = server.list_tools()

    logs.append(f"MCP Agent: available tools = {[tool['name'] for tool in tools.get('tools', [])]}")

    if PLAYWRIGHT_ENABLED:
        browser_result = server.call_tool(
            "browser_search",
            {"query": topic},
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

    chroma_result = server.call_tool(
        "chroma_query",
        {"query": topic, "n_results": 3},
    )

    logs.append(f"MCP Agent: browser_search ok={browser_result.get('ok')}.")
    logs.append(f"MCP Agent: chroma_query ok={chroma_result.get('ok')}.")

    transformer_config = state.get("transformer_config", {})
    transformer_config["mcp_integration"] = "MCP-like local tool wrapper"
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
                "note": "This is a local tool wrapper, not a remote external MCP deployment.",
            },
        },
        "transformer_config": transformer_config,
        "status": "mcp_completed",
        "logs": logs,
    }
