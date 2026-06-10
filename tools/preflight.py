from __future__ import annotations

import importlib.util
import shutil
import socket
import sys
from typing import Any, Dict, List
from urllib.request import urlopen

from config.settings import (
    CHROMA_ENABLED,
    DEMO_MODE,
    LIVE_SEARCH_ENABLED,
    MOE_MODEL,
    OLLAMA_BASE_URL,
    PDF_EXPORT_ENABLED,
    PLAYWRIGHT_ENABLED,
)


def run_preflight_checks() -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    checks.append(check_item("python_version", sys.version_info >= (3, 10), sys.version.split()[0]))
    checks.append(check_import("langgraph"))
    checks.append(check_import("streamlit"))
    checks.append(check_import("pandas"))

    if CHROMA_ENABLED:
        checks.append(check_import("chromadb"))
    if PDF_EXPORT_ENABLED:
        checks.append(check_import("weasyprint"))
    if PLAYWRIGHT_ENABLED:
        checks.append(check_import("playwright"))
        checks.append(check_item("graphviz_dot", shutil.which("dot") is not None, shutil.which("dot") or "not found"))
    else:
        checks.append(check_item("playwright", True, "disabled by PLAYWRIGHT_ENABLED=false"))
        checks.append(check_item("graphviz_dot", shutil.which("dot") is not None, shutil.which("dot") or "fallback diagrams will be used"))

    if LIVE_SEARCH_ENABLED:
        checks.append(check_item("internet", internet_available(), "live search enabled"))
    else:
        checks.append(check_item("internet", True, "not required in demo mode"))

    checks.append(check_item("demo_mode", DEMO_MODE, f"DEMO_MODE={DEMO_MODE}"))
    checks.append(check_item("ollama_reachable", ollama_reachable(), f"{OLLAMA_BASE_URL}, model target={MOE_MODEL}", warn_only=True))

    return {
        "ok": all(item["ok"] or item.get("warn_only") for item in checks),
        "checks": checks,
    }


def check_import(module_name: str) -> Dict[str, Any]:
    return check_item(module_name, importlib.util.find_spec(module_name) is not None, "import check")


def check_item(name: str, ok: bool, detail: str = "", warn_only: bool = False) -> Dict[str, Any]:
    return {
        "name": name,
        "ok": bool(ok),
        "detail": detail,
        "warn_only": warn_only,
    }


def internet_available(timeout: float = 2.0) -> bool:
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=timeout).close()
        return True
    except Exception:
        return False


def ollama_reachable(timeout: float = 1.5) -> bool:
    try:
        with urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False
