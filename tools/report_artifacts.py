from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from config.settings import REPORTS_DIR, LATEST_MANIFEST_PATH, PDF_EXPORT_ENABLED
from tools.pdf_exporter import markdown_to_pdf


def safe_topic_slug(topic: str, max_len: int = 70) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in topic[:max_len]).strip("_") or "report"


def save_markdown_report(markdown_text: str, topic: str, timestamp: str | None = None) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"report_{safe_topic_slug(topic)}_{timestamp}.md"
    path.write_text(markdown_text, encoding="utf-8")
    return path


def export_pdf_report(markdown_path: Path, logs: list[str] | None = None) -> Path | None:
    logs = logs if logs is not None else []
    if not PDF_EXPORT_ENABLED:
        logs.append("Export: PDF export disabled by PDF_EXPORT_ENABLED=false.")
        return None

    pdf_path = markdown_path.with_suffix(".pdf")
    try:
        markdown_to_pdf(markdown_path, pdf_path)
        logs.append(f"Export: PDF saved to {pdf_path}.")
        return pdf_path
    except Exception as exc:
        logs.append(f"Export: PDF export failed, Markdown still saved: {type(exc).__name__}: {exc}")
        return None


def build_manifest(
    state: Dict[str, Any],
    markdown_path: Path | None,
    pdf_path: Path | None,
    duration_seconds: float | None = None,
    timestamp: str | None = None,
) -> Dict[str, Any]:
    timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    agent_summary = state.get("agent_execution_summary", [])
    return {
        "topic": state.get("topic", ""),
        "timestamp": timestamp,
        "status": state.get("status", "unknown"),
        "duration_seconds": duration_seconds if duration_seconds is not None else state.get("total_duration_seconds"),
        "agents_completed": [row.get("agent") for row in agent_summary if row.get("status") == "completed"],
        "agents_failed": [row.get("agent") for row in agent_summary if row.get("status") == "failed"],
        "source_count": len(state.get("classified_sources", [])),
        "entity_count": len(state.get("entities", [])),
        "evidence_count": len(state.get("evidence_table", [])),
        "markdown_path": str(markdown_path) if markdown_path else "",
        "pdf_path": str(pdf_path) if pdf_path else "",
        "images": [item.get("image_path") for item in state.get("illustrations", [])],
        "models_used": state.get("transformer_config", {}),
        "settings_used": state.get("run_settings", {}),
        "errors": [
            log for log in state.get("logs", [])
            if "failed" in log.lower() or "error" in log.lower()
        ],
    }


def save_manifest(manifest: Dict[str, Any], timestamp: str | None = None) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = timestamp or manifest.get("timestamp") or datetime.now().strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"run_manifest_{timestamp}.json"
    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    LATEST_MANIFEST_PATH.write_text(text, encoding="utf-8")
    return path


def load_latest_manifest() -> Dict[str, Any] | None:
    if not LATEST_MANIFEST_PATH.exists():
        return None
    try:
        return json.loads(LATEST_MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
