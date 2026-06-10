from __future__ import annotations

import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("DEMO_MODE", "true")
os.environ.setdefault("LIVE_SEARCH_ENABLED", "false")
os.environ.setdefault("PLAYWRIGHT_ENABLED", "false")
os.environ.setdefault("LLM_WRITER_ENABLED", "false")
os.environ.setdefault("LLM_CRITIC_ENABLED", "false")
os.environ.setdefault("MAX_REVISIONS", "0")

from graph.workflow import run_research_workflow
from tools.report_artifacts import build_manifest, save_manifest


def main() -> int:
    topic = "Stuttering Events Detection Using AI"
    state = run_research_workflow(topic)

    checks = {
        "final_report_exists": bool(state.get("final_report") or state.get("draft")),
        "sources_exist": len(state.get("classified_sources", [])) >= 5,
        "entities_exist": len(state.get("entities", [])) >= 5,
        "evidence_table_exists": len(state.get("evidence_table", [])) >= 4,
        "agent_summary_exists": len(state.get("agent_execution_summary", [])) >= 5,
    }

    manifest = build_manifest(state, markdown_path=None, pdf_path=None, duration_seconds=state.get("total_duration_seconds"))
    manifest_path = save_manifest(manifest, timestamp="smoke_test")
    checks["manifest_saved"] = manifest_path.exists()

    print(json.dumps(checks, indent=2))
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        print("FAIL:", ", ".join(failed))
        return 1

    print("PASS: demo-mode workflow produced report, sources, entities, evidence, agent summary, and manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
