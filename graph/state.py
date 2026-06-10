from typing import TypedDict, List, Optional, Dict, Any


class ResearchState(TypedDict):
    # User input
    topic: str
    sub_questions: List[str]

    # Research and sources
    raw_sources: List[Dict[str, Any]]
    classified_sources: List[Dict[str, Any]]
    source_classification_table: List[Dict[str, Any]]
    evidence_table: List[Dict[str, Any]]

    # Named Entity Recognition
    entities: List[Dict[str, Any]]
    entity_relationships: List[Dict[str, Any]]

    # Browser Agent / LAM results
    browser_results: List[Dict[str, Any]]

    # ChromaDB retrieval results
    retrieval_results: List[Dict[str, Any]]

    # MCP tool wrapper results
    mcp_results: Dict[str, Any]

    # Analysis
    organized_findings: List[Dict[str, Any]]
    outline: List[Dict[str, Any]]

    # Report writing
    draft: str
    final_report: Optional[str]

    # Illustration Agent
    illustrations: List[Dict[str, Any]]

    # Critic / review loop
    critic_feedback: Optional[str]
    critic_score: Optional[int]
    revision_count: int

    # Transformer / MoE / system evidence
    transformer_config: Dict[str, Any]
    moe_analysis: Optional[Dict[str, Any]]
    run_settings: Dict[str, Any]
    preflight: Dict[str, Any]
    agent_execution_summary: List[Dict[str, Any]]
    total_duration_seconds: Optional[float]

    # Workflow status and logs
    status: str
    logs: List[str]
