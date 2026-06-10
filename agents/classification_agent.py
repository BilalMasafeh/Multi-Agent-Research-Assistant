from typing import Dict, Any, List
import logging
from tools.llm_factory import get_llm
from tools.json_utils import extract_json_object
from tools.evidence import enrich_source_metadata
from tools.schemas import ClassificationResult
from config.settings import LLM_CLASSIFICATION_ENABLED


logger = logging.getLogger(__name__)


VALID_CATEGORIES = [
    "academic_paper",
    "dataset",
    "official_resource",
    "clinical_resource",
    "documentation",
    "blog_or_tutorial",
    "blog_or_article",
    "news_article",
    "opinion",
    "company_page",
    "seed_reference",
    "other",
]


def classification_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classification Agent:
    - Classifies each source by category.
    - Assigns relevance tier and numeric score.
    """
    topic = state["topic"]
    raw_sources = state.get("raw_sources", [])
    logs = state.get("logs", [])

    logs.append("Classification Agent: classifying sources by category and relevance.")
    logger.info("Classification Agent: classifying sources by category and relevance.")

    llm = get_llm("classification", temperature=0.1, num_predict=700) if LLM_CLASSIFICATION_ENABLED else None

    classified_sources: List[Dict[str, Any]] = []

    for source in raw_sources:
        content_preview = source.get("content", "")[:3000]

        prompt = f"""
You are a strict source classification agent.

Research topic:
{topic}

Source title:
{source.get("title", "")}

Source URL:
{source.get("url", "")}

Source content preview:
{content_preview}

Classify this source.

Allowed categories:
{VALID_CATEGORIES}

Return ONLY valid JSON:
{{
  "category": "one category from the allowed list",
  "relevance": "high | medium | low",
  "relevance_score": 1-10,
  "reason": "short reason"
}}
"""

        try:
            if llm is None:
                data = fallback_classification(source, topic)
                data["reason"] = "Deterministic demo classification; LLM classification disabled."
            else:
                try:
                    structured_llm = llm.with_structured_output(ClassificationResult)
                    result: ClassificationResult = structured_llm.invoke(prompt)
                    structured_source = result.sources[0] if result.sources else None
                    if structured_source is None:
                        raise ValueError("Structured classification returned no sources.")
                    data = {
                        "category": structured_source.category,
                        "relevance": structured_source.relevance,
                        "relevance_score": structured_source.relevance_score,
                        "reason": structured_source.classification_reason,
                    }
                except Exception as structured_exc:
                    logger.warning(
                        "Structured classification output failed, falling back to manual parsing: %s",
                        structured_exc,
                    )
                    response = llm.invoke(prompt)
                    data = extract_json_object(response.content)
        except Exception as exc:
            logs.append(
                "Classification Agent: LLM classification failed for "
                f"{source.get('url', '')}: {type(exc).__name__}: {exc}"
            )
            logger.error(
                "Classification Agent: LLM classification failed for %s: %s: %s",
                source.get("url", ""),
                type(exc).__name__,
                exc,
            )
            data = fallback_classification(source, topic)

        category = data.get("category", "other")
        if category not in VALID_CATEGORIES:
            category = "other"

        relevance = data.get("relevance", "medium")
        if relevance not in ["high", "medium", "low"]:
            relevance = "medium"

        try:
            raw_score = float(data.get("relevance_score", 5))
            relevance_score = int(round(raw_score * 10)) if 0 <= raw_score <= 1 else int(round(raw_score))
        except Exception:
            relevance_score = 5

        relevance_score = max(1, min(10, relevance_score))

        classified_sources.append({
            **source,
            "category": category,
            "source_type": category,
            "relevance": relevance,
            "relevance_score": relevance_score,
            "classification_reason": data.get("reason", ""),
            "source_quality_score": source.get("source_quality_score", 5),
            "credibility_score": source.get("source_quality_score", 5),
            "source_type_hint": source.get("source_type_hint", "general_web"),
        })

    classified_sources.sort(
    key=lambda x: (
        x.get("relevance_score", 0),
        x.get("source_quality_score", 0),
    ),
    reverse=True
    )

    classified_sources = enrich_source_metadata(classified_sources)

    logs.append(f"Classification Agent: classified {len(classified_sources)} sources.")
    logger.info("Classification Agent: classified %s sources.", len(classified_sources))

    return {
        **state,
        "classified_sources": classified_sources,
        "status": "classification_completed",
        "logs": logs,
    }


def fallback_classification(source: Dict[str, Any], topic: str) -> Dict[str, Any]:
    combined = (
        source.get("title", "")
        + " "
        + source.get("url", "")
        + " "
        + source.get("snippet", "")
        + " "
        + source.get("content", "")[:1000]
    ).lower()

    if source.get("source_type_hint") == "seed_reference" or source.get("url", "").startswith("seed://"):
        category = "seed_reference"
    elif any(term in combined for term in ["dataset", "corpus", "sep-28k", "fluencybank", "talkbank", "uclass"]):
        category = "dataset"
    elif any(term in combined for term in ["asha.org", "clinical", "speech-language", "therapy"]):
        category = "clinical_resource"
    elif any(term in combined for term in ["arxiv", "pubmed", "ieee", "acm", "journal", "conference", "paper"]):
        category = "academic_paper"
    elif any(term in combined for term in ["documentation", "docs", "github", "official"]):
        category = "official_resource"
    elif any(term in combined for term in ["blog", "tutorial"]):
        category = "blog_or_article"
    else:
        category = "other"

    topic_words = [word for word in topic.lower().replace("-", " ").split() if len(word) > 3]
    matches = sum(1 for word in topic_words if word in combined)
    relevance_score = 7 if matches >= 2 else 5 if matches == 1 else 3
    relevance = "high" if relevance_score >= 7 else "medium" if relevance_score >= 5 else "low"

    return {
        "category": category,
        "relevance": relevance,
        "relevance_score": relevance_score,
        "reason": "Deterministic fallback classification after LLM failure.",
    }
