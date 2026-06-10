from typing import Dict, Any, List
import json
import logging
from tools.llm_factory import get_llm
from tools.search_tool import web_search
from tools.scraper_tool import scrape_urls_parallel
from tools.json_utils import extract_json_array
from config.settings import DEMO_MODE, DEMO_SOURCES_PATH, LIVE_SEARCH_ENABLED, MAX_SOURCES_TO_SCRAPE
from tools.text_cleaning import clean_title
from tools.source_quality import source_quality_score, source_type_hint, normalize_url_for_duplicate_check


logger = logging.getLogger(__name__)


def research_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Research Agent:
    - Generates strong research queries.
    - Searches the web.
    - Scrapes top sources.
    - Stores raw sources with URLs for citations.
    """
    topic = state["topic"]
    logs = state.get("logs", [])

    logs.append("Research Agent: generating strong topic-specific research queries.")
    logger.info("Research Agent: generating strong topic-specific research queries.")

    raw_sources: List[Dict[str, Any]] = []
    seen_urls = set()

    if DEMO_MODE:
        demo_sources = load_demo_sources(topic)
        for source in demo_sources:
            canonical = source.get("canonical_url", source.get("url", ""))
            if canonical in seen_urls:
                continue
            seen_urls.add(canonical)
            raw_sources.append(source)
        logs.append(f"Research Agent: loaded {len(raw_sources)} curated demo seed sources.")
        logger.info("Research Agent: loaded %s curated demo seed sources.", len(raw_sources))

    if DEMO_MODE and not LIVE_SEARCH_ENABLED:
        logs.append("Research Agent: live search disabled; using curated demo source pack only.")
        logger.info("Research Agent: live search disabled; using curated demo source pack only.")
        return {
            **state,
            "sub_questions": fallback_queries(topic),
            "raw_sources": raw_sources[:MAX_SOURCES_TO_SCRAPE],
            "status": "research_completed",
            "logs": logs,
        }

    llm = get_llm("research", temperature=0.2, num_predict=900)

    prompt = f"""
You are a research planning agent.

Research topic:
{topic}

Generate 5 high-quality web search queries.

Rules:
- Every query MUST include the main topic terms.
- Do NOT generate one-word queries.
- Do NOT generate vague queries like "recent", "overview", "details".
- Prefer academic and technical search wording.
- Include queries for papers, benchmarks, challenges, examples, and recent developments.
- Queries must be useful for building an academic research report.

Return ONLY a valid JSON array:
[
  {{"query": "full specific search query here", "purpose": "why this query is useful"}}
]

Good examples:
- "{topic} academic papers"
- "{topic} technical overview"
- "{topic} benchmarks performance"
- "{topic} challenges limitations"
- "{topic} recent developments 2024 2025"
"""

    try:
        response = llm.invoke(prompt)
        query_items = extract_json_array(response.content)
    except Exception as exc:
        logs.append(f"Research Agent: query-generation LLM failed with {type(exc).__name__}: {exc}")
        logger.error("Research Agent: query-generation LLM failed with %s: %s", type(exc).__name__, exc)
        query_items = []

    # Fallback queries if the model returns bad JSON
    if not query_items:
        query_items = [{"query": query, "purpose": "deterministic fallback"} for query in fallback_queries(topic)]

    # Clean and force good queries
    fixed_query_items = []

    topic_main_words = [
        word.lower()
        for word in topic.replace("-", " ").split()
        if len(word.strip()) > 3
    ]

    for item in query_items:
        query = str(item.get("query", "")).strip()
        purpose = str(item.get("purpose", "research")).strip()

        # Skip vague or too short queries
        if len(query.split()) < 3:
            continue

        vague_queries = {
            "recent",
            "overview",
            "details",
            "examples",
            "background",
            "papers",
            "benchmarks",
            "challenges",
        }

        if query.lower().strip() in vague_queries:
            continue

        # Make sure the query is connected to the original topic
        query_lower = query.lower()
        contains_topic_word = any(word in query_lower for word in topic_main_words)

        if not contains_topic_word:
            query = f"{topic} {query}"

        fixed_query_items.append({
            "query": query,
            "purpose": purpose if purpose else "research",
        })

    if not fixed_query_items:
        fixed_query_items = [{"query": query, "purpose": "deterministic fallback"} for query in fallback_queries(topic)]

    query_items = fixed_query_items
    sub_questions = [item["query"] for item in query_items]

    logs.append(f"Research Agent: generated {len(sub_questions)} cleaned search queries.")
    logger.info("Research Agent: generated %s cleaned search queries.", len(sub_questions))

    search_results: List[Dict[str, Any]] = []

    for item in query_items:
        query = item.get("query", topic)
        purpose = item.get("purpose", "research")

        logs.append(f"Research Agent: searching query: {query}")
        logger.info("Research Agent: searching query: %s", query)

        results = web_search(query, max_results=8, topic=topic)

        for result in results:
            url = result.get("url", "")
            canonical_url = result.get("canonical_url", url)

            if not url:
                continue

            if canonical_url in seen_urls:
                continue

            seen_urls.add(canonical_url)

            result["search_query"] = query
            result["purpose"] = purpose
            search_results.append(result)

    logs.append(f"Research Agent: collected {len(search_results)} unique search results.")
    logger.info("Research Agent: collected %s unique search results.", len(search_results))

    search_results.sort(
    key=lambda x: x.get("source_quality_score", 0),
    reverse=True
)

    logs.append("Research Agent: ranked search results by source quality.")
    logger.info("Research Agent: ranked search results by source quality.")

    scrape_candidates = search_results[:max(0, MAX_SOURCES_TO_SCRAPE - len(raw_sources))]
    for result in scrape_candidates:
        logs.append(f"Research Agent: queued source for scraping: {result.get('title', 'Untitled')}")
        logger.info("Research Agent: queued source for scraping: %s", result.get("title", "Untitled"))

    scraped_by_url = {
        item.get("url", ""): item
        for item in scrape_urls_parallel([result.get("url", "") for result in scrape_candidates])
    }

    for result in scrape_candidates:
        url = result.get("url", "")
        title = result.get("title", "Untitled")
        scraped = scraped_by_url.get(url, {"url": url, "content": "", "error": "No scrape result"})
        content = scraped.get("content", "")

        if scraped.get("error"):
            logs.append(f"Research Agent: failed scraping {url}: {scraped.get('error')}")
            logger.warning("Research Agent: failed scraping %s: %s", url, scraped.get("error"))
            continue

        if len(content.strip()) < 300:
            logs.append(f"Research Agent: skipped weak content source: {url}")
            logger.warning("Research Agent: skipped weak content source: %s", url)
            continue

        raw_sources.append({
            "url": url,
            "title": clean_title(title or scraped.get("title") or "Untitled"),
            "snippet": result.get("snippet", ""),
            "content": content,
            "search_query": result.get("search_query", ""),
            "purpose": result.get("purpose", ""),
            "score": 0,
            "source_quality_score": result.get("source_quality_score", 5),
            "source_type_hint": result.get("source_type_hint", "general_web"),
            "canonical_url": result.get("canonical_url", url),
        })

    logs.append(f"Research Agent: scraped {len(raw_sources)} usable sources.")
    logger.info("Research Agent: scraped %s usable sources.", len(raw_sources))

    return {
        **state,
        "sub_questions": sub_questions,
        "raw_sources": raw_sources,
        "status": "research_completed",
        "logs": logs,
    }


def fallback_queries(topic: str) -> List[str]:
    return [
        f"{topic} SEP-28k stuttering event detection",
        f"{topic} FluencyBank UCLASS dataset",
        f"{topic} repetitions prolongations blocks interjections",
        f"{topic} wav2vec Whisper BERT CNN LSTM HMM",
        f"{topic} accuracy precision recall F1 AUC",
    ]


def load_demo_sources(topic: str) -> List[Dict[str, Any]]:
    try:
        items = json.loads(DEMO_SOURCES_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.error("Research Agent: failed to load demo sources from %s: %s", DEMO_SOURCES_PATH, exc)
        items = []

    sources = []
    for item in items:
        url = item.get("url", "")
        title = clean_title(item.get("title", "Untitled"))
        content = item.get("content", "")
        quality = source_quality_score(url, title, content[:500], topic)
        if item.get("source_type_hint") in {"dataset", "clinical_resource"}:
            quality = max(quality, 9)
        if item.get("source_type_hint") == "seed_reference":
            quality = min(max(quality, 6), 7)

        sources.append({
            "url": url,
            "title": title,
            "snippet": content[:260],
            "content": content,
            "search_query": "curated_demo_source_pack",
            "purpose": "fast reproducible competition demo grounding",
            "score": 0,
            "source_quality_score": quality,
            "source_type_hint": item.get("source_type_hint", source_type_hint(url, title)),
            "canonical_url": normalize_url_for_duplicate_check(url),
            "credibility_note": item.get("credibility_note", ""),
            "demo_seed": True,
        })

    return sources
