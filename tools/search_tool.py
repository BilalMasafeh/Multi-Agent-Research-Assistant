from typing import List, Dict, Any
from ddgs import DDGS
from config.settings import MAX_SEARCH_RESULTS
from tools.source_quality import (
    is_blocked_source,
    source_quality_score,
    source_type_hint,
    normalize_url_for_duplicate_check,
)


def web_search(query: str, max_results: int = MAX_SEARCH_RESULTS, topic: str = "") -> List[Dict[str, Any]]:
    """
    Search the web using DDGS.
    Adds quality filtering and ranking.
    Returns: [{title, url, snippet, source_quality_score, source_type_hint}]
    """
    results: List[Dict[str, Any]] = []
    seen = set()

    try:
        with DDGS() as ddgs:
            items = ddgs.text(
                query,
                max_results=max_results,
                region="wt-wt",
                safesearch="moderate",
            )

            for item in items:
                url = item.get("href") or item.get("url") or ""
                title = item.get("title", "Untitled")
                snippet = item.get("body", "")

                if not url:
                    continue

                canonical = normalize_url_for_duplicate_check(url)
                if canonical in seen:
                    continue

                seen.add(canonical)

                if is_blocked_source(url, title, snippet):
                    continue

                quality = source_quality_score(url, title, snippet, topic or query)

                results.append({
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "source_quality_score": quality,
                    "source_type_hint": source_type_hint(url, title),
                    "canonical_url": canonical,
                })

    except Exception as e:
        results.append({
            "title": "SEARCH_ERROR",
            "url": "",
            "snippet": str(e),
            "source_quality_score": 1,
            "source_type_hint": "error",
            "canonical_url": "",
        })

    results.sort(key=lambda x: x.get("source_quality_score", 0), reverse=True)
    return results