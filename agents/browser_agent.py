from typing import Dict, Any, List
import logging
from tools.browser_tool import browser_extract_page, browser_search_duckduckgo
from config.settings import PLAYWRIGHT_ENABLED, BROWSER_TIMEOUT_MS


logger = logging.getLogger(__name__)


def browser_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Browser Agent / LAM:
    - Performs browser-based actions using Playwright.
    - Extracts dynamic page structure from top sources.
    - Performs one browser search action for transparency.
    """
    topic = state["topic"]
    sources = state.get("classified_sources", [])
    logs = state.get("logs", [])

    logs.append("Browser Agent: starting Playwright browser automation actions.")
    logger.info("Browser Agent: starting Playwright browser automation actions.")

    browser_results: List[Dict[str, Any]] = []

    if not PLAYWRIGHT_ENABLED:
        logs.append("Browser Agent: Playwright disabled; recording deterministic browser skip evidence.")
        logger.warning("Browser Agent: Playwright disabled; recording deterministic browser skip evidence.")
        return {
            **state,
            "browser_results": [{
                "url": "",
                "action": "browser_skipped",
                "extracted_data": {
                    "error": "",
                    "reason": "PLAYWRIGHT_ENABLED=false for fast demo mode.",
                    "results": [],
                },
            }],
            "status": "browser_completed",
            "logs": logs,
        }

    # Browser search demo
    search_result = browser_search_duckduckgo(f"{topic} academic paper", timeout_ms=BROWSER_TIMEOUT_MS)
    browser_results.append({
        "url": "https://duckduckgo.com",
        "action": "browser_search",
        "extracted_data": search_result,
    })

    if search_result.get("error"):
        logs.append(f"Browser Agent: browser search failed: {search_result.get('error')}")
        logger.error("Browser Agent: browser search failed: %s", search_result.get("error"))
    else:
        logs.append(
            f"Browser Agent: browser search extracted {len(search_result.get('results', []))} results."
        )
        logger.info("Browser Agent: browser search extracted %s results.", len(search_result.get("results", [])))

    # Extract dynamic page info from top 2 sources only for speed.
    for source in sources[:2]:
        url = source.get("url", "")
        title = source.get("title", "Untitled")

        logs.append(f"Browser Agent: opening dynamic page: {title}")
        logger.info("Browser Agent: opening dynamic page: %s", title)

        extracted = browser_extract_page(url, timeout_ms=BROWSER_TIMEOUT_MS)

        browser_results.append({
            "url": url,
            "action": "dynamic_page_extraction",
            "extracted_data": extracted,
        })

        if extracted.get("error"):
            logs.append(f"Browser Agent: failed to extract {url}: {extracted.get('error')}")
            logger.error("Browser Agent: failed to extract %s: %s", url, extracted.get("error"))
        else:
            logs.append(
                f"Browser Agent: extracted {len(extracted.get('headings', []))} headings and "
                f"{len(extracted.get('links', []))} links from {url}"
            )
            logger.info(
                "Browser Agent: extracted %s headings and %s links from %s",
                len(extracted.get("headings", [])),
                len(extracted.get("links", [])),
                url,
            )

    return {
        **state,
        "browser_results": browser_results,
        "status": "browser_completed",
        "logs": logs,
    }
