from typing import Dict, Any, List
from urllib.parse import quote_plus
from playwright.sync_api import sync_playwright


USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0 Safari/537.36"
)


def browser_extract_page(url: str, timeout_ms: int = 15000) -> Dict[str, Any]:
    """
    Browser automation tool using Playwright.
    Opens a web page and extracts title, headings, links, and visible text.
    """
    if not url:
        return {
            "url": url,
            "title": "",
            "headings": [],
            "links": [],
            "text_preview": "",
            "error": "Empty URL",
        }

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=USER_AGENT)

            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(1500)

            title = page.title()

            headings = page.locator("h1, h2, h3").all_inner_texts()
            headings = [h.strip() for h in headings if h.strip()][:20]

            links_raw = page.locator("a").evaluate_all(
                """
                elements => elements.slice(0, 80).map(a => ({
                    text: a.innerText || "",
                    href: a.href || ""
                }))
                """
            )

            links: List[Dict[str, str]] = []

            for item in links_raw:
                text = str(item.get("text", "")).strip()
                href = str(item.get("href", "")).strip()

                if text and href:
                    links.append({
                        "text": text[:120],
                        "href": href,
                    })

            body_text = page.locator("body").inner_text(timeout=timeout_ms)
            body_text = clean_browser_text(body_text)

            browser.close()

            return {
                "url": url,
                "title": title,
                "headings": headings,
                "links": links[:25],
                "text_preview": body_text[:4000],
                "error": "",
            }

    except Exception as e:
        return {
            "url": url,
            "title": "",
            "headings": [],
            "links": [],
            "text_preview": "",
            "error": str(e),
        }


def browser_search_duckduckgo(query: str, timeout_ms: int = 15000) -> Dict[str, Any]:
    """
    Browser-based search action.
    First tries DuckDuckGo Lite. If it returns no results, falls back to arXiv browser search.
    This still demonstrates LAM/browser automation because the fallback is also Playwright-based.
    """
    ddg_result = search_duckduckgo_lite(query, timeout_ms=timeout_ms)

    if ddg_result.get("results"):
        return ddg_result

    arxiv_result = search_arxiv_with_browser(query, timeout_ms=timeout_ms)

    if arxiv_result.get("results"):
        return {
            "query": query,
            "results": arxiv_result["results"],
            "error": "",
            "fallback_used": "arxiv_browser_search",
            "original_duckduckgo_error": ddg_result.get("error", ""),
        }

    return {
        "query": query,
        "results": [],
        "error": ddg_result.get("error", "") or arxiv_result.get("error", ""),
        "fallback_used": "arxiv_browser_search_failed",
    }


def search_duckduckgo_lite(query: str, timeout_ms: int = 15000) -> Dict[str, Any]:
    try:
        encoded_query = quote_plus(query)
        search_url = f"https://lite.duckduckgo.com/lite/?q={encoded_query}"

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=USER_AGENT)

            page.goto(search_url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(2500)

            links_raw = page.locator("a").evaluate_all(
                """
                elements => elements.map(a => ({
                    title: a.innerText || "",
                    href: a.href || ""
                }))
                """
            )

            results: List[Dict[str, str]] = []

            for item in links_raw:
                title = str(item.get("title", "")).strip()
                href = str(item.get("href", "")).strip()

                if is_useful_search_link(title, href):
                    results.append({
                        "title": title[:160],
                        "href": href,
                    })

                if len(results) >= 8:
                    break

            browser.close()

            return {
                "query": query,
                "results": results[:8],
                "error": "",
                "source": "duckduckgo_lite",
            }

    except Exception as e:
        return {
            "query": query,
            "results": [],
            "error": str(e),
            "source": "duckduckgo_lite",
        }


def search_arxiv_with_browser(query: str, timeout_ms: int = 15000) -> Dict[str, Any]:
    """
    Stable academic browser search fallback using arXiv.
    """
    try:
        encoded_query = quote_plus(query)
        search_url = f"https://arxiv.org/search/?query={encoded_query}&searchtype=all&abstracts=show&order=-announced_date_first&size=25"

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=USER_AGENT)

            page.goto(search_url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(2000)

            results: List[Dict[str, str]] = []

            paper_items = page.locator("li.arxiv-result")
            count = paper_items.count()

            for i in range(min(count, 8)):
                item = paper_items.nth(i)

                title = ""
                href = ""

                try:
                    title = item.locator("p.title").inner_text(timeout=3000).strip()
                except Exception:
                    pass

                try:
                    href = item.locator("p.list-title a").first.get_attribute("href") or ""
                except Exception:
                    pass

                if title and href:
                    results.append({
                        "title": clean_browser_text(title)[:160],
                        "href": href,
                    })

            # Fallback if arXiv CSS changes.
            if not results:
                links_raw = page.locator("a").evaluate_all(
                    """
                    elements => elements.slice(0, 120).map(a => ({
                        title: a.innerText || "",
                        href: a.href || ""
                    }))
                    """
                )

                for item in links_raw:
                    title = str(item.get("title", "")).strip()
                    href = str(item.get("href", "")).strip()

                    if "arxiv.org/abs/" in href and len(title) > 5:
                        results.append({
                            "title": title[:160],
                            "href": href,
                        })

                    if len(results) >= 8:
                        break

            browser.close()

            return {
                "query": query,
                "results": results[:8],
                "error": "",
                "source": "arxiv_browser_search",
                "search_url": search_url,
            }

    except Exception as e:
        return {
            "query": query,
            "results": [],
            "error": str(e),
            "source": "arxiv_browser_search",
        }


def is_useful_search_link(title: str, href: str) -> bool:
    if not title or not href:
        return False

    lowered_href = href.lower()
    lowered_title = title.lower()

    bad_parts = [
        "duckduckgo.com",
        "javascript:",
        "mailto:",
        "privacy",
        "settings",
        "feedback",
        "about:",
        "data:",
    ]

    if any(part in lowered_href for part in bad_parts):
        return False

    if len(lowered_title) < 8:
        return False

    return True


def clean_browser_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)