from typing import Dict, Any
import concurrent.futures
import logging
import requests
import trafilatura
from bs4 import BeautifulSoup
from config.settings import SCRAPE_TIMEOUT_SECONDS


logger = logging.getLogger(__name__)
DEFAULT_TIMEOUT = SCRAPE_TIMEOUT_SECONDS
MAX_TEXT_CHARS = 12000
MAX_WORKERS = 4


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def scrape_url(url: str) -> Dict[str, Any]:
    """
    Safe scraper with timeout.

    Why:
    - trafilatura.fetch_url can hang on some websites.
    - Competition time limit is 30 minutes.
    - This function fails fast and lets the pipeline continue.

    Returns:
    {
        "url": str,
        "title": str,
        "content": str,
        "success": bool,
        "error": str
    }
    """
    result = {
        "url": url,
        "title": "",
        "content": "",
        "success": False,
        "error": "",
    }

    if not url:
        result["error"] = "Empty URL"
        return result

    try:
        html = fetch_html_fast(url)

        if not html:
            result["error"] = "Empty HTML response"
            return result

        title = extract_title(html)
        content = extract_content(html)

        if not content or len(content.strip()) < 300:
            result["error"] = "Weak or short extracted content"
            result["title"] = title
            result["content"] = content[:MAX_TEXT_CHARS] if content else ""
            return result

        result["title"] = title
        result["content"] = content[:MAX_TEXT_CHARS]
        result["success"] = True
        return result

    except requests.exceptions.Timeout:
        result["error"] = f"Timeout after {DEFAULT_TIMEOUT} seconds"
        return result

    except requests.exceptions.RequestException as e:
        result["error"] = f"Request error: {str(e)}"
        return result

    except Exception as e:
        result["error"] = f"Scrape error: {str(e)}"
        return result


def scrape_urls_parallel(urls: list[str], **kwargs) -> list[dict]:
    """Scrape multiple URLs in parallel with a conservative worker limit."""
    results = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_url = {
            executor.submit(scrape_url, url, **kwargs): url
            for url in urls
        }

        for future in concurrent.futures.as_completed(future_to_url):
            url = future_to_url[future]
            try:
                result = future.result(timeout=30)
                results.append(result)
            except Exception as e:
                logger.warning("Scraping failed for %s: %s", url, e)
                results.append({"url": url, "content": "", "error": str(e)})

    return results


def fetch_html_fast(url: str) -> str:
    """
    Uses requests with strict timeout instead of trafilatura.fetch_url.
    This prevents the pipeline from hanging on slow websites.
    """
    response = requests.get(
        url,
        headers=HEADERS,
        timeout=DEFAULT_TIMEOUT,
        allow_redirects=True,
    )

    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()

    # Skip non-HTML files except PDFs may still be text/html sometimes.
    if (
        "text/html" not in content_type
        and "application/xhtml" not in content_type
        and "text/plain" not in content_type
        and content_type
    ):
        # If content type is unknown, still try; otherwise skip obvious binary.
        if any(x in content_type for x in ["image/", "video/", "audio/", "zip", "octet-stream"]):
            return ""

    return response.text or ""


def extract_title(html: str) -> str:
    try:
        soup = BeautifulSoup(html, "html.parser")

        if soup.title and soup.title.string:
            return clean_text(soup.title.string)[:250]

        h1 = soup.find("h1")
        if h1:
            return clean_text(h1.get_text(" "))[:250]

        return "Untitled"

    except Exception:
        return "Untitled"


def extract_content(html: str) -> str:
    """
    First tries trafilatura.extract on already-downloaded HTML.
    If weak, falls back to BeautifulSoup visible text.
    """
    text = ""

    try:
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            favor_precision=False,
            favor_recall=True,
        ) or ""
    except Exception:
        text = ""

    text = clean_text(text)

    if len(text) >= 300:
        return text

    fallback = extract_content_with_bs4(html)
    fallback = clean_text(fallback)

    if len(fallback) > len(text):
        return fallback

    return text


def extract_content_with_bs4(html: str) -> str:
    try:
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup(["script", "style", "noscript", "svg", "canvas", "form", "nav", "footer"]):
            tag.decompose()

        # Prefer article/main content when available.
        main = soup.find("article") or soup.find("main")
        if main:
            return main.get_text(" ", strip=True)

        return soup.get_text(" ", strip=True)

    except Exception:
        return ""


def clean_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\x00", " ")
    text = " ".join(text.split())
    return text.strip()
