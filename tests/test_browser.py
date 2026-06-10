import os

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("PLAYWRIGHT_ENABLED", "false").lower() != "true",
    reason="PLAYWRIGHT_ENABLED is not true",
)

from tools.browser_tool import browser_search_duckduckgo, browser_extract_page


def test_browser_search_returns_result_shape():
    result = browser_search_duckduckgo("Mixture of Experts LLM efficiency")
    assert isinstance(result, dict)
    assert "results" in result
    assert "error" in result


def test_browser_extract_page_returns_result_shape():
    page = browser_extract_page("https://huggingface.co/blog/moe")
    assert isinstance(page, dict)
    assert page["url"] == "https://huggingface.co/blog/moe"
    assert "title" in page
    assert "headings" in page
    assert "error" in page
